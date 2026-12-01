"""Page 6 – Label to CSV

Converts Label.txt files from vi/ and ch/ directories into a CSV file
(sentence_id, ch_txt, vi_txt) suitable as input to align_texts.py.

Workflow
--------
1. Select a document folder and starting vi page.
2. Step through vi transcriptions one by one (or a full page):
   - Each vi transcription's word count is computed.
   - ch transcriptions are pulled from ch_stream until remaining ch length >= vi length.
   - Incomplete trailing vi sentences are merged with the new transcription, then split
     on sentence-ending punctuation (.!?;:).
   - Each sentence gets default ch_len = vi_len (word count).
3. Adjust ch_len directly on any sentence row (- / + or number input):
   - Updates only that sentence's ch_len and shifts the ch cursor for subsequent
     sentences without changing their ch_len values.
4. Export the CSV to <doc_dir>/<doc_name>_sentences.csv.

sentence_id format
------------------
  <ch_image_stem>.<1-based sentence index on that ch page>
  e.g. "T1_Sách Truyện Các Thánh (Tháng 1).465.1"
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from ..merge_pdf import DEFAULT_SUBFOLDERS, discover_missing_subfolders
except ImportError:
    from merge_pdf import DEFAULT_SUBFOLDERS, discover_missing_subfolders  # type: ignore[no-redef]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SENTENCE_END_RE = re.compile(r"(?<=[.!?;:])(?:\s+|$)")
SENTENCE_END_TAIL_RE = re.compile(r"[.!?;:]$")
VI_SUBDIR = "vi"
CH_SUBDIR = "ch"


# ---------------------------------------------------------------------------
# Data & parsing helpers
# ---------------------------------------------------------------------------


def _discover_document_dirs(base_dir: Path = Path(".")) -> list[str]:
    """Return workspace subdirectories that contain at least one image subfolder."""
    found: list[str] = []
    for entry in sorted(base_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        if any(
            (entry / sub).is_dir() for sub in DEFAULT_SUBFOLDERS
        ) or discover_missing_subfolders(entry):
            found.append(entry.name)
    return found


def parse_label_txt(label_path: Path) -> dict[str, list[str]]:
    """Parse a Label.txt file mapping image basename -> list of transcriptions."""
    result: dict[str, list[str]] = {}
    if not label_path.exists():
        return result
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or "\t" not in line:
            continue
        img_path_str, json_str = line.split("\t", 1)
        img_name = Path(img_path_str).name
        try:
            annotations = json.loads(json_str)
        except json.JSONDecodeError:
            continue
        result[img_name] = [
            ann.get("transcription", "")
            for ann in annotations
            if isinstance(ann, dict) and ann.get("transcription")
        ]
    return result


def load_image_map(doc_dir: Path) -> list[dict]:
    """Load <doc_name>_image_map.json and return pairs list."""
    map_files = list(doc_dir.glob("*_image_map.json"))
    if not map_files:
        return []
    data = json.loads(map_files[0].read_text(encoding="utf-8"))
    return data.get("pairs", [])


def _page_num(name: str) -> int:
    m = re.search(r"\.(\d+)(?:_\d+)?\.jpg$", name, re.IGNORECASE)
    if m:
        return int(m.group(1))
    digits = re.findall(r"\d+", name)
    return int(digits[-1]) if digits else 0


def sorted_image_names(label_data: dict[str, list[str]]) -> list[str]:
    """Return image names sorted ascending by numeric page index."""
    return sorted(label_data.keys(), key=_page_num)


def build_vi_to_ch_map(image_map: list[dict]) -> dict[str, list[str]]:
    """Build mapping vi_image_basename -> list of ch_image_basenames."""
    vi_to_ch: dict[str, list[str]] = {}
    for pair in image_map:
        ch_names = [Path(c).name for c in pair.get("ch", [])]
        for vi_img in pair.get("vi", []):
            vi_name = Path(vi_img).name
            vi_to_ch.setdefault(vi_name, []).extend(ch_names)
    return vi_to_ch


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on sentence-ending punctuation (.!?;:)."""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = SENTENCE_END_RE.split(cleaned)
    sentences = [p.strip() for p in parts if p.strip()]
    return sentences if sentences else [cleaned]


def build_vi_stream(
    vi_pages: list[str],
    vi_label: dict[str, list[str]],
) -> list[tuple[str, int, str]]:
    """Flatten vi pages into a sequence of (vi_page, box_idx_1based, transcription)."""
    stream: list[tuple[str, int, str]] = []
    for page in vi_pages:
        boxes = [t.strip() for t in vi_label.get(page, []) if t.strip()]
        for idx, text in enumerate(boxes, start=1):
            stream.append((page, idx, text))
    return stream


def build_ch_stream(
    start_vi_page: str,
    ch_sorted: list[str],
    ch_label: dict[str, list[str]],
    vi_to_ch: dict[str, list[str]],
) -> list[tuple[str, int, str]]:
    """Flatten ch pages into (ch_page, box_idx_1based, cleaned_text) in descending page order.

    Starts from the ch page mapped to `start_vi_page` (highest page number if multiple),
    then continues through subsequent ch pages in descending page-number order.
    Whitespace inside ch transcriptions is stripped so length equals character count.
    """
    ch_desc = sorted(ch_sorted, key=_page_num, reverse=True)
    mapped = sorted(vi_to_ch.get(start_vi_page, []), key=_page_num, reverse=True)

    if mapped:
        first_ch = mapped[0]
        if first_ch in ch_desc:
            start_idx = ch_desc.index(first_ch)
            ordered_pages = ch_desc[start_idx:]
        else:
            start_num = _page_num(first_ch)
            ordered_pages = [p for p in ch_desc if _page_num(p) <= start_num]
    else:
        ordered_pages = ch_desc

    stream: list[tuple[str, int, str]] = []
    for page in ordered_pages:
        boxes = ch_label.get(page, [])
        for idx, raw_text in enumerate(boxes, start=1):
            cleaned = re.sub(r"\s+", "", raw_text)
            if cleaned:
                stream.append((page, idx, cleaned))
    return stream


# ---------------------------------------------------------------------------
# Incremental alignment state & operations
# ---------------------------------------------------------------------------


def create_alignment_state(
    vi_stream: list[tuple[str, int, str]],
    ch_stream: list[tuple[str, int, str]],
) -> dict:
    """Initialize an empty incremental alignment state."""
    return {
        "vi_stream": vi_stream,
        "ch_stream": ch_stream,
        "vi_cursor": 0,
        "ch_cursor": 0,
        "ch_buf": "",
        "ch_page_spans": [],  # list of (stem, start_idx, end_idx)
        "sentences": [],  # list of {"vi_txt": str, "vi_len": int, "ch_len": int}
        "history": [],
    }


def _snapshot_state(state: dict) -> dict:
    return {
        "vi_cursor": state["vi_cursor"],
        "ch_cursor": state["ch_cursor"],
        "ch_buf": state["ch_buf"],
        "ch_page_spans": list(state["ch_page_spans"]),
        "sentences": copy.deepcopy(state["sentences"]),
    }


def _push_history(state: dict, max_history: int = 50) -> None:
    state["history"].append(_snapshot_state(state))
    if len(state["history"]) > max_history:
        state["history"].pop(0)


def undo_last_action(state: dict) -> bool:
    """Restore previous state from history. Returns True if undone."""
    if not state.get("history"):
        return False
    snap = state["history"].pop()
    state["vi_cursor"] = snap["vi_cursor"]
    state["ch_cursor"] = snap["ch_cursor"]
    state["ch_buf"] = snap["ch_buf"]
    state["ch_page_spans"] = snap["ch_page_spans"]
    state["sentences"] = snap["sentences"]
    return True


def _pull_next_ch_transcription(state: dict) -> bool:
    """Append the next ch transcription from ch_stream into ch_buf and update ch_page_spans."""
    ch_cursor = state["ch_cursor"]
    ch_stream = state["ch_stream"]
    if ch_cursor >= len(ch_stream):
        return False

    ch_page, _, ch_text = ch_stream[ch_cursor]
    stem = Path(ch_page).stem
    start = len(state["ch_buf"])
    state["ch_buf"] += ch_text
    end = len(state["ch_buf"])

    spans: list[tuple[str, int, int]] = state["ch_page_spans"]
    if spans and spans[-1][0] == stem and spans[-1][2] == start:
        spans[-1] = (stem, spans[-1][1], end)
    else:
        spans.append((stem, start, end))

    state["ch_cursor"] = ch_cursor + 1
    return True


def _ensure_ch_available(state: dict, required_total_ch: int) -> None:
    """Pull ch transcriptions until len(ch_buf) >= required_total_ch or ch_stream ends."""
    while len(state["ch_buf"]) < required_total_ch:
        if not _pull_next_ch_transcription(state):
            break


def add_next_vi_transcription(
    state: dict,
    record_history: bool = True,
    merge_incomplete: bool = True,
) -> bool:
    """Add one vi transcription, pull ch transcriptions until ch >= vi, and split sentences."""
    vi_cursor = state["vi_cursor"]
    vi_stream = state["vi_stream"]
    if vi_cursor >= len(vi_stream):
        return False

    if record_history:
        _push_history(state)

    _, _, new_vi_raw = vi_stream[vi_cursor]
    new_vi = new_vi_raw.strip()
    state["vi_cursor"] = vi_cursor + 1

    if not new_vi:
        return True

    sentences: list[dict] = state["sentences"]

    # Merge trailing incomplete vi sentence (if it lacks ending punctuation)
    trailing_vi = ""
    if merge_incomplete and sentences:
        last_vi = sentences[-1]["vi_txt"].strip()
        if last_vi and not SENTENCE_END_TAIL_RE.search(last_vi):
            trailing_vi = last_vi
            sentences.pop()

    used_ch = sum(s["ch_len"] for s in sentences)
    combined_vi = f"{trailing_vi} {new_vi}".strip() if trailing_vi else new_vi
    new_sents = split_sentences(combined_vi)
    needed_ch = sum(len(s.split()) for s in new_sents)

    # Pull ch transcriptions until remaining ch_buf >= needed_ch
    _ensure_ch_available(state, used_ch + needed_ch)

    for sent in new_sents:
        v_len = len(sent.split())
        sentences.append(
            {
                "vi_txt": sent,
                "vi_len": v_len,
                "ch_len": v_len,
            }
        )

    return True


def add_next_vi_page(state: dict) -> int:
    """Add all remaining vi transcriptions belonging to the next vi page."""
    vi_cursor = state["vi_cursor"]
    vi_stream = state["vi_stream"]
    if vi_cursor >= len(vi_stream):
        return 0

    _push_history(state)
    target_page = vi_stream[vi_cursor][0]
    count = 0
    while state["vi_cursor"] < len(vi_stream) and vi_stream[state["vi_cursor"]][0] == target_page:
        add_next_vi_transcription(state, record_history=False)
        count += 1
    return count


def adjust_ch_len(state: dict, row_idx: int, new_ch_len: int) -> None:
    """Adjust ch_len of row_idx without modifying ch_len of subsequent rows."""
    sentences: list[dict] = state["sentences"]
    if not (0 <= row_idx < len(sentences)):
        return

    new_ch_len = max(0, int(new_ch_len))
    if new_ch_len == sentences[row_idx]["ch_len"]:
        return

    _push_history(state)
    sentences[row_idx]["ch_len"] = new_ch_len

    total_needed = sum(s["ch_len"] for s in sentences)
    _ensure_ch_available(state, total_needed)


def _stem_at_cursor(ch_page_spans: list[tuple[str, int, int]], idx: int) -> str:
    if not ch_page_spans:
        return "_no_ch"
    for stem, start, end in ch_page_spans:
        if start <= idx < end:
            return stem
    return ch_page_spans[-1][0]


def materialize_rows(state: dict) -> list[dict]:
    """Build display & export rows with sentence_id and ch_txt sliced from ch_buf."""
    ch_buf: str = state["ch_buf"]
    spans: list[tuple[str, int, int]] = state["ch_page_spans"]
    sentences: list[dict] = state["sentences"]

    rows: list[dict] = []
    ch_idx = 0
    current_stem: str | None = None
    page_sent_num = 0

    for sent in sentences:
        c_len = max(0, int(sent["ch_len"]))
        stem = _stem_at_cursor(spans, ch_idx)
        if stem != current_stem:
            current_stem = stem
            page_sent_num = 1
        else:
            page_sent_num += 1

        ch_slice = ch_buf[ch_idx : ch_idx + c_len]
        ch_idx += len(ch_slice)

        rows.append(
            {
                "sentence_id": f"{stem}.{page_sent_num}",
                "vi_len": sent["vi_len"],
                "ch_len": c_len,
                "ch_txt": ch_slice,
                "vi_txt": sent["vi_txt"],
            }
        )

    return rows


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------


def _state_key(doc_dir: Path, start_page: str) -> str:
    return f"l2c_v2::{doc_dir.resolve()}::{start_page}"


def _file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _cached_load_document_data(
    doc_dir_str: str,
    vi_mtime: float,
    ch_mtime: float,
    map_mtime: float,
) -> tuple[dict[str, list[str]], dict[str, list[str]], list[str], list[str], dict[str, list[str]]]:
    del vi_mtime, ch_mtime, map_mtime
    doc_dir = Path(doc_dir_str)
    vi_label = parse_label_txt(doc_dir / VI_SUBDIR / "Label.txt")
    ch_label = parse_label_txt(doc_dir / CH_SUBDIR / "Label.txt")
    image_map = load_image_map(doc_dir)
    vi_sorted = sorted_image_names(vi_label)
    ch_sorted = sorted_image_names(ch_label)
    vi_to_ch = build_vi_to_ch_map(image_map)
    return vi_label, ch_label, vi_sorted, ch_sorted, vi_to_ch


@st.cache_data(show_spinner=False)
def _cached_build_streams(
    doc_dir_str: str,
    start_page: str,
    vi_mtime: float,
    ch_mtime: float,
    map_mtime: float,
) -> tuple[list[tuple[str, int, str]], list[tuple[str, int, str]]]:
    vi_label, ch_label, vi_sorted, ch_sorted, vi_to_ch = _cached_load_document_data(
        doc_dir_str, vi_mtime, ch_mtime, map_mtime
    )
    start_idx = vi_sorted.index(start_page)
    vi_stream = build_vi_stream(vi_sorted[start_idx:], vi_label)
    ch_stream = build_ch_stream(start_page, ch_sorted, ch_label, vi_to_ch)
    return vi_stream, ch_stream


def main() -> None:
    st.header("6. Label.txt → CSV (sentence pairs)")
    st.caption(
        "Chuyển đổi `vi/Label.txt` và `ch/Label.txt` thành CSV "
        "(`sentence_id`, `ch_txt`, `vi_txt`) cho `align_texts.py`."
    )

    # ------------------------------------------------------------------ #
    # 1. Select document                                                 #
    # ------------------------------------------------------------------ #
    st.subheader("1. Chọn tài liệu")

    available_docs = _discover_document_dirs()
    col_doc_pick, col_doc_input = st.columns([1, 2])

    with col_doc_pick:
        if available_docs:
            picked = st.selectbox(
                "Tài liệu phát hiện",
                options=["(custom)"] + available_docs,
                index=0,
                key="l2c_doc_pick",
            )
            if picked != "(custom)":
                st.session_state["l2c_doc_name"] = picked

    with col_doc_input:
        doc_name = st.text_input(
            "Thư mục tài liệu",
            key="l2c_doc_name",
            placeholder="e.g. T1_Sách Truyện Các Thánh (Tháng 1)",
        ).strip()

    if not doc_name:
        st.info("Chọn hoặc nhập tên thư mục tài liệu để bắt đầu.")
        return

    doc_dir = Path(doc_name)
    if not doc_dir.is_dir():
        st.error(f"Không tìm thấy thư mục: `{doc_dir}`")
        return

    vi_label_path = doc_dir / VI_SUBDIR / "Label.txt"
    ch_label_path = doc_dir / CH_SUBDIR / "Label.txt"
    map_files = list(doc_dir.glob("*_image_map.json"))

    if not vi_label_path.exists():
        st.error(f"Không tìm thấy `{vi_label_path}`.")
        return
    if not ch_label_path.exists():
        st.warning(f"Không tìm thấy `{ch_label_path}` – `ch_txt` sẽ trống.")

    vi_mtime = _file_mtime(vi_label_path)
    ch_mtime = _file_mtime(ch_label_path)
    map_mtime = _file_mtime(map_files[0]) if map_files else 0.0
    doc_dir_str = str(doc_dir.resolve())

    _, _, vi_sorted, ch_sorted, vi_to_ch = _cached_load_document_data(
        doc_dir_str, vi_mtime, ch_mtime, map_mtime
    )

    if not vi_sorted:
        st.warning("Không có trang nào trong `vi/Label.txt`.")
        return

    # ------------------------------------------------------------------ #
    # 2. Choose starting vi page                                         #
    # ------------------------------------------------------------------ #
    st.subheader("2. Chọn trang bắt đầu (Quốc ngữ)")

    col_start, col_info = st.columns([2, 3])
    with col_start:
        start_page: str = st.selectbox(
            "Trang vi bắt đầu",
            options=vi_sorted,
            index=0,
            key=f"l2c_start_page_{doc_name}",
        )
    mapped_start_ch = sorted(vi_to_ch.get(start_page, []), key=_page_num, reverse=True)
    with col_info:
        st.caption(
            f"Trang vi: **{len(vi_sorted)}** | Trang ch: **{len(ch_sorted)}** | "
            f"Map ch tương ứng: {', '.join(f'`{p}`' for p in mapped_start_ch) if mapped_start_ch else '(none)'}"
        )

    vi_stream, ch_stream = _cached_build_streams(
        doc_dir_str, start_page, vi_mtime, ch_mtime, map_mtime
    )

    if not vi_stream:
        st.warning("Không có transcription nào từ trang bắt đầu trở đi.")
        return

    skey = _state_key(doc_dir, start_page)
    sig = hashlib.md5(skey.encode("utf-8")).hexdigest()[:8]

    if skey not in st.session_state:
        init_state = create_alignment_state(vi_stream, ch_stream)
        add_next_vi_transcription(init_state, record_history=False)
        st.session_state[skey] = init_state

    state: dict = st.session_state[skey]

    # ------------------------------------------------------------------ #
    # 3. Incremental controls & sentence alignment                       #
    # ------------------------------------------------------------------ #
    st.subheader("3. Tách câu & điều chỉnh độ dài Hán Nôm (`ch_len`)")

    rows = materialize_rows(state)
    total_used_ch = sum(r["ch_len"] for r in rows)
    remaining_ch_buf = state["ch_buf"][total_used_ch:]

    # Status bar
    st.caption(
        f"Đã nạp `vi` transcription: **{state['vi_cursor']} / {len(vi_stream)}** | "
        f"Đã nạp `ch` transcription: **{state['ch_cursor']} / {len(ch_stream)}** | "
        f"Tổng câu: **{len(rows)}** | "
        f"`ch` buffer còn dư: **{len(remaining_ch_buf)}** ký tự"
    )

    if remaining_ch_buf:
        preview_buf = remaining_ch_buf[:60] + ("…" if len(remaining_ch_buf) > 60 else "")
        st.caption(f"Buffer `ch` chưa dùng: `{preview_buf}`")

    # Sentence rows
    if rows:
        hdr_cols = st.columns([2.2, 0.7, 3.5, 2.0, 3.5])
        hdr_cols[0].markdown("**sentence_id**")
        hdr_cols[1].markdown("**vi_len**")
        hdr_cols[2].markdown("**vi_txt (Quốc ngữ)**")
        hdr_cols[3].markdown("**ch_len**")
        hdr_cols[4].markdown("**ch_txt (Hán Nôm)**")

        for idx, row in enumerate(rows):
            c_id, c_vlen, c_vtxt, c_clen, c_ctxt = st.columns([2.2, 0.7, 3.5, 2.0, 3.5])
            c_id.code(row["sentence_id"], language=None)
            c_vlen.write(str(row["vi_len"]))
            c_vtxt.write(row["vi_txt"])

            with c_clen:
                b_minus, b_num, b_plus = st.columns([1, 2, 1])
                if b_minus.button("−", key=f"minus_{sig}_{idx}", disabled=row["ch_len"] <= 0):
                    adjust_ch_len(state, idx, row["ch_len"] - 1)
                    st.rerun()
                new_val = b_num.number_input(
                    "ch_len",
                    min_value=0,
                    value=int(row["ch_len"]),
                    step=1,
                    label_visibility="collapsed",
                    key=f"num_{sig}_{idx}_{row['ch_len']}",
                )
                if int(new_val) != int(row["ch_len"]):
                    adjust_ch_len(state, idx, int(new_val))
                    st.rerun()
                if b_plus.button("+", key=f"plus_{sig}_{idx}"):
                    adjust_ch_len(state, idx, row["ch_len"] + 1)
                    st.rerun()

            c_ctxt.write(row["ch_txt"] if row["ch_txt"] else "*(trống)*")
            st.divider()

    # Next transcription preview & action buttons
    vi_cursor = state["vi_cursor"]
    if vi_cursor < len(vi_stream):
        next_page, next_box, next_text = vi_stream[vi_cursor]
        preview = next_text[:90] + ("…" if len(next_text) > 90 else "")
        st.caption(
            f"Tiếp theo: `{next_page}` (box #{next_box}, {len(next_text.split())} từ) — *{preview}*"
        )

    act_col1, act_col2, act_col3, act_col4, act_col5 = st.columns([2, 2.2, 1.8, 1, 1])
    with act_col1:
        if st.button(
            "➕ Thêm vi transcription",
            type="primary",
            disabled=vi_cursor >= len(vi_stream),
            use_container_width=True,
            key=f"add_one_{sig}",
        ):
            add_next_vi_transcription(state, merge_incomplete=True)
            st.rerun()
    with act_col2:
        if st.button(
            "➕ Thêm đoạn riêng (không nối)",
            disabled=vi_cursor >= len(vi_stream),
            use_container_width=True,
            key=f"add_separate_{sig}",
        ):
            add_next_vi_transcription(state, merge_incomplete=False)
            st.rerun()
    with act_col3:
        if st.button(
            "📄 Thêm cả trang vi",
            disabled=vi_cursor >= len(vi_stream),
            use_container_width=True,
            key=f"add_page_{sig}",
        ):
            add_next_vi_page(state)
            st.rerun()
    with act_col4:
        if st.button(
            "↩ Hoàn tác",
            disabled=not state["history"],
            use_container_width=True,
            key=f"undo_{sig}",
        ):
            undo_last_action(state)
            st.rerun()
    with act_col5:
        if st.button(
            "🔄 Làm lại",
            use_container_width=True,
            key=f"reset_{sig}",
        ):
            fresh = create_alignment_state(vi_stream, ch_stream)
            add_next_vi_transcription(fresh, record_history=False)
            st.session_state[skey] = fresh
            st.rerun()

    # ------------------------------------------------------------------ #
    # 4. Export CSV                                                      #
    # ------------------------------------------------------------------ #
    st.subheader("4. Xuất CSV")

    output_path = doc_dir / f"{doc_name}_sentences.csv"
    col_exp_info, col_exp_btn = st.columns([3, 1])
    with col_exp_info:
        st.caption(f"Tổng số câu: **{len(rows)}** | Đường dẫn lưu: `{output_path}`")

    with col_exp_btn:
        export_clicked = st.button(
            "Lưu CSV", type="primary", disabled=not rows, key=f"export_{sig}"
        )

    if export_clicked:
        try:
            out_df = pd.DataFrame(rows, columns=["sentence_id", "ch_txt", "vi_txt"])
            csv_str = out_df.to_csv(index=False, encoding="utf-8-sig")
            output_path.write_text(csv_str, encoding="utf-8-sig")
            st.session_state[f"csv_bytes_{sig}"] = csv_str.encode("utf-8-sig")
            st.success(f"Đã lưu {len(out_df)} dòng vào `{output_path}`.")
        except Exception as exc:
            st.error(f"Lỗi khi lưu CSV: {exc}")

    cached_csv = st.session_state.get(f"csv_bytes_{sig}")
    if cached_csv is not None:
        st.download_button(
            label=f"Tải xuống {doc_name}_sentences.csv",
            data=cached_csv,
            file_name=f"{doc_name}_sentences.csv",
            mime="text/csv",
            key=f"download_{sig}",
        )


if __name__ == "__main__":
    main()
