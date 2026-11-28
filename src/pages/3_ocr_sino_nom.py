"""Streamlit page 3 — Sino-Nom (Hán Nôm) OCR Review.

Workflow
--------
All controls live in the main area (sidebar stays minimal), matching
``3_ocr_viet.py`` conventions:
1. **Top bar**: document settings, progress bar, and Prev / Selectbox / Next
   navigation.
2. **OCR Prefetch**: auto-runs page-number OCR (Tesseract + VLM) on the
   current crop region and background-prefetches the next image.
3. **Combined 2-column workspace**:
   - **Left column**: single combined image showing the **orange** crop
     rectangle, **green** kept bounding boxes, and **red** removed bounding
     boxes.
   - **Right column**: shared crop sliders + Tesseract/VLM page-number
     extraction (regex-normalized to digits only) at the top, followed by
     the active/removed bounding-box list with Remove/Restore controls.
4. **Bottom bar**: Confirm page (advances to next image) + Export
   (``Label.txt`` and ``fileState.txt``) with ``st.dialog`` overwrite
   confirmation.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

try:
    from ..ocr_cache import (
        SINO_PREFETCH_CACHE,
        SINO_PREFETCH_IN_PROGRESS,
        SINO_PREFETCH_LOCK,
    )
except ImportError:
    from ocr_cache import (  # type: ignore[no-redef]
        SINO_PREFETCH_CACHE,
        SINO_PREFETCH_IN_PROGRESS,
        SINO_PREFETCH_LOCK,
    )

try:
    from ..ocr_sino_nom import (
        PageNumberTesseractOCR,
        PageNumberVLMOCR,
        parse_page_number,
    )
except ImportError:
    from ocr_sino_nom import (  # type: ignore[no-redef]
        PageNumberTesseractOCR,
        PageNumberVLMOCR,
        parse_page_number,
    )

try:
    from ..ppocr import (
        PPOCRLabelAnnotation,
        PPOCRLabelPage,
        normalize_transcription,
        parse_label_txt,
        write_file_state_txt,
        write_label_txt,
    )
except ImportError:
    from ppocr import (  # type: ignore[no-redef]
        PPOCRLabelAnnotation,
        PPOCRLabelPage,
        normalize_transcription,
        parse_label_txt,
        write_file_state_txt,
        write_label_txt,
    )

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_FONT_CANDIDATES = [
    "HAN NOM A.ttf",
    "NomNaTong-Regular.ttf",
    "HAN NOM B.ttf",
    "NotoSans-Regular.ttf",
]

_COLOR_CROP = (255, 165, 0)  # Orange
_COLOR_KEEP = (50, 200, 50)  # Green
_COLOR_REMOVE = (220, 50, 50)  # Red

_PREFETCH_CACHE = SINO_PREFETCH_CACHE
_PREFETCH_LOCK = SINO_PREFETCH_LOCK
_PREFETCH_IN_PROGRESS = SINO_PREFETCH_IN_PROGRESS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a suitable Han-Nom / fallback font."""
    font_dir = Path(__file__).parent.parent.parent / "fonts"
    for name in _FONT_CANDIDATES:
        fp = font_dir / name
        if fp.exists():
            try:
                return ImageFont.truetype(str(fp), size)
            except OSError:
                continue
    return ImageFont.load_default(size)


def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _load_image(path: Path) -> np.ndarray | None:
    return cv2.imread(str(path))


def _crop_region(bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    x0 = max(0, min(x0, w - 1))
    x1 = max(x0 + 1, min(x1, w))
    y0 = max(0, min(y0, h - 1))
    y1 = max(y0 + 1, min(y1, h))
    return bgr[y0:y1, x0:x1]


def _draw_combined_overlay(
    pil_image: Image.Image,
    bbox_states: list[dict],
    crop_box: tuple[int, int, int, int],
) -> Image.Image:
    """Draw crop region (orange), kept bboxes (green), and removed bboxes (red)."""
    out = pil_image.copy()
    draw = ImageDraw.Draw(out)
    font = _load_font(14)

    for entry in bbox_states:
        pts = entry["points"]
        removed = entry.get("removed", False)
        idx = entry["original_index"]
        color = _COLOR_REMOVE if removed else _COLOR_KEEP
        width = 1 if removed else 2

        poly = [(int(p[0]), int(p[1])) for p in pts]
        draw.polygon(poly, outline=color)
        if not removed:
            draw.line(poly + [poly[0]], fill=color, width=width)

        x0 = min(p[0] for p in pts)
        y0 = min(p[1] for p in pts)
        draw.text((int(x0), max(0, int(y0) - 16)), f"#{idx}", font=font, fill=color)

    cx0, cy0, cx1, cy1 = crop_box
    draw.rectangle([cx0, cy0, cx1, cy1], outline=_COLOR_CROP, width=3)

    return out


# ---------------------------------------------------------------------------
# API result parsing & state initialisation
# ---------------------------------------------------------------------------


def _load_api_result(json_path: Path) -> list[dict] | None:
    """Return a list of ``{transcription, points}`` dicts or ``None`` on error."""
    if not json_path.exists():
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None

    details = data.get("details", {})
    if isinstance(details, dict):
        inner = details.get("details", [])
        if isinstance(inner, list) and inner:
            return [
                {
                    "transcription": str(d.get("transcription", "")),
                    "points": [[int(c) for c in p] for p in d.get("points", [])],
                }
                for d in inner
                if isinstance(d, dict) and d.get("transcription")
            ]

    result_bbox = data.get("result_bbox", [])
    if isinstance(result_bbox, list) and result_bbox:
        entries = []
        for item in result_bbox:
            if isinstance(item, list) and len(item) == 2:
                pts_raw, text_conf = item
                text = text_conf[0] if isinstance(text_conf, list) else str(text_conf)
                pts = [[int(c) for c in p] for p in pts_raw]
                entries.append({"transcription": str(text), "points": pts})
        if entries:
            return entries

    return None


def _sino_staging_path(document_name: str) -> Path:
    """Return the path to the Sino-Nom staging JSONL file."""
    return Path(document_name) / "ch" / "ocr_result_staging.jsonl"


def _sync_sino_staging_file(
    confirmed_pages: dict[int, dict], document_name: str
) -> None:
    """Rewrite the Sino-Nom staging file with all confirmed pages in JSONL format."""
    staging = _sino_staging_path(document_name)
    staging.parent.mkdir(parents=True, exist_ok=True)
    with staging.open("w", encoding="utf-8") as f:
        for idx in sorted(confirmed_pages):
            page_dict = confirmed_pages[idx]
            if page_dict is not None:
                f.write(json.dumps(page_dict, ensure_ascii=False) + "\n")


def _load_sino_staging(document_name: str) -> list[PPOCRLabelPage]:
    """Load confirmed pages from ``ocr_result_staging.jsonl`` or fallback ``Label.txt``."""
    staging = _sino_staging_path(document_name)
    pages: list[PPOCRLabelPage] = []
    if staging.exists():
        for line in staging.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    pages.append(PPOCRLabelPage.model_validate_json(line))
                except Exception:
                    pass
        if pages:
            return pages

    label_path = Path(document_name) / "ch" / "Label.txt"
    if label_path.exists():
        try:
            return parse_label_txt(label_path)
        except Exception:
            pass
    return pages


def _reconstruct_bbox_state_from_staged(
    raw_api: list[dict] | None,
    staged_page: PPOCRLabelPage,
) -> list[dict]:
    """Rebuild ``sino_bbox_state_<index>`` from API results and a staged page.

    Boxes present in *staged_page* are marked ``removed=False``; boxes from
    *raw_api* absent from *staged_page* are marked ``removed=True`` so they can
    still be restored in the UI.
    """
    if not raw_api:
        return [
            {
                "original_index": i + 1,
                "transcription": ann.transcription,
                "points": ann.points,
                "removed": False,
            }
            for i, ann in enumerate(staged_page.annotations)
        ]

    remaining_staged = list(staged_page.annotations)
    reconstructed: list[dict] = []

    for i, r in enumerate(raw_api):
        r_pts = r["points"]
        r_norm = normalize_transcription(r["transcription"])
        matched_pos: int | None = None
        for j, ann in enumerate(remaining_staged):
            if ann.points == r_pts and ann.transcription == r_norm:
                matched_pos = j
                break
        if matched_pos is not None:
            remaining_staged.pop(matched_pos)
            removed = False
        else:
            removed = True
        reconstructed.append(
            {
                "original_index": i + 1,
                "transcription": r["transcription"],
                "points": r_pts,
                "removed": removed,
            }
        )

    next_idx = len(reconstructed) + 1
    for ann in remaining_staged:
        reconstructed.append(
            {
                "original_index": next_idx,
                "transcription": ann.transcription,
                "points": ann.points,
                "removed": False,
            }
        )
        next_idx += 1

    return reconstructed


def _init_bbox_state(
    index: int,
    json_path: Path,
    staged_page: PPOCRLabelPage | None = None,
) -> None:
    """Populate ``sino_bbox_state_<index>`` from staging or the API result JSON."""
    key = f"sino_bbox_state_{index}"
    if key in st.session_state:
        return
    raw = _load_api_result(json_path)
    if staged_page is not None:
        st.session_state[key] = _reconstruct_bbox_state_from_staged(raw, staged_page)
        return
    if raw is None:
        st.session_state[key] = []
        return
    st.session_state[key] = [
        {
            "original_index": i + 1,
            "transcription": r["transcription"],
            "points": r["points"],
            "removed": False,
        }
        for i, r in enumerate(raw)
    ]


# ---------------------------------------------------------------------------
# Pure OCR extraction & prefetch helpers (thread-safe, no st.* calls)
# ---------------------------------------------------------------------------


def _extract_page_number_for_image(
    img_path: Path,
    crop_box: tuple[int, int, int, int],
) -> dict:
    """Run Tesseract + VLM page-number extraction on *img_path* cropped to *crop_box*."""
    bgr = _load_image(img_path)
    if bgr is None:
        return {
            "tess": "",
            "vlm": "",
            "tess_raw": "",
            "vlm_raw": "",
            "tess_error": f"Could not read image: {img_path}",
            "vlm_error": f"Could not read image: {img_path}",
        }

    x0, y0, x1, y1 = crop_box
    crop_bgr = _crop_region(bgr, x0, y0, x1, y1)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

    tess_digits = ""
    vlm_digits = ""
    tess_raw = ""
    vlm_raw = ""
    tess_error = ""
    vlm_error = ""

    try:
        tess = PageNumberTesseractOCR()
        tess_digits = tess.run(crop_rgb)
        tess_raw = tess.raw_text
    except Exception as exc:
        tess_error = str(exc)

    try:
        vlm = PageNumberVLMOCR()
        vlm_digits = vlm.run(crop_rgb)
        vlm_raw = vlm.raw_text
    except Exception as exc:
        vlm_error = str(exc)

    return {
        "tess": tess_digits,
        "vlm": vlm_digits,
        "tess_raw": tess_raw,
        "vlm_raw": vlm_raw,
        "tess_error": tess_error,
        "vlm_error": vlm_error,
    }


def _start_bg_ocr(
    idx: int,
    img_path: Path,
    crop_box: tuple[int, int, int, int],
) -> None:
    """Launch background OCR for *idx* if not already running or cached."""
    with _PREFETCH_LOCK:
        if idx in _PREFETCH_IN_PROGRESS or idx in _PREFETCH_CACHE:
            return
        _PREFETCH_IN_PROGRESS.add(idx)

    def _bg_task(
        target_idx: int = idx,
        p: Path = img_path,
        cbox: tuple[int, int, int, int] = crop_box,
    ) -> None:
        try:
            res_bg = _extract_page_number_for_image(p, cbox)
            with _PREFETCH_LOCK:
                _PREFETCH_CACHE[target_idx] = res_bg
        except Exception as exc:
            with _PREFETCH_LOCK:
                _PREFETCH_CACHE[target_idx] = {
                    "tess": "",
                    "vlm": "",
                    "tess_raw": "",
                    "vlm_raw": "",
                    "tess_error": str(exc),
                    "vlm_error": str(exc),
                }
        finally:
            with _PREFETCH_LOCK:
                _PREFETCH_IN_PROGRESS.discard(target_idx)

    threading.Thread(target=_bg_task, daemon=True).start()


def _pick_extracted_page_number(result: dict | None) -> str:
    """Return the preferred extracted page number (VLM first, Tesseract fallback)."""
    if not result:
        return ""
    return str(result.get("vlm") or result.get("tess") or "")


def _get_page_num_str(
    index: int, confirmed_pages: dict[int, dict] | None = None
) -> str:
    """Return the persisted page number string for *index* across page switches."""
    widget_key = f"sino_page_num_{index}"
    if widget_key in st.session_state:
        return str(st.session_state[widget_key])
    page_numbers: dict[int, str] = st.session_state.get("sino_page_numbers", {})
    if index in page_numbers:
        return str(page_numbers[index])
    if confirmed_pages and index in confirmed_pages and confirmed_pages[index]:
        for ann in confirmed_pages[index].get("annotations", []):
            num = ann.get("document_page_number")
            if num is not None:
                return str(num)
    return ""


def _apply_ocr_result_to_page_num(
    idx: int, result: dict, confirmed: bool
) -> None:
    """Populate the page-number state from *result* when appropriate."""
    extracted = _pick_extracted_page_number(result)
    force_idx = st.session_state.get("sino_force_ocr_populate")
    forced = force_idx == idx
    if forced:
        st.session_state.pop("sino_force_ocr_populate", None)

    page_numbers: dict[int, str] = st.session_state.setdefault("sino_page_numbers", {})
    existing = page_numbers.get(idx, "") or str(
        st.session_state.get(f"sino_page_num_{idx}", "")
    )
    if extracted and (forced or not confirmed or not existing):
        page_numbers[idx] = extracted
        st.session_state[f"sino_page_num_{idx}"] = extracted


def _check_bg_ocr_and_status(curr_idx: int, total_pages: int, confirmed: bool) -> None:
    """Poll background OCR for *curr_idx* and display status for current/next page."""
    with _PREFETCH_LOCK:
        curr_ready_data = _PREFETCH_CACHE.pop(curr_idx, None)
        curr_running = curr_idx in _PREFETCH_IN_PROGRESS

    if curr_ready_data is not None:
        st.session_state.sino_page_cache[curr_idx] = curr_ready_data
        _apply_ocr_result_to_page_num(curr_idx, curr_ready_data, confirmed)
        try:
            st.rerun(scope="app")
        except TypeError:
            st.rerun()

    if curr_running:
        st.info(
            f"⏳ Running Tesseract + VLM OCR in background for Image {curr_idx + 1}…"
        )

    next_idx = curr_idx + 1
    if next_idx < total_pages:
        with _PREFETCH_LOCK:
            next_running = next_idx in _PREFETCH_IN_PROGRESS
            next_ready = (
                next_idx in _PREFETCH_CACHE
                or next_idx in st.session_state.get("sino_page_cache", {})
            )
        if next_running:
            st.caption(
                f"⚡ Background OCR running for next image (Image {next_idx + 1} of {total_pages})..."
            )
        elif next_ready:
            st.caption(
                f"✅ Next image (Image {next_idx + 1}) OCR pre-computed and ready."
            )


if hasattr(st, "fragment"):

    @st.fragment(run_every="0.5s")
    def _render_prefetch_status(
        curr_idx: int, total_pages: int, confirmed: bool
    ) -> None:
        """Render live auto-updating background OCR & prefetch indicator."""
        _check_bg_ocr_and_status(curr_idx, total_pages, confirmed)

else:

    def _render_prefetch_status(
        curr_idx: int, total_pages: int, confirmed: bool
    ) -> None:
        """Render static background OCR & prefetch indicator."""
        _check_bg_ocr_and_status(curr_idx, total_pages, confirmed)


# ---------------------------------------------------------------------------
# Crop-area slider controls & OCR display
# ---------------------------------------------------------------------------


def _render_crop_sliders(img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Render shared crop-area sliders and return (x0, y0, x1, y1)."""
    st.markdown("#### Page number crop & extraction")
    st.caption("Orange box = shared crop region across all pages.")

    def _init(key: str, default: int) -> None:
        if key not in st.session_state:
            st.session_state[key] = default

    _init("sino_crop_x_min", max(0, img_w - 200))
    _init("sino_crop_x_max", img_w)
    _init("sino_crop_y_min", max(0, img_h - 120))
    _init("sino_crop_y_max", img_h)

    col_x, col_y = st.columns(2)

    with col_x:
        x_range = st.slider(
            "X range",
            min_value=0,
            max_value=max(1, img_w),
            value=(
                int(st.session_state["sino_crop_x_min"]),
                int(st.session_state["sino_crop_x_max"]),
            ),
            key="sino_crop_x_slider",
        )
        st.session_state["sino_crop_x_min"] = x_range[0]
        st.session_state["sino_crop_x_max"] = x_range[1]
        cx1, cx2 = st.columns(2)
        with cx1:
            st.number_input(
                "x_min",
                min_value=0,
                max_value=max(1, img_w),
                step=1,
                key="sino_crop_x_min",
            )
        with cx2:
            st.number_input(
                "x_max",
                min_value=0,
                max_value=max(1, img_w),
                step=1,
                key="sino_crop_x_max",
            )

    with col_y:
        y_range = st.slider(
            "Y range",
            min_value=0,
            max_value=max(1, img_h),
            value=(
                int(st.session_state["sino_crop_y_min"]),
                int(st.session_state["sino_crop_y_max"]),
            ),
            key="sino_crop_y_slider",
        )
        st.session_state["sino_crop_y_min"] = y_range[0]
        st.session_state["sino_crop_y_max"] = y_range[1]
        cy1, cy2 = st.columns(2)
        with cy1:
            st.number_input(
                "y_min",
                min_value=0,
                max_value=max(1, img_h),
                step=1,
                key="sino_crop_y_min",
            )
        with cy2:
            st.number_input(
                "y_max",
                min_value=0,
                max_value=max(1, img_h),
                step=1,
                key="sino_crop_y_max",
            )

    return (
        int(st.session_state["sino_crop_x_min"]),
        int(st.session_state["sino_crop_y_min"]),
        int(st.session_state["sino_crop_x_max"]),
        int(st.session_state["sino_crop_y_max"]),
    )


def _render_page_number_controls(
    img_path: Path,
    index: int,
    crop_box: tuple[int, int, int, int],
    result: dict | None,
) -> None:
    """Render Re-run button, normalized OCR results, and editable page number."""
    btn_label = (
        "🔄 Re-run page number extraction"
        if st.session_state.get("sino_ocr_started") and result is not None
        else "🔍 Extract page number"
    )
    if st.button(btn_label, key=f"sino_extract_btn_{index}"):
        st.session_state["sino_ocr_started"] = True
        st.session_state["sino_crop_signature"] = crop_box
        st.session_state["sino_force_ocr_populate"] = index
        st.session_state.sino_page_cache.pop(index, None)
        with _PREFETCH_LOCK:
            _PREFETCH_CACHE.pop(index, None)
        _start_bg_ocr(index, img_path, crop_box)
        st.rerun()

    page_num_key = f"sino_page_num_{index}"
    page_numbers: dict[int, str] = st.session_state.setdefault("sino_page_numbers", {})

    if result:
        tess_digits = result.get("tess", "")
        vlm_digits = result.get("vlm", "")
        tess_error = result.get("tess_error", "")
        vlm_error = result.get("vlm_error", "")

        col_t, col_v = st.columns(2)
        with col_t:
            st.markdown("**Tesseract (digits)**")
            if tess_error:
                st.error(f"Error: {tess_error}")
            else:
                st.code(tess_digits or "(empty)")
        with col_v:
            st.markdown("**VLM (digits)**")
            if vlm_error:
                st.warning(f"Error: {vlm_error}")
            else:
                st.code(vlm_digits or "(empty)")

        if tess_digits and vlm_digits and tess_digits != vlm_digits:
            st.warning(
                f"⚠️ Tesseract ({tess_digits!r}) and VLM ({vlm_digits!r}) disagree. "
                "Please verify and type the correct number below."
            )

        if page_num_key not in st.session_state:
            st.session_state[page_num_key] = page_numbers.get(
                index, _pick_extracted_page_number(result)
            )
        val = st.text_input(
            "✏️ Document page number (edit if incorrect)", key=page_num_key
        )
        page_numbers[index] = val
    else:
        if page_num_key not in st.session_state:
            st.session_state[page_num_key] = page_numbers.get(index, "")
        val = st.text_input(
            "✏️ Document page number (type manually if OCR failed)",
            key=page_num_key,
        )
        page_numbers[index] = val


def _render_bbox_list(index: int) -> None:
    """Render active bboxes with Remove buttons and removed bboxes with Restore."""
    st.markdown("#### Bounding boxes")
    bbox_key = f"sino_bbox_state_{index}"
    bbox_states: list[dict] = st.session_state.get(bbox_key, [])

    if not bbox_states:
        st.warning(
            "No bounding boxes loaded for this page. "
            "Check that the API result JSON exists in `api_result/`."
        )
        return

    active = [e for e in bbox_states if not e.get("removed")]
    removed = [e for e in bbox_states if e.get("removed")]

    st.caption(
        f"🟢 Active ({len(active)}) — kept in Label.txt · 🔴 Removed ({len(removed)})"
    )

    for entry in active:
        orig_idx = entry["original_index"]
        transcription = entry["transcription"]
        preview = transcription[:25] + ("…" if len(transcription) > 25 else "")
        btn_col, text_col = st.columns([1, 3])
        with text_col:
            st.markdown(f"**#{orig_idx}** {preview}")
        with btn_col:
            if st.button(
                "Remove", key=f"sino_remove_{index}_{orig_idx}", type="secondary"
            ):
                for e in bbox_states:
                    if e["original_index"] == orig_idx:
                        e["removed"] = True
                st.session_state[bbox_key] = bbox_states
                st.rerun()

    if removed:
        with st.expander(
            f"🔴 Removed ({len(removed)}) — click to restore", expanded=False
        ):
            for entry in removed:
                orig_idx = entry["original_index"]
                transcription = entry["transcription"]
                preview = transcription[:25] + ("…" if len(transcription) > 25 else "")
                btn_col, text_col = st.columns([1, 3])
                with text_col:
                    st.markdown(f"**#{orig_idx}** {preview}")
                with btn_col:
                    if st.button(
                        "Restore",
                        key=f"sino_restore_{index}_{orig_idx}",
                        type="secondary",
                    ):
                        for e in bbox_states:
                            if e["original_index"] == orig_idx:
                                e["removed"] = False
                        st.session_state[bbox_key] = bbox_states
                        st.rerun()
    else:
        st.caption("No removed bboxes.")


# ---------------------------------------------------------------------------
# Export helpers & st.dialog
# ---------------------------------------------------------------------------


def _build_ppocr_page(
    image_path_str: str,
    bbox_states: list[dict],
    document_page_number: int | None,
) -> PPOCRLabelPage:
    """Build a :class:`PPOCRLabelPage` from the current bbox state."""
    annotations: list[PPOCRLabelAnnotation] = []
    for entry in bbox_states:
        if entry.get("removed"):
            continue
        pts = entry["points"]
        if len(pts) != 4:
            continue
        int_pts = [[int(p[0]), int(p[1])] for p in pts]
        try:
            annotations.append(
                PPOCRLabelAnnotation(
                    transcription=entry["transcription"],
                    points=int_pts,
                    document_page_number=document_page_number,
                    align_to=None,
                )
            )
        except Exception:
            continue
    return PPOCRLabelPage(image_path=image_path_str, annotations=annotations)


def _perform_export(
    image_files: list[Path],
    document_name: str,
    confirmed_flags: dict[int, bool],
    *,
    overwrite: bool = False,
) -> tuple[int, Path, Path]:
    """Write Label.txt and fileState.txt for all confirmed pages."""
    output_dir = Path(document_name) / "ch"
    label_path = output_dir / "Label.txt"
    state_path = output_dir / "fileState.txt"

    pages_to_write: list[PPOCRLabelPage] = []
    confirmed_pages: dict[int, dict] = st.session_state.get("sino_confirmed_pages", {})
    for i, img_path in enumerate(image_files):
        if not confirmed_flags.get(i):
            continue
        bbox_key = f"sino_bbox_state_{i}"
        if bbox_key in st.session_state:
            image_path_str = f"ch/{img_path.name}"
            bbox_states: list[dict] = st.session_state[bbox_key]
            raw_num = _get_page_num_str(i, confirmed_pages=confirmed_pages)
            doc_page = parse_page_number(raw_num) if raw_num else None
            pages_to_write.append(
                _build_ppocr_page(image_path_str, bbox_states, doc_page)
            )
        elif i in confirmed_pages and confirmed_pages[i] is not None:
            pages_to_write.append(PPOCRLabelPage.model_validate(confirmed_pages[i]))
        else:
            pages_to_write.append(
                PPOCRLabelPage(image_path=f"ch/{img_path.name}", annotations=[])
            )

    if not pages_to_write:
        raise ValueError("No confirmed pages to export.")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_label_txt(pages_to_write, label_path, overwrite=overwrite)
    write_file_state_txt(pages_to_write, state_path, overwrite=overwrite)
    return len(pages_to_write), label_path, state_path


if hasattr(st, "dialog"):

    @st.dialog("⚠️ Export Files Already Exist")
    def _confirm_overwrite_export_dialog(
        image_files: list[Path],
        document_name: str,
        confirmed_flags: dict[int, bool],
    ) -> None:
        """Modal dialog to confirm overwriting existing Label.txt / fileState.txt."""
        export_dir = Path(document_name) / "ch"
        st.warning(f"`Label.txt` or `fileState.txt` already exists in `{export_dir}`.")
        st.write("Do you want to overwrite the existing export?")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Yes, Overwrite", type="primary", use_container_width=True):
                try:
                    n_pages, label_p, state_p = _perform_export(
                        image_files, document_name, confirmed_flags, overwrite=True
                    )
                    st.session_state["sino_export_alert"] = (
                        "success",
                        f"✅ Exported {n_pages} page(s) to `{label_p}` and `{state_p}`.",
                    )
                except Exception as exc:
                    st.session_state["sino_export_alert"] = (
                        "error",
                        f"Export failed: {exc}",
                    )
                st.rerun()
        with col2:
            if st.button("Cancel", use_container_width=True):
                st.rerun()


def _handle_export_request(
    image_files: list[Path],
    document_name: str,
    confirmed_flags: dict[int, bool],
) -> None:
    """Handle export with st.dialog overwrite protection (and inline fallback)."""
    output_dir = Path(document_name) / "ch"
    label_path = output_dir / "Label.txt"
    state_path = output_dir / "fileState.txt"
    files_exist = label_path.exists() or state_path.exists()

    if files_exist and not st.session_state.get("sino_overwrite_approved", False):
        if hasattr(st, "dialog"):
            _confirm_overwrite_export_dialog(
                image_files, document_name, confirmed_flags
            )
        else:
            st.session_state["sino_show_overwrite_warning"] = True
            st.rerun()
    else:
        st.session_state["sino_overwrite_approved"] = False
        st.session_state["sino_show_overwrite_warning"] = False
        try:
            n_pages, label_p, state_p = _perform_export(
                image_files, document_name, confirmed_flags, overwrite=True
            )
            st.session_state["sino_export_alert"] = (
                "success",
                f"✅ Exported {n_pages} page(s) to `{label_p}` and `{state_p}`.",
            )
        except Exception as exc:
            st.session_state["sino_export_alert"] = ("error", f"Export failed: {exc}")
        st.rerun()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Main entry point for the Sino-Nom OCR Review page."""
    st.header("3. OCR Review — Sino-Nom (Hán Nôm)")

    if "document_name" not in st.session_state:
        st.session_state.document_name = ""

    with st.expander("⚙️ Settings", expanded=not st.session_state.get("document_name")):
        st.text_input(
            "Document name (folder name)",
            key="document_name",
            help="The root folder of the document, e.g. 'T1_Sách Truyện Các Thánh (Tháng 1)'",
        )

    document_name = st.session_state.get("document_name", "").strip()
    if not document_name:
        st.warning(
            "⚠️ No document specified. Enter the document name above or extract "
            "a document on Page 1 (1_upload_document)."
        )
        st.stop()

    ch_dir = Path(document_name) / "ch"
    api_dir = Path(document_name) / "api_result"

    if not ch_dir.is_dir():
        st.warning(
            f"⚠️ Sino-Nom image folder `{ch_dir}` not found. "
            "Extract images for this document first (Page 1, language = Hán Nôm)."
        )
        st.stop()

    image_files = sorted(ch_dir.glob("*.jpg"))
    if not image_files:
        st.warning(f"⚠️ No `.jpg` images found in `{ch_dir}`.")
        st.stop()

    total = len(image_files)
    sino_sig = f"{document_name}_{total}"

    if st.session_state.get("sino_images_signature") != sino_sig:
        st.session_state.sino_images_signature = sino_sig
        st.session_state.sino_current_index = 0
        st.session_state.sino_page_cache = {}
        st.session_state.sino_confirmed_flags = {}
        st.session_state.sino_confirmed_pages = {}
        st.session_state.sino_page_numbers = {}
        st.session_state.pop("sino_force_ocr_populate", None)
        for k in list(st.session_state.keys()):
            if k.startswith(("sino_bbox_state_", "sino_page_num_")):
                del st.session_state[k]

        name_to_idx = {p.name: idx for idx, p in enumerate(image_files)}
        for sp in _load_sino_staging(document_name):
            p_idx = name_to_idx.get(Path(sp.image_path).name)
            if p_idx is None:
                continue
            st.session_state.sino_confirmed_flags[p_idx] = True
            st.session_state.sino_confirmed_pages[p_idx] = sp.model_dump()
            doc_nums = [
                a.document_page_number
                for a in sp.annotations
                if a.document_page_number is not None
            ]
            if doc_nums:
                val = str(doc_nums[0])
                st.session_state.sino_page_numbers[p_idx] = val
                st.session_state[f"sino_page_num_{p_idx}"] = val

    if "sino_current_index" not in st.session_state:
        st.session_state.sino_current_index = 0
    if "sino_confirmed_flags" not in st.session_state:
        st.session_state.sino_confirmed_flags = {}
    if "sino_confirmed_pages" not in st.session_state:
        st.session_state.sino_confirmed_pages = {}
    if "sino_page_cache" not in st.session_state:
        st.session_state.sino_page_cache = {}

    confirmed_flags: dict[int, bool] = st.session_state.sino_confirmed_flags
    confirmed_pages: dict[int, dict] = st.session_state.sino_confirmed_pages
    index = max(0, min(int(st.session_state.sino_current_index), total - 1))
    st.session_state.sino_current_index = index
    n_confirmed = sum(1 for i in range(total) if confirmed_flags.get(i))

    # ------------------------------------------------------------------
    # Progress bar & persistent export alert
    # ------------------------------------------------------------------
    st.progress(
        n_confirmed / total if total else 0, text=f"{n_confirmed}/{total} confirmed"
    )

    alert = st.session_state.pop("sino_export_alert", None)
    if alert:
        kind, msg = alert
        if kind == "success":
            st.success(msg)
        else:
            st.error(msg)

    # ------------------------------------------------------------------
    # Top horizontal navigation bar (matching 3_ocr_viet.py callback pattern)
    # ------------------------------------------------------------------
    def _format_image_option(i: int) -> str:
        flag = "✅" if confirmed_flags.get(i) else "🔲"
        return f"{flag} Image {i + 1}/{total} — {image_files[i].name}"

    def _on_image_select() -> None:
        selected_i = st.session_state.get("sino_image_selectbox")
        if isinstance(selected_i, int) and 0 <= selected_i < total:
            st.session_state.sino_current_index = selected_i
            st.session_state["sino_image_selectbox"] = selected_i

    def _go_prev() -> None:
        if st.session_state.sino_current_index > 0:
            st.session_state.sino_current_index -= 1
            st.session_state["sino_image_selectbox"] = (
                st.session_state.sino_current_index
            )

    def _go_next() -> None:
        if st.session_state.sino_current_index < total - 1:
            st.session_state.sino_current_index += 1
            st.session_state["sino_image_selectbox"] = (
                st.session_state.sino_current_index
            )

    raw_box_val = st.session_state.get("sino_image_selectbox")
    if not isinstance(raw_box_val, int) or raw_box_val != index:
        st.session_state["sino_image_selectbox"] = index

    nav_prev, nav_jump, nav_next = st.columns([1, 4, 1])
    with nav_prev:
        st.button(
            "← Previous Image",
            disabled=(index == 0),
            key="sino_btn_prev_top",
            on_click=_go_prev,
            use_container_width=True,
        )
    with nav_jump:
        st.selectbox(
            "Select Image to Review",
            options=list(range(total)),
            index=index,
            format_func=_format_image_option,
            key="sino_image_selectbox",
            on_change=_on_image_select,
            label_visibility="collapsed",
        )
    with nav_next:
        st.button(
            "Next Image →",
            disabled=(index >= total - 1),
            key="sino_btn_next_top",
            on_click=_go_next,
            use_container_width=True,
        )

    # ------------------------------------------------------------------
    # Load current image & API result
    # ------------------------------------------------------------------
    img_path = image_files[index]
    bgr = _load_image(img_path)
    if bgr is None:
        st.error(f"Could not read image: `{img_path}`")
        st.stop()

    img_h, img_w = bgr.shape[:2]

    if confirmed_flags.get(index):
        st.success(f"✅ This page is confirmed. ({img_path.name})")
    else:
        st.caption(f"📄 {img_path.name}  |  {img_w}×{img_h} px")

    json_path = api_dir / (img_path.stem + "_response.json")
    if not json_path.exists():
        st.warning(
            f"⚠️ API result not found: `{json_path}`. "
            "Bounding box list will be empty for this page."
        )
    staged_raw = confirmed_pages.get(index)
    staged_page = PPOCRLabelPage.model_validate(staged_raw) if staged_raw else None
    _init_bbox_state(index, json_path, staged_page=staged_page)

    # ------------------------------------------------------------------
    # Combined 2-column workspace
    # ------------------------------------------------------------------
    st.divider()
    col_img, col_action = st.columns([2, 3])

    with col_action:
        col_bounding_box, col_crop = st.columns([1.5, 1])

        with col_crop:
            crop_box = _render_crop_sliders(img_w, img_h)

            # Invalidate OCR cache and pause auto-OCR if crop box changed
            if st.session_state.get("sino_crop_signature") != crop_box:
                st.session_state["sino_crop_signature"] = crop_box
                st.session_state["sino_ocr_started"] = False
                st.session_state.sino_page_cache = {}
                with _PREFETCH_LOCK:
                    _PREFETCH_CACHE.clear()
                    _PREFETCH_IN_PROGRESS.clear()

            if st.session_state.get("sino_ocr_started", False):
                # Move prefetched result into session cache if already ready
                with _PREFETCH_LOCK:
                    if index in _PREFETCH_CACHE:
                        st.session_state.sino_page_cache[index] = _PREFETCH_CACHE.pop(
                            index
                        )
                        _apply_ocr_result_to_page_num(
                            index,
                            st.session_state.sino_page_cache[index],
                            bool(confirmed_flags.get(index)),
                        )

                # Start background OCR for current image if not cached yet (non-blocking)
                if index not in st.session_state.sino_page_cache:
                    _start_bg_ocr(index, img_path, crop_box)

                # Background prefetch for next image
                next_index = index + 1
                if (
                    next_index < total
                    and next_index not in st.session_state.sino_page_cache
                ):
                    _start_bg_ocr(next_index, image_files[next_index], crop_box)

                _render_prefetch_status(index, total, bool(confirmed_flags.get(index)))
            else:
                st.caption(
                    "ℹ️ Adjust the orange crop box, then click **Extract page number** to run OCR."
                )

            ocr_res = st.session_state.sino_page_cache.get(index)
            _render_page_number_controls(img_path, index, crop_box, ocr_res)

        with col_bounding_box:
            _render_bbox_list(index)

        st.divider()
        confirm_label = (
            "✅ Confirm page"
            if not confirmed_flags.get(index)
            else "🔄 Re-confirm page"
        )
        if st.button(confirm_label, type="primary", use_container_width=True):
            bbox_states = st.session_state.get(f"sino_bbox_state_{index}", [])
            raw_num = _get_page_num_str(index, confirmed_pages=confirmed_pages)
            doc_page = parse_page_number(raw_num) if raw_num else None
            page_obj = _build_ppocr_page(f"ch/{img_path.name}", bbox_states, doc_page)
            st.session_state.setdefault("sino_page_numbers", {})[index] = raw_num

            confirmed_flags[index] = True
            st.session_state.sino_confirmed_flags = confirmed_flags
            confirmed_pages[index] = page_obj.model_dump()
            st.session_state.sino_confirmed_pages = confirmed_pages

            try:
                _sync_sino_staging_file(confirmed_pages, document_name)
            except Exception as exc:
                st.error(f"Could not write staging file: {exc}")

            if index + 1 < total:
                st.session_state.sino_current_index = index + 1
            st.rerun()

    with col_img:
        bbox_states: list[dict] = st.session_state.get(f"sino_bbox_state_{index}", [])
        combined_pil = _draw_combined_overlay(_bgr_to_pil(bgr), bbox_states, crop_box)
        st.image(
            combined_pil,
            caption="Orange = crop area · Green = kept · Red = removed",
            use_container_width=True,
        )

    # ------------------------------------------------------------------
    # Bottom: Export
    # ------------------------------------------------------------------

    st.divider()
    st.subheader(f"Export ({n_confirmed}/{total} confirmed)")
    label_path = Path(document_name) / "ch" / "Label.txt"
    state_path = Path(document_name) / "ch" / "fileState.txt"

    if st.session_state.get("sino_show_overwrite_warning"):
        st.warning(
            f"⚠️ `{label_path}` or `{state_path}` already exist. "
            "Click below to overwrite."
        )
        col_ow, col_cancel = st.columns(2)
        with col_ow:
            if st.button("⚠️ Overwrite", type="primary", use_container_width=True):
                st.session_state["sino_overwrite_approved"] = True
                _handle_export_request(image_files, document_name, confirmed_flags)
        with col_cancel:
            if st.button("Cancel", use_container_width=True):
                st.session_state["sino_show_overwrite_warning"] = False
                st.rerun()
    else:
        if st.button(
            f"💾 Save all confirmed pages ({n_confirmed})",
            type="primary",
            disabled=(n_confirmed == 0),
        ):
            _handle_export_request(image_files, document_name, confirmed_flags)

    if label_path.exists():
        try:
            lbl_content = label_path.read_text(encoding="utf-8")
            st.download_button(
                "⬇️ Download Label.txt",
                data=lbl_content,
                file_name="Label.txt",
                mime="text/plain",
            )
        except Exception:
            pass


if __name__ == "__main__":
    main()
