#!/usr/bin/env python3
"""
highlight_diff.py

Đọc từ <tên-tài-liệu>_align_punctuation.xlsx (đã có màu gốc từ align + dấu câu),
sau đó:
  1. Xác định các vị trí khác biệt dựa vào màu token trong ch_txt:
       - Mismatch (đỏ: FF0000 / D32F2F) → tô VÀNG (#FFFF00) cho cả ch_txt và vi_txt ở vị trí tương ứng
       - Similarity / OCR fallback (vàng / xanh lá / xanh dương) → tô LẠI thành ĐEN (#000000)
       - Match (đen) → giữ nguyên đen
       - [MASK] → luôn giữ đen và không đưa vào text_diff
  2. Xử lý underscore (_):
       - Loại bỏ underscore khỏi ch_txt và vi_txt khi xuất file để đếm index (pos) chính xác.
       - Nếu underscore có màu đỏ đi kèm với ký tự có màu đỏ liền kề (từ đa âm tiết) → gộp vào cùng phần tử text_diff.
       - Nếu underscore có màu đỏ nhưng vế đó không có ký tự có màu tương ứng (dư/thiếu từ) → vế đó ghi pos=[], sub_text="".
  3. Tạo cột text_diff dạng JSON theo đúng quy ước vị trí (Unicode code point, NFC, khoảng nửa mở [start, end)).
  4. Xuất file mới <tên-tài-liệu>.xlsx gồm 5 cột: img_id, sentence_id, ch_txt, vi_txt, text_diff.
     Trong đó img_id = sentence_id + ".jpg".

Usage:
    .venv/bin/python3 highlight_diff.py --config configs/alignment_configs/<tên>.yaml

Output (cùng thư mục với _align_punctuation.xlsx):
    <tên-tài-liệu>.xlsx
"""

import argparse
import json
import sys
import unicodedata
from pathlib import Path

import yaml
from openpyxl import Workbook, load_workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

# ---------------------------------------------------------------------------
# Màu sắc (ARGB 8 hex, uppercase)
# ---------------------------------------------------------------------------
ARGB_BLACK = "FF000000"
ARGB_RED = "FFFF0000"
ARGB_YELLOW = "FFFFFF00"

# Các màu được coi là "mismatch" → tô vàng
MISMATCH_COLORS = {
    "FF0000", "D32F2F",
    "FFFF0000", "FFD32F2F",
}

# Các màu được coi là "đã match" (similarity / ocr_fallback) → tô lại thành đen
RECOLOR_TO_BLACK_COLORS = {
    "FFFF00", "D99A00",
    "008000", "0000FF",
    "FFFFFF00", "FFD99A00",
    "FF008000", "FF0000FF",
}

MASK_TOKEN = "[MASK]"
PLACEHOLDER_CHAR = "\u3013"  # 〓

BLACK_FONT = InlineFont(color=ARGB_BLACK)
RED_FONT = InlineFont(color=ARGB_RED)
YELLOW_FONT = InlineFont(color=ARGB_YELLOW)


# ---------------------------------------------------------------------------
# Tiện ích màu & ký tự
# ---------------------------------------------------------------------------

def _normalize_color(color_obj) -> str | None:
    """Chuẩn hóa màu về chuỗi hex uppercase (6 hoặc 8 ký tự)."""
    if color_obj is None:
        return None
    if hasattr(color_obj, "rgb"):
        rgb = color_obj.rgb
        if rgb:
            return str(rgb).strip().lstrip("#").upper()
        return None
    if isinstance(color_obj, str):
        c = color_obj.strip().lstrip("#").upper()
        return c if c else None
    return None


def _get_block_color(blk) -> str | None:
    """Lấy màu font (ARGB/hex string) của một TextBlock."""
    if not isinstance(blk, TextBlock):
        return None
    if blk.font and blk.font.color:
        return _normalize_color(blk.font.color)
    return None


def _is_mismatch(color: str | None) -> bool:
    return color in MISMATCH_COLORS


def _is_recolor_black(color: str | None) -> bool:
    return color in RECOLOR_TO_BLACK_COLORS


def _is_black(color: str | None) -> bool:
    return not color or color in {"000000", "FF000000"}


def _is_pure_punct(text: str) -> bool:
    """Kiểm tra chuỗi có phải thuần dấu câu / khoảng trắng không."""
    return bool(text) and all(
        unicodedata.category(c) in ("Po", "Ps", "Pe", "Pi", "Pf", "Pd", "Cc", "Zs", "Zl", "Zp")
        for c in text
    )


def _is_variation_selector(ch: str) -> bool:
    """Kiểm tra ký tự chọn dạng (U+FE00–U+FE0F, U+E0100–U+E01EF)."""
    cp = ord(ch)
    return (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF)


def _is_missing_unicode_or_error(ch: str) -> bool:
    """
    Kiểm tra ký tự thuộc vùng dùng riêng (PUA / Co), chưa gán (Cn), surrogate (Cs),
    ký tự lỗi U+FFFD, hoặc ký tự thay thế 〓 (U+3013).
    """
    cp = ord(ch)
    if cp in (0xFFFD, 0x3013):
        return True
    if (0xE000 <= cp <= 0xF8FF) or (0xF0000 <= cp <= 0xFFFFD) or (0x100000 <= cp <= 0x10FFFD):
        return True
    return unicodedata.category(ch) in ("Co", "Cn", "Cs")


def _clean_ch_token(tok: str) -> tuple[str, bool]:
    """
    Làm sạch token ch_txt:
      - Xóa variation selector.
      - Thay ký tự không có Unicode / PUA / lỗi bằng 〓 (U+3013).
    Trả về (cleaned_text, has_placeholder).
    """
    if tok == MASK_TOKEN:
        return tok, False
    out = []
    has_placeholder = False
    for ch in tok:
        if _is_variation_selector(ch):
            continue
        if _is_missing_unicode_or_error(ch):
            out.append(PLACEHOLDER_CHAR)
            has_placeholder = True
        else:
            out.append(ch)
    return "".join(out), has_placeholder


# ---------------------------------------------------------------------------
# Parse CellRichText thành danh sách alignment tokens & blocks
# ---------------------------------------------------------------------------

def _extract_blocks(cell_value) -> list[tuple[str, str | None]]:
    """
    Chuyển cell_value (CellRichText hoặc str) thành danh sách [(text, color), ...].
    """
    if cell_value is None:
        return []
    if isinstance(cell_value, str):
        return [(cell_value, None)] if cell_value else []
    if not isinstance(cell_value, CellRichText):
        s = str(cell_value)
        return [(s, None)] if s else []

    blocks = []
    for blk in cell_value:
        if isinstance(blk, TextBlock):
            if blk.text:
                blocks.append((blk.text, _get_block_color(blk)))
        elif isinstance(blk, str) and blk:
            blocks.append((blk, None))
    return blocks


def parse_alignment_tokens(cell_value) -> list[tuple[str, str | None]]:
    """
    Trích xuất danh sách token alignment [(token_text, color), ...] từ cell.
    Bỏ qua block thuần khoảng trắng và dấu câu màu đen (được thêm bởi prepare_and_align).
    Giữ lại '_' để ghép cặp 1-1 theo vị trí alignment.
    """
    if isinstance(cell_value, str):
        return [(t, None) for t in cell_value.split() if t]

    tokens = []
    for text, color in _extract_blocks(cell_value):
        stripped = text.strip()
        if not stripped:
            continue
        if _is_black(color) and _is_pure_punct(stripped):
            continue
        tokens.append((stripped, color))
    return tokens


# ---------------------------------------------------------------------------
# Rebuild CellRichText (bỏ underscore) & đồng thời tính vị trí NFC của từng token
# ---------------------------------------------------------------------------

def _trim_rich_blocks(blocks: list[TextBlock]) -> list[TextBlock]:
    """Loại bỏ khoảng trắng thừa ở đầu và cuối danh sách TextBlock."""
    res = list(blocks)
    while res and not res[0].text.strip():
        res.pop(0)
    if res:
        res[0] = TextBlock(res[0].font, res[0].text.lstrip())
    while res and not res[-1].text.strip():
        res.pop()
    if res:
        res[-1] = TextBlock(res[-1].font, res[-1].text.rstrip())
    return [b for b in res if b.text]


def rebuild_cell_and_positions(
    cell_value,
    warn_indices: set[int],
    error_indices: set[int],
    is_ch: bool,
) -> tuple[CellRichText | str, str, dict[int, tuple[int, int]]]:
    """
    Tạo CellRichText mới (đã loại bỏ underscore '_', thay ký tự lỗi/PUA bằng 〓 nếu is_ch=True)
    và tính vị trí chính xác [start, end) của từng alignment token trên chuỗi NFC cuối cùng.

    Returns:
        (rich_text_or_str, plain_nfc, token_pos_map)
    """
    if cell_value is None:
        return "", "", {}

    if isinstance(cell_value, str):
        tokens = [t for t in cell_value.split() if t and t != "_"]
        if is_ch:
            tokens = [_clean_ch_token(t)[0] for t in tokens]
        plain = unicodedata.normalize("NFC", ("" if is_ch else " ").join(tokens))
        return plain, plain, {}

    raw_blocks = _extract_blocks(cell_value)

    # Bước 1: Lọc và gán màu mới cho từng block, loại bỏ '_'
    out_blocks: list[tuple[InlineFont, str, int | None]] = []  # (font, text, align_idx_or_None)
    align_idx = 0

    for text, orig_color in raw_blocks:
        stripped = text.strip()
        if not stripped:
            out_blocks.append((BLACK_FONT, text, None))
            continue

        is_punct_black = _is_black(orig_color) and _is_pure_punct(stripped)
        if is_punct_black:
            out_blocks.append((BLACK_FONT, text, None))
            continue

        # Đây là một alignment token
        cur_idx = align_idx
        align_idx += 1

        if stripped == "_":
            # Loại bỏ underscore (và trailing space của nó)
            continue

        leading = text[: len(text) - len(text.lstrip())]
        trailing = text[len(text.rstrip()) :]

        token_text = _clean_ch_token(stripped)[0] if is_ch else stripped
        if not token_text:
            continue

        if token_text == MASK_TOKEN:
            # [MASK] luôn giữ màu đen, không đưa vào text_diff
            font = BLACK_FONT
            pos_idx = None
        elif cur_idx in error_indices:
            font = RED_FONT
            pos_idx = cur_idx
        elif cur_idx in warn_indices:
            font = YELLOW_FONT
            pos_idx = cur_idx
        else:
            font = BLACK_FONT
            pos_idx = cur_idx

        if leading:
            out_blocks.append((BLACK_FONT, leading, None))
        out_blocks.append((font, unicodedata.normalize("NFC", token_text), pos_idx))
        if trailing:
            out_blocks.append((BLACK_FONT, trailing, None))

    # Bước 2: Trim khoảng trắng đầu/cuối trên out_blocks
    while out_blocks and not out_blocks[0][1].strip():
        out_blocks.pop(0)
    if out_blocks:
        f, t, idx = out_blocks[0]
        out_blocks[0] = (f, t.lstrip(), idx)
    while out_blocks and not out_blocks[-1][1].strip():
        out_blocks.pop()
    if out_blocks:
        f, t, idx = out_blocks[-1]
        out_blocks[-1] = (f, t.rstrip(), idx)

    out_blocks = [(f, t, idx) for (f, t, idx) in out_blocks if t]

    # Bước 3: Tính plain_nfc và token_pos_map
    plain_parts = []
    token_pos_map: dict[int, tuple[int, int]] = {}
    cursor = 0
    rich_blocks: list[TextBlock] = []

    for font, t, pos_idx in out_blocks:
        t_nfc = unicodedata.normalize("NFC", t)
        start = cursor
        end = start + len(t_nfc)
        if pos_idx is not None:
            token_pos_map[pos_idx] = (start, end)
        plain_parts.append(t_nfc)
        cursor = end
        rich_blocks.append(TextBlock(font, t_nfc))

    plain_nfc = "".join(plain_parts)
    if not rich_blocks:
        return "", "", {}
    return CellRichText(rich_blocks), plain_nfc, token_pos_map


# ---------------------------------------------------------------------------
# Xây dựng text_diff
# ---------------------------------------------------------------------------

def build_text_diff(
    ch_tokens: list[tuple[str, str | None]],
    vi_tokens: list[tuple[str, str | None]],
    pos_types: list[str | None],
    ch_plain: str,
    vi_plain: str,
    ch_pos_map: dict[int, tuple[int, int]],
    vi_pos_map: dict[int, tuple[int, int]],
) -> list[dict]:
    """
    Nhóm các vị trí khác biệt liên tiếp cùng loại ("error" hoặc "warn")
    và tạo mảng JSON text_diff.
    """
    n = len(pos_types)
    groups = []
    current = None

    for i in range(n):
        dtype = pos_types[i]
        if dtype is not None:
            if current is None or current["type"] != dtype:
                if current is not None:
                    groups.append(current)
                current = {"type": dtype, "ch_indices": [], "vi_indices": []}
            if i in ch_pos_map:
                current["ch_indices"].append(i)
            if i in vi_pos_map:
                current["vi_indices"].append(i)
        else:
            if current is not None:
                groups.append(current)
                current = None

    if current is not None:
        groups.append(current)

    result = []
    for grp in groups:
        nom_pos_ranges: list[list[int]] = []
        for ci in grp["ch_indices"]:
            s, e = ch_pos_map[ci]
            if nom_pos_ranges and nom_pos_ranges[-1][1] == s:
                nom_pos_ranges[-1][1] = e
            else:
                nom_pos_ranges.append([s, e])

        vi_pos_ranges: list[list[int]] = []
        for vi_i in grp["vi_indices"]:
            s, e = vi_pos_map[vi_i]
            # Gộp nếu liền kề hoặc chỉ cách nhau bởi khoảng trắng
            if vi_pos_ranges and (
                vi_pos_ranges[-1][1] == s
                or vi_plain[vi_pos_ranges[-1][1] : s] == " "
            ):
                vi_pos_ranges[-1][1] = e
            else:
                vi_pos_ranges.append([s, e])

        nom_sub = "".join(ch_plain[s:e] for s, e in nom_pos_ranges)
        vi_sub = "".join(vi_plain[s:e] for s, e in vi_pos_ranges)

        if not nom_pos_ranges and not vi_pos_ranges:
            continue

        result.append({
            "nom_pos": nom_pos_ranges,
            "nom_sub_text": nom_sub,
            "vi_pos": vi_pos_ranges,
            "vi_sub_text": vi_sub,
            "type": grp["type"],
        })

    return result


# ---------------------------------------------------------------------------
# Xử lý từng row
# ---------------------------------------------------------------------------

def process_row(ch_cell_value, vi_cell_value):
    """
    Xử lý 1 hàng. Trả về (new_ch, new_vi, text_diff_list).
    """
    ch_tokens = parse_alignment_tokens(ch_cell_value)
    vi_tokens = parse_alignment_tokens(vi_cell_value)

    n = max(len(ch_tokens), len(vi_tokens))
    warn_ch: set[int] = set()
    warn_vi: set[int] = set()
    error_ch: set[int] = set()
    error_vi: set[int] = set()
    pos_types: list[str | None] = [None] * n

    for i in range(n):
        ch_tok, ch_color = ch_tokens[i] if i < len(ch_tokens) else (None, None)
        vi_tok, _ = vi_tokens[i] if i < len(vi_tokens) else (None, None)

        if ch_tok == MASK_TOKEN or vi_tok == MASK_TOKEN:
            continue

        has_placeholder = False
        if ch_tok is not None and ch_tok != "_":
            _, has_placeholder = _clean_ch_token(ch_tok)

        if has_placeholder:
            pos_types[i] = "error"
            if i < len(ch_tokens):
                error_ch.add(i)
            if i < len(vi_tokens):
                error_vi.add(i)
        elif _is_mismatch(ch_color):
            pos_types[i] = "warn"
            if i < len(ch_tokens):
                warn_ch.add(i)
            if i < len(vi_tokens):
                warn_vi.add(i)

    new_ch, ch_plain, ch_pos_map = rebuild_cell_and_positions(
        ch_cell_value, warn_ch, error_ch, is_ch=True
    )
    new_vi, vi_plain, vi_pos_map = rebuild_cell_and_positions(
        vi_cell_value, warn_vi, error_vi, is_ch=False
    )

    text_diff = build_text_diff(
        ch_tokens, vi_tokens, pos_types, ch_plain, vi_plain, ch_pos_map, vi_pos_map
    )
    return new_ch, new_vi, text_diff


# ---------------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------------

def process_highlight(
    input_xlsx: Path,
    output_xlsx: Path,
    ch_col: str,
    vi_col: str,
    id_col: str,
):
    """Đọc _align_punctuation.xlsx, tô vàng sai biệt, xuất <tên-tài-liệu>.xlsx."""
    print(f"[highlight_diff] Loading: {input_xlsx}")
    wb_in = load_workbook(str(input_xlsx), rich_text=True)
    ws_in = wb_in.active

    header_row = list(ws_in.iter_rows(min_row=1, max_row=1))[0]
    header = {}
    for cell in header_row:
        val = cell.value
        if isinstance(val, CellRichText):
            val = "".join(
                blk.text if isinstance(blk, TextBlock) else str(blk)
                for blk in val
            ).strip()
        elif val is not None:
            val = str(val).strip()
        if val:
            header[val] = cell.column

    for col_name in (ch_col, vi_col, id_col):
        if col_name not in header:
            raise KeyError(f"Column '{col_name}' not found. Available: {list(header.keys())}")

    ch_col_idx = header[ch_col]
    vi_col_idx = header[vi_col]
    id_col_idx = header[id_col]

    wb_out = Workbook()
    ws_out = wb_out.active
    ws_out.title = "Alignment"

    out_headers = ["img_id", id_col, ch_col, vi_col, "text_diff"]
    for col_idx, h in enumerate(out_headers, 1):
        cell = ws_out.cell(row=1, column=col_idx, value=h)
        cell.font = Font(bold=True)

    col_widths = [30, 25, 40, 50, 80]
    for i, w in enumerate(col_widths, 1):
        ws_out.column_dimensions[get_column_letter(i)].width = w

    out_row = 2
    processed = 0
    errors = 0

    for row in ws_in.iter_rows(min_row=2):
        sid_val = row[id_col_idx - 1].value
        if isinstance(sid_val, CellRichText):
            sid = "".join(
                blk.text if isinstance(blk, TextBlock) else str(blk)
                for blk in sid_val
            ).strip()
        else:
            sid = str(sid_val).strip() if sid_val is not None else ""

        if not sid or sid == "None":
            continue

        img_id = f"{sid}.jpg"
        ch_val = row[ch_col_idx - 1].value
        vi_val = row[vi_col_idx - 1].value

        if ch_val is None and vi_val is None:
            continue

        try:
            new_ch, new_vi, text_diff = process_row(ch_val, vi_val)
            processed += 1
        except Exception as e:
            print(f"[highlight_diff] Warning row {out_row} ({sid}): {e}")
            new_ch = ch_val
            new_vi = vi_val
            text_diff = []
            errors += 1

        text_diff_str = json.dumps(text_diff, ensure_ascii=False, separators=(",", ":"))

        ws_out.cell(row=out_row, column=1, value=img_id)
        ws_out.cell(row=out_row, column=2, value=sid)

        ch_out = ws_out.cell(row=out_row, column=3)
        ch_out.value = new_ch
        ch_out.alignment = Alignment(wrap_text=True)

        vi_out = ws_out.cell(row=out_row, column=4)
        vi_out.value = new_vi
        vi_out.alignment = Alignment(wrap_text=True)

        ws_out.cell(row=out_row, column=5, value=text_diff_str)

        out_row += 1

    wb_out.save(str(output_xlsx))
    print(f"[highlight_diff] Processed {processed} rows ({errors} errors)")
    print(f"[highlight_diff] Output saved to: {output_xlsx}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Highlight differences between ch_txt and vi_txt in _align_punctuation.xlsx"
    )
    parser.add_argument(
        "--config", required=True,
        help="Path to alignment config YAML"
    )
    args = parser.parse_args()

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.exists():
        print(f"Error: Config not found: {config_path}")
        return 1

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    script_dir = Path(__file__).parent
    columns_cfg = config["dataset"].get("columns", {})
    ch_col = columns_cfg.get("sinonom_column", "ch_txt")
    vi_col = columns_cfg.get("quocngu_column", "vi_txt")
    id_col = columns_cfg.get("id_column", "sentence_id")

    output_cfg = config["output"]
    out_dir_raw = output_cfg.get("directory", ".")
    out_dir = Path(out_dir_raw).expanduser()
    if not out_dir.is_absolute():
        out_dir = script_dir / out_dir

    out_filename = output_cfg.get("filename", "align.tsv")
    out_stem = Path(out_filename).stem

    punct_xlsx = out_dir / (out_stem + "_punctuation.xlsx")
    if not punct_xlsx.exists():
        print(f"Error: _align_punctuation.xlsx not found: {punct_xlsx}")
        return 1

    doc_name = out_dir.name
    output_xlsx = out_dir / f"{doc_name}.xlsx"

    process_highlight(
        input_xlsx=punct_xlsx,
        output_xlsx=output_xlsx,
        ch_col=ch_col,
        vi_col=vi_col,
        id_col=id_col,
    )

    print(f"\n[highlight_diff] Done.")
    print(f"  Input  : {punct_xlsx}")
    print(f"  Output : {output_xlsx}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
