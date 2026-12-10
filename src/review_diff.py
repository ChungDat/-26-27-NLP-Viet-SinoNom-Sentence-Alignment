"""Core logic for reviewing and editing highlight_diff Excel (.xlsx) files.

Supports:
- Loading *.xlsx produced by scripts/highlight_diff.py (or *_reviewed.xlsx)
- Converting CellRichText + text_diff JSON into editable per-character color state
- Tokenizing ch_txt (Sino-Nom) and vi_txt (Quốc Ngữ) into clickable spans
- Painting tokens or text_diff items between normal (#000000), warn (#D99A00),
  and error (#D32F2F), automatically merging adjacent text_diff items of the same type
- Remapping colors and text_diff ranges when ch_txt or vi_txt is edited directly
- Computing before/after statistics and saving to *_reviewed.xlsx
"""

from __future__ import annotations

import copy
import difflib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

# ---------------------------------------------------------------------------
# Color constants (matching scripts/highlight_diff.py)
# ---------------------------------------------------------------------------

COLOR_NORMAL = "normal"
COLOR_WARN = "warn"
COLOR_ERROR = "error"

VALID_COLORS = (COLOR_NORMAL, COLOR_WARN, COLOR_ERROR)

HEX_BY_COLOR = {
    COLOR_NORMAL: "#000000",
    COLOR_WARN: "#D99A00",
    COLOR_ERROR: "#D32F2F",
}

ARGB_BY_COLOR = {
    COLOR_NORMAL: "FF000000",
    COLOR_WARN: "FFD99A00",
    COLOR_ERROR: "FFD32F2F",
}

FONT_BY_COLOR = {
    COLOR_NORMAL: InlineFont(color=ARGB_BY_COLOR[COLOR_NORMAL]),
    COLOR_WARN: InlineFont(color=ARGB_BY_COLOR[COLOR_WARN]),
    COLOR_ERROR: InlineFont(color=ARGB_BY_COLOR[COLOR_ERROR]),
}

_WARN_HEXES = {"D99A00", "FFD99A00", "FFFF00", "FFFFFF00"}
_ERROR_HEXES = {"D32F2F", "FFD32F2F", "FF0000", "FFFF0000"}

_VI_TOKEN_RE = re.compile(r"\[MASK\]|[^\s.,!?;:()\[\]\"'“”„”]+|[.,!?;:()\[\]\"'“”„”]")
_CH_TOKEN_RE = re.compile(r"\[MASK\]|\S")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class TokenSpan:
    """A clickable token span in ch_text or vi_text."""

    index: int
    start: int
    end: int
    text: str
    color: str


@dataclass
class ReviewRow:
    """In-memory representation of one row in the reviewable .xlsx file."""

    img_id: str
    sentence_id: str
    ch_text: str
    vi_text: str
    ch_colors: list[str]
    vi_colors: list[str]
    text_diff: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ReviewWorkbook:
    """Loaded workbook data plus column metadata."""

    rows: list[ReviewRow]
    id_col: str = "sentence_id"
    ch_col: str = "ch_txt"
    vi_col: str = "vi_txt"


# ---------------------------------------------------------------------------
# Color & CellRichText helpers
# ---------------------------------------------------------------------------


def normalize_rgb(color_obj: Any) -> str | None:
    """Normalize an openpyxl Color or hex string to uppercase hex without '#'."""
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


def hex_to_color_label(hex_str: str | None) -> str:
    """Map an ARGB/RGB hex string to 'normal', 'warn', or 'error'."""
    if not hex_str:
        return COLOR_NORMAL
    norm = hex_str.strip().lstrip("#").upper()
    if norm in _ERROR_HEXES:
        return COLOR_ERROR
    if norm in _WARN_HEXES:
        return COLOR_WARN
    return COLOR_NORMAL


def extract_text_and_colors(cell_value: Any) -> tuple[str, list[str]]:
    """Extract NFC plain text and per-character color labels from a cell value."""
    if cell_value is None:
        return "", []
    if isinstance(cell_value, str):
        text = unicodedata.normalize("NFC", cell_value)
        return text, [COLOR_NORMAL] * len(text)
    if not isinstance(cell_value, CellRichText):
        text = unicodedata.normalize("NFC", str(cell_value))
        return text, [COLOR_NORMAL] * len(text)

    parts: list[str] = []
    colors: list[str] = []
    for blk in cell_value:
        if isinstance(blk, TextBlock):
            if not blk.text:
                continue
            t = unicodedata.normalize("NFC", blk.text)
            c_hex = (
                normalize_rgb(blk.font.color) if blk.font and blk.font.color else None
            )
            label = hex_to_color_label(c_hex)
            parts.append(t)
            colors.extend([label] * len(t))
        elif isinstance(blk, str) and blk:
            t = unicodedata.normalize("NFC", blk)
            parts.append(t)
            colors.extend([COLOR_NORMAL] * len(t))
    return "".join(parts), colors


def build_rich_text(text: str, colors: list[str]) -> CellRichText | str:
    """Build an openpyxl CellRichText from plain text and per-character colors."""
    if not text:
        return ""
    blocks: list[TextBlock] = []
    n = len(text)
    cur_color = colors[0] if colors else COLOR_NORMAL
    start = 0
    for i in range(1, n):
        c = colors[i] if i < len(colors) else COLOR_NORMAL
        if c != cur_color:
            blocks.append(
                TextBlock(
                    FONT_BY_COLOR.get(cur_color, FONT_BY_COLOR[COLOR_NORMAL]),
                    text[start:i],
                )
            )
            cur_color = c
            start = i
    blocks.append(
        TextBlock(
            FONT_BY_COLOR.get(cur_color, FONT_BY_COLOR[COLOR_NORMAL]), text[start:n]
        )
    )
    return CellRichText(blocks)


def _cell_to_plain_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, CellRichText):
        return "".join(
            blk.text if isinstance(blk, TextBlock) else str(blk) for blk in val
        ).strip()
    return str(val).strip()


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------


def tokenize_text(text: str, colors: list[str], is_ch: bool) -> list[TokenSpan]:
    """Split ch_text or vi_text into clickable TokenSpans with [start, end) indices."""
    pattern = _CH_TOKEN_RE if is_ch else _VI_TOKEN_RE
    spans: list[TokenSpan] = []
    for idx, m in enumerate(pattern.finditer(text)):
        s, e = m.start(), m.end()
        span_colors = colors[s:e]
        color = COLOR_NORMAL
        if COLOR_ERROR in span_colors:
            color = COLOR_ERROR
        elif COLOR_WARN in span_colors:
            color = COLOR_WARN
        spans.append(TokenSpan(index=idx, start=s, end=e, text=m.group(0), color=color))
    return spans


# ---------------------------------------------------------------------------
# text_diff normalization & merging
# ---------------------------------------------------------------------------


def _merge_ranges(ranges: list[list[int]], text: str) -> list[list[int]]:
    """Sort and merge overlapping or whitespace-only-separated [start, end) ranges."""
    cleaned = sorted(
        (
            [max(0, int(s)), min(len(text), int(e))]
            for s, e in ranges
            if int(s) < int(e)
        ),
        key=lambda r: (r[0], r[1]),
    )
    if not cleaned:
        return []
    merged: list[list[int]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e or text[prev_e:s].strip() == "":
            merged[-1][1] = max(prev_e, e)
        else:
            merged.append([s, e])
    return merged


def _item_sort_key(item: dict[str, Any]) -> tuple[int, int]:
    nom = item.get("nom_pos") or []
    vi = item.get("vi_pos") or []
    nom_k = nom[0][0] if nom else 10**9
    vi_k = vi[0][0] if vi else 10**9
    return (nom_k, vi_k)


def _are_items_adjacent(
    a: dict[str, Any], b: dict[str, Any], ch_text: str, vi_text: str
) -> bool:
    """Return True if two same-type text_diff items are adjacent with no normal tokens between them."""
    if a.get("type") != b.get("type"):
        return False

    a_nom = a.get("nom_pos") or []
    b_nom = b.get("nom_pos") or []
    a_vi = a.get("vi_pos") or []
    b_vi = b.get("vi_pos") or []

    both_nom = bool(a_nom and b_nom)
    both_vi = bool(a_vi and b_vi)

    if not both_nom and not both_vi:
        return False

    if both_nom:
        gap_ch = ch_text[a_nom[-1][1] : b_nom[0][0]]
        if b_nom[0][0] < a_nom[-1][1] or gap_ch.strip() != "":
            return False

    if both_vi:
        gap_vi = vi_text[a_vi[-1][1] : b_vi[0][0]]
        if b_vi[0][0] < a_vi[-1][1] or gap_vi.strip() != "":
            return False

    return True


def normalize_text_diff(
    text_diff: list[dict[str, Any]], ch_text: str, vi_text: str
) -> list[dict[str, Any]]:
    """Normalize ranges within each item, drop empty items, and sort by position (no auto-merge)."""
    normalized: list[dict[str, Any]] = []
    for item in text_diff:
        dtype = item.get("type")
        if dtype not in (COLOR_WARN, COLOR_ERROR):
            continue
        nom_pos = _merge_ranges(item.get("nom_pos") or [], ch_text)
        vi_pos = _merge_ranges(item.get("vi_pos") or [], vi_text)
        if not nom_pos and not vi_pos:
            continue
        normalized.append(
            {
                "nom_pos": nom_pos,
                "nom_sub_text": "".join(ch_text[s:e] for s, e in nom_pos),
                "vi_pos": vi_pos,
                "vi_sub_text": "".join(vi_text[s:e] for s, e in vi_pos),
                "type": dtype,
            }
        )

    normalized.sort(key=_item_sort_key)
    return normalized


def normalize_and_merge_text_diff(
    text_diff: list[dict[str, Any]], ch_text: str, vi_text: str
) -> list[dict[str, Any]]:
    """Normalize ranges, drop empty items, sort, and merge adjacent same-type items."""
    normalized = normalize_text_diff(text_diff, ch_text, vi_text)

    merged: list[dict[str, Any]] = []
    for item in normalized:
        if merged and _are_items_adjacent(merged[-1], item, ch_text, vi_text):
            prev = merged[-1]
            prev["nom_pos"] = _merge_ranges(prev["nom_pos"] + item["nom_pos"], ch_text)
            prev["vi_pos"] = _merge_ranges(prev["vi_pos"] + item["vi_pos"], vi_text)
            prev["nom_sub_text"] = "".join(ch_text[s:e] for s, e in prev["nom_pos"])
            prev["vi_sub_text"] = "".join(vi_text[s:e] for s, e in prev["vi_pos"])
        else:
            merged.append(item)
    return merged


def sync_colors_from_text_diff(row: ReviewRow) -> None:
    """Ensure ch_colors and vi_colors reflect all ranges in row.text_diff."""
    for item in row.text_diff:
        dtype = item.get("type")
        if dtype not in (COLOR_WARN, COLOR_ERROR):
            continue
        for s, e in item.get("nom_pos") or []:
            for i in range(max(0, s), min(len(row.ch_colors), e)):
                row.ch_colors[i] = dtype
        for s, e in item.get("vi_pos") or []:
            for i in range(max(0, s), min(len(row.vi_colors), e)):
                row.vi_colors[i] = dtype


# ---------------------------------------------------------------------------
# Color editing operations
# ---------------------------------------------------------------------------


def _subtract_span(
    ranges: list[list[int]], rem_s: int, rem_e: int, text: str = ""
) -> list[list[int]]:
    """Remove [rem_s, rem_e) from a list of [s, e) ranges and trim edge whitespace."""
    out: list[list[int]] = []
    for s, e in ranges:
        parts: list[tuple[int, int]] = []
        if e <= rem_s or s >= rem_e:
            parts.append((s, e))
        else:
            if s < rem_s:
                parts.append((s, rem_s))
            if e > rem_e:
                parts.append((rem_e, e))
        for ps, pe in parts:
            if text:
                while ps < pe and text[ps].isspace():
                    ps += 1
                while pe > ps and text[pe - 1].isspace():
                    pe -= 1
            if ps < pe:
                out.append([ps, pe])
    return out


def set_diff_item_color(row: ReviewRow, item_index: int, new_color: str) -> ReviewRow:
    """Change the color/type of a text_diff item (normal removes it), then merge adjacent."""
    if new_color not in VALID_COLORS:
        raise ValueError(f"Invalid color: {new_color}")
    if not (0 <= item_index < len(row.text_diff)):
        return row

    new_row = copy.deepcopy(row)
    item = new_row.text_diff[item_index]

    for s, e in item.get("nom_pos") or []:
        for i in range(max(0, s), min(len(new_row.ch_colors), e)):
            new_row.ch_colors[i] = new_color
    for s, e in item.get("vi_pos") or []:
        for i in range(max(0, s), min(len(new_row.vi_colors), e)):
            new_row.vi_colors[i] = new_color

    if new_color == COLOR_NORMAL:
        new_row.text_diff.pop(item_index)
    else:
        item["type"] = new_color

    new_row.text_diff = normalize_text_diff(
        new_row.text_diff, new_row.ch_text, new_row.vi_text
    )
    return new_row


def merge_diff_items(row: ReviewRow, indices: list[int]) -> ReviewRow:
    """Explicitly merge multiple text_diff items into one.

    If merged items have mixed types (warn + error), the merged item becomes 'error'.
    Colors on ch_text and vi_text are updated to match the merged type, and
    adjacent/whitespace-separated ranges within the merged item are combined.
    """
    valid_indices = sorted({i for i in indices if 0 <= i < len(row.text_diff)})
    if len(valid_indices) < 2:
        return row

    new_row = copy.deepcopy(row)
    selected = [new_row.text_diff[i] for i in valid_indices]

    merged_type = (
        COLOR_ERROR
        if any(item.get("type") == COLOR_ERROR for item in selected)
        else COLOR_WARN
    )
    nom_pos = _merge_ranges(
        [r for item in selected for r in (item.get("nom_pos") or [])],
        new_row.ch_text,
    )
    vi_pos = _merge_ranges(
        [r for item in selected for r in (item.get("vi_pos") or [])],
        new_row.vi_text,
    )

    merged_item = {
        "nom_pos": nom_pos,
        "nom_sub_text": "".join(new_row.ch_text[s:e] for s, e in nom_pos),
        "vi_pos": vi_pos,
        "vi_sub_text": "".join(new_row.vi_text[s:e] for s, e in vi_pos),
        "type": merged_type,
    }

    idx_set = set(valid_indices)
    first_idx = valid_indices[0]
    new_diff: list[dict[str, Any]] = []
    for i, item in enumerate(new_row.text_diff):
        if i == first_idx:
            new_diff.append(merged_item)
        elif i not in idx_set:
            new_diff.append(item)

    new_row.text_diff = normalize_text_diff(new_diff, new_row.ch_text, new_row.vi_text)
    sync_colors_from_text_diff(new_row)
    return new_row


def _extract_item_token_spans(
    ranges: list[list[int]], text: str, colors: list[str], is_ch: bool
) -> list[list[int]]:
    """Extract individual token [start, end) spans within a list of [s, e) ranges."""
    spans: list[list[int]] = []
    for s, e in ranges:
        sub_text = text[s:e]
        sub_colors = colors[s:e]
        for tok in tokenize_text(sub_text, sub_colors, is_ch=is_ch):
            spans.append([s + tok.start, s + tok.end])
    return spans


def split_diff_item(row: ReviewRow, item_index: int) -> ReviewRow:
    """Split a multi-token text_diff item into 1-1 token-paired items."""
    if not (0 <= item_index < len(row.text_diff)):
        return row

    item = row.text_diff[item_index]
    nom_spans = _extract_item_token_spans(
        item.get("nom_pos") or [], row.ch_text, row.ch_colors, is_ch=True
    )
    vi_spans = _extract_item_token_spans(
        item.get("vi_pos") or [], row.vi_text, row.vi_colors, is_ch=False
    )

    if len(nom_spans) <= 1 and len(vi_spans) <= 1:
        return row

    new_row = copy.deepcopy(row)
    dtype = item.get("type", COLOR_WARN)
    count = max(len(nom_spans), len(vi_spans))
    split_items: list[dict[str, Any]] = []
    for i in range(count):
        np = [nom_spans[i]] if i < len(nom_spans) else []
        vp = [vi_spans[i]] if i < len(vi_spans) else []
        split_items.append(
            {
                "nom_pos": np,
                "nom_sub_text": "".join(new_row.ch_text[s:e] for s, e in np),
                "vi_pos": vp,
                "vi_sub_text": "".join(new_row.vi_text[s:e] for s, e in vp),
                "type": dtype,
            }
        )

    new_row.text_diff = (
        new_row.text_diff[:item_index]
        + split_items
        + new_row.text_diff[item_index + 1 :]
    )
    new_row.text_diff = normalize_text_diff(
        new_row.text_diff, new_row.ch_text, new_row.vi_text
    )
    sync_colors_from_text_diff(new_row)
    return new_row


def set_token_color(
    row: ReviewRow, side: str, start: int, end: int, new_color: str
) -> ReviewRow:
    """Paint only [start, end) on 'ch' or 'vi' side and update text_diff.

    Detaches [start, end) from any existing text_diff item on that side (leaving
    the remaining tokens and the opposite side untouched), and if new_color is
    warn/error, pairs 1-1 with an unpaired same-color item or creates a new item.
    """
    if side not in ("ch", "vi"):
        raise ValueError(f"Invalid side: {side}")
    if new_color not in VALID_COLORS:
        raise ValueError(f"Invalid color: {new_color}")

    new_row = copy.deepcopy(row)
    pos_key = "nom_pos" if side == "ch" else "vi_pos"
    other_pos_key = "vi_pos" if side == "ch" else "nom_pos"
    this_text = new_row.ch_text if side == "ch" else new_row.vi_text
    other_text = new_row.vi_text if side == "ch" else new_row.ch_text
    colors = new_row.ch_colors if side == "ch" else new_row.vi_colors

    for i in range(max(0, start), min(len(colors), end)):
        colors[i] = new_color

    # Detach [start, end) from any existing item on this side
    updated_diff: list[dict[str, Any]] = []
    for item in new_row.text_diff:
        item[pos_key] = _subtract_span(item.get(pos_key) or [], start, end, this_text)
        if (item.get("nom_pos") or []) or (item.get("vi_pos") or []):
            updated_diff.append(item)

    if new_color in (COLOR_WARN, COLOR_ERROR):
        # 1-1 pairing: look for an unpaired item of the same color (empty on this side, non-empty on other side)
        unpaired_indices = [
            idx
            for idx, item in enumerate(updated_diff)
            if item.get("type") == new_color
            and not (item.get(pos_key) or [])
            and (item.get(other_pos_key) or [])
        ]
        if unpaired_indices:
            this_ratio = ((start + end) / 2.0) / max(1, len(this_text))
            best_idx = min(
                unpaired_indices,
                key=lambda idx: abs(
                    (
                        (
                            updated_diff[idx][other_pos_key][0][0]
                            + updated_diff[idx][other_pos_key][-1][1]
                        )
                        / 2.0
                    )
                    / max(1, len(other_text))
                    - this_ratio
                ),
            )
            updated_diff[best_idx][pos_key].append([start, end])
        else:
            updated_diff.append(
                {
                    "nom_pos": [[start, end]] if side == "ch" else [],
                    "nom_sub_text": "",
                    "vi_pos": [[start, end]] if side == "vi" else [],
                    "vi_sub_text": "",
                    "type": new_color,
                }
            )

    new_row.text_diff = normalize_text_diff(
        updated_diff, new_row.ch_text, new_row.vi_text
    )
    return new_row


# ---------------------------------------------------------------------------
# Direct text editing with SequenceMatcher remapping
# ---------------------------------------------------------------------------


def _remap_single_side(
    old_text: str,
    new_text: str,
    old_colors: list[str],
    old_ranges_per_item: list[list[list[int]]],
) -> tuple[list[str], list[list[list[int]]]]:
    """Remap per-char colors and text_diff [s, e) ranges from old_text to new_text."""
    new_text_nfc = unicodedata.normalize("NFC", new_text)
    sm = difflib.SequenceMatcher(None, old_text, new_text_nfc, autojunk=False)
    opcodes = sm.get_opcodes()

    new_colors: list[str] = [COLOR_NORMAL] * len(new_text_nfc)
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for k in range(i2 - i1):
                new_colors[j1 + k] = (
                    old_colors[i1 + k] if i1 + k < len(old_colors) else COLOR_NORMAL
                )
        elif tag == "replace":
            replaced_slice = old_colors[i1:i2]
            fill = COLOR_NORMAL
            for c in replaced_slice:
                if c != COLOR_NORMAL:
                    fill = c
                    break
            for j in range(j1, j2):
                new_colors[j] = fill
        elif tag == "insert":
            left_c = (
                old_colors[i1 - 1] if 0 <= i1 - 1 < len(old_colors) else COLOR_NORMAL
            )
            right_c = old_colors[i1] if 0 <= i1 < len(old_colors) else COLOR_NORMAL
            fill = (
                left_c
                if (left_c != COLOR_NORMAL and left_c == right_c)
                else COLOR_NORMAL
            )
            for j in range(j1, j2):
                new_colors[j] = fill

    # Remap each item's ranges
    remapped_items: list[list[list[int]]] = []
    for item_ranges in old_ranges_per_item:
        new_ranges: list[list[int]] = []
        for rs, re_ in item_ranges:
            for tag, i1, i2, j1, j2 in opcodes:
                if tag == "delete":
                    continue
                if tag == "insert":
                    # If insertion is strictly inside [rs, re_), include it
                    if rs < i1 < re_:
                        new_ranges.append([j1, j2])
                    continue
                ov_s = max(rs, i1)
                ov_e = min(re_, i2)
                if ov_s < ov_e:
                    if tag == "equal":
                        new_ranges.append([j1 + (ov_s - i1), j1 + (ov_e - i1)])
                    elif tag == "replace":
                        new_ranges.append([j1, j2])
        remapped_items.append(new_ranges)

    return new_colors, remapped_items


def update_row_text(
    row: ReviewRow, new_ch_text: str | None = None, new_vi_text: str | None = None
) -> ReviewRow:
    """Update ch_text and/or vi_text, remapping colors and text_diff positions."""
    new_row = copy.deepcopy(row)

    if new_ch_text is not None:
        ch_nfc = unicodedata.normalize("NFC", new_ch_text)
        if ch_nfc != new_row.ch_text:
            old_nom_lists = [item.get("nom_pos") or [] for item in new_row.text_diff]
            new_ch_colors, remapped_nom = _remap_single_side(
                new_row.ch_text, ch_nfc, new_row.ch_colors, old_nom_lists
            )
            new_row.ch_text = ch_nfc
            new_row.ch_colors = new_ch_colors
            for item, nr in zip(new_row.text_diff, remapped_nom):
                item["nom_pos"] = nr

    if new_vi_text is not None:
        vi_nfc = unicodedata.normalize("NFC", new_vi_text)
        if vi_nfc != new_row.vi_text:
            old_vi_lists = [item.get("vi_pos") or [] for item in new_row.text_diff]
            new_vi_colors, remapped_vi = _remap_single_side(
                new_row.vi_text, vi_nfc, new_row.vi_colors, old_vi_lists
            )
            new_row.vi_text = vi_nfc
            new_row.vi_colors = new_vi_colors
            for item, vr in zip(new_row.text_diff, remapped_vi):
                item["vi_pos"] = vr

    new_row.text_diff = normalize_text_diff(
        new_row.text_diff, new_row.ch_text, new_row.vi_text
    )
    return new_row


def _replace_span_and_shift(
    text: str,
    colors: list[str],
    text_diff: list[dict[str, Any]],
    item_index: int,
    pos_key: str,
    new_sub: str,
) -> tuple[str, list[str]]:
    """Replace the span of text_diff[item_index][pos_key] with new_sub and shift subsequent items."""
    item = text_diff[item_index]
    ranges = item.get(pos_key) or []
    if not ranges:
        return text, colors

    first_s = ranges[0][0]
    last_e = ranges[-1][1]
    new_sub_nfc = unicodedata.normalize("NFC", new_sub)
    delta = len(new_sub_nfc) - (last_e - first_s)
    item_type = item.get("type", COLOR_WARN)

    updated_text = text[:first_s] + new_sub_nfc + text[last_e:]
    updated_colors = colors[:first_s] + [item_type] * len(new_sub_nfc) + colors[last_e:]

    item[pos_key] = [[first_s, first_s + len(new_sub_nfc)]] if new_sub_nfc else []

    for other_idx, other_item in enumerate(text_diff):
        if other_idx == item_index:
            continue
        shifted: list[list[int]] = []
        for s, e in other_item.get(pos_key) or []:
            if e <= first_s:
                shifted.append([s, e])
            elif s >= last_e:
                shifted.append([s + delta, e + delta])
            else:
                ns = s if s < first_s else first_s + len(new_sub_nfc)
                ne = e + delta if e > last_e else first_s
                if ns < ne:
                    shifted.append([ns, ne])
        other_item[pos_key] = shifted

    return updated_text, updated_colors


def update_diff_item_text(
    row: ReviewRow,
    item_index: int,
    new_nom_sub: str | None = None,
    new_vi_sub: str | None = None,
) -> ReviewRow:
    """Edit nom_sub_text and/or vi_sub_text on a specific text_diff item and shift subsequent pos."""
    if not (0 <= item_index < len(row.text_diff)):
        return row

    new_row = copy.deepcopy(row)
    item = new_row.text_diff[item_index]

    if new_nom_sub is not None and (item.get("nom_pos") or []):
        old_nom = item.get("nom_sub_text", "")
        nom_nfc = unicodedata.normalize("NFC", new_nom_sub)
        if nom_nfc != old_nom:
            new_row.ch_text, new_row.ch_colors = _replace_span_and_shift(
                new_row.ch_text,
                new_row.ch_colors,
                new_row.text_diff,
                item_index,
                "nom_pos",
                nom_nfc,
            )

    if new_vi_sub is not None and (item.get("vi_pos") or []):
        old_vi = item.get("vi_sub_text", "")
        vi_nfc = unicodedata.normalize("NFC", new_vi_sub)
        if vi_nfc != old_vi:
            new_row.vi_text, new_row.vi_colors = _replace_span_and_shift(
                new_row.vi_text,
                new_row.vi_colors,
                new_row.text_diff,
                item_index,
                "vi_pos",
                vi_nfc,
            )

    new_row.text_diff = normalize_text_diff(
        new_row.text_diff, new_row.ch_text, new_row.vi_text
    )
    sync_colors_from_text_diff(new_row)
    return new_row


# ---------------------------------------------------------------------------
# Statistics & I/O
# ---------------------------------------------------------------------------


def compute_stats(rows: list[ReviewRow]) -> dict[str, int]:
    """Compute counts of warn/error items and sentences containing them."""
    warn_items = 0
    error_items = 0
    warn_rows = 0
    error_rows = 0
    diff_rows = 0

    for row in rows:
        has_w = False
        has_e = False
        for item in row.text_diff:
            t = item.get("type")
            if t == COLOR_WARN:
                warn_items += 1
                has_w = True
            elif t == COLOR_ERROR:
                error_items += 1
                has_e = True
        if has_w:
            warn_rows += 1
        if has_e:
            error_rows += 1
        if has_w or has_e:
            diff_rows += 1

    return {
        "total_rows": len(rows),
        "diff_rows": diff_rows,
        "warn_items": warn_items,
        "error_items": error_items,
        "warn_rows": warn_rows,
        "error_rows": error_rows,
    }


def get_reviewed_path(input_xlsx: Path) -> Path:
    """Return the *_reviewed.xlsx path corresponding to input_xlsx."""
    stem = input_xlsx.stem
    if stem.endswith("_reviewed"):
        return input_xlsx
    return input_xlsx.with_name(f"{stem}_reviewed.xlsx")


def get_original_path(xlsx_path: Path) -> Path:
    """Return the original *.xlsx path if xlsx_path is *_reviewed.xlsx."""
    stem = xlsx_path.stem
    if stem.endswith("_reviewed"):
        return xlsx_path.with_name(f"{stem[: -len('_reviewed')]}.xlsx")
    return xlsx_path


def load_review_workbook(xlsx_path: Path) -> ReviewWorkbook:
    """Load an .xlsx file produced by highlight_diff.py (or *_reviewed.xlsx)."""
    wb = load_workbook(str(xlsx_path), rich_text=True)
    ws = wb.active

    header_row = list(ws.iter_rows(min_row=1, max_row=1))[0]
    header: dict[str, int] = {}
    for cell in header_row:
        name = _cell_to_plain_str(cell.value)
        if name:
            header[name] = cell.column

    # Support standard 5-column layout from highlight_diff.py
    col_names = list(header.keys())
    img_col = "img_id" if "img_id" in header else col_names[0]
    id_col = (
        "sentence_id"
        if "sentence_id" in header
        else (col_names[1] if len(col_names) > 1 else "sentence_id")
    )
    ch_col = (
        "ch_txt"
        if "ch_txt" in header
        else (col_names[2] if len(col_names) > 2 else "ch_txt")
    )
    vi_col = (
        "vi_txt"
        if "vi_txt" in header
        else (col_names[3] if len(col_names) > 3 else "vi_txt")
    )
    diff_col = (
        "text_diff"
        if "text_diff" in header
        else (col_names[4] if len(col_names) > 4 else "text_diff")
    )

    rows: list[ReviewRow] = []
    for xl_row in ws.iter_rows(min_row=2):
        img_id = (
            _cell_to_plain_str(xl_row[header[img_col] - 1].value)
            if img_col in header
            else ""
        )
        sid = (
            _cell_to_plain_str(xl_row[header[id_col] - 1].value)
            if id_col in header
            else ""
        )
        if not sid and not img_id:
            continue

        ch_val = xl_row[header[ch_col] - 1].value if ch_col in header else ""
        vi_val = xl_row[header[vi_col] - 1].value if vi_col in header else ""
        diff_raw = (
            _cell_to_plain_str(xl_row[header[diff_col] - 1].value)
            if diff_col in header
            else "[]"
        )

        ch_text, ch_colors = extract_text_and_colors(ch_val)
        vi_text, vi_colors = extract_text_and_colors(vi_val)

        try:
            text_diff = json.loads(diff_raw) if diff_raw else []
            if not isinstance(text_diff, list):
                text_diff = []
        except json.JSONDecodeError:
            text_diff = []

        row = ReviewRow(
            img_id=img_id,
            sentence_id=sid,
            ch_text=ch_text,
            vi_text=vi_text,
            ch_colors=ch_colors,
            vi_colors=vi_colors,
            text_diff=normalize_text_diff(text_diff, ch_text, vi_text),
        )
        sync_colors_from_text_diff(row)
        rows.append(row)

    return ReviewWorkbook(rows=rows, id_col=id_col, ch_col=ch_col, vi_col=vi_col)


def save_review_workbook(book: ReviewWorkbook, output_xlsx: Path) -> None:
    """Save ReviewWorkbook to output_xlsx preserving highlight_diff.py format."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Alignment"

    headers = ["img_id", book.id_col, book.ch_col, book.vi_col, "text_diff"]
    for col_idx, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col_idx, value=h)
        cell.font = Font(bold=True)

    for i, w in enumerate([30, 25, 40, 50, 80], 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    for out_row, row in enumerate(book.rows, start=2):
        ws.cell(row=out_row, column=1, value=row.img_id)
        ws.cell(row=out_row, column=2, value=row.sentence_id)

        ch_cell = ws.cell(row=out_row, column=3)
        ch_cell.value = build_rich_text(row.ch_text, row.ch_colors)
        ch_cell.alignment = Alignment(wrap_text=True)

        vi_cell = ws.cell(row=out_row, column=4)
        vi_cell.value = build_rich_text(row.vi_text, row.vi_colors)
        vi_cell.alignment = Alignment(wrap_text=True)

        normalized_diff = normalize_text_diff(row.text_diff, row.ch_text, row.vi_text)
        diff_str = json.dumps(normalized_diff, ensure_ascii=False, separators=(",", ":"))
        ws.cell(row=out_row, column=5, value=diff_str)

    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(output_xlsx))
