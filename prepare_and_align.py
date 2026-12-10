#!/usr/bin/env python3
"""
prepare_and_align.py

Pipeline:
  1. Strip punctuation from vi_txt column of <tài-liệu>_sentences.csv
     and save punctuation positions to a JSON map.
  2. Run align_texts.py with the given YAML config (pointing to the
     de-punctuated CSV) to produce <tài-liệu>_align.tsv and _align.xlsx.
  3. Reload _align.xlsx and restore punctuation back into vi_txt,
     writing <tài-liệu>_align_punctuation.xlsx.

Usage:
    # Dùng venv của project (khuyến nghị)
    .venv/bin/python3 prepare_and_align.py --config configs/alignment_configs/<tên>.yaml

    # Ví dụ:
    .venv/bin/python3 prepare_and_align.py --config "configs/alignment_configs/T1_Sách Truyện Các Thánh (Tháng 1).yaml"
    .venv/bin/python3 prepare_and_align.py --config "configs/alignment_configs/T1_Sách Truyện Các Thánh (Tháng 3).yaml"

Output (cùng thư mục với _sentences.csv):
    <tài-liệu>_align.tsv          — kết quả align (không có dấu câu)
    <tài-liệu>_align.xlsx         — kết quả align (không có dấu câu)
    <tài-liệu>_align_color.xlsx   — kết quả align có màu
    <tài-liệu>_align_punctuation.xlsx — kết quả align ĐÃ khôi phục dấu câu
    <tài-liệu>_sentences_punct_map.json — bản đồ vị trí dấu câu (debug)

The YAML config is used as-is; this script temporarily replaces the
input CSV with a punctuation-free copy, then restores the original.
"""

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Punctuation pattern
# Keep Vietnamese diacritics; strip Latin / general punctuation.
# Order matters: "..." must be matched before "."
# ---------------------------------------------------------------------------
PUNCT_RE = re.compile(
    r"\.\.\."  # ellipsis (three dots)
    r'|[.,;:!?()\[\]"\'\u201c\u201d\u2018\u2019\u2014\u2013\u2012\u2015\u2010-]'  # common punctuation
)


# ---------------------------------------------------------------------------
# Step 1 – strip punctuation & build position map
# ---------------------------------------------------------------------------


def _attach_punct_to_token(token: str):
    """
    Split a token such as 'biên.' into ('biên', ['.']) where the list
    contains all punctuation characters/sequences attached to the token.
    Leading punctuation (prefix) is returned separately.
    Returns (prefix_puncts, clean_token, suffix_puncts).
    """
    # Find leading punctuation
    prefix_puncts = []
    pos = 0
    while pos < len(token):
        m = PUNCT_RE.match(token, pos)
        if m:
            prefix_puncts.append(m.group())
            pos = m.end()
        else:
            break

    # Find trailing punctuation (scan from end)
    suffix_puncts = []
    end = len(token)
    while end > pos:
        # Try to match any punct ending at `end`
        found = None
        for length in [3, 2, 1]:
            if end - length >= pos:
                sub = token[end - length : end]
                if PUNCT_RE.fullmatch(sub):
                    found = sub
                    end -= length
                    break
        if found:
            suffix_puncts.insert(0, found)
        else:
            break

    clean = token[pos:end]
    return prefix_puncts, clean, suffix_puncts


def strip_punctuation(text: str):
    """
    Remove punctuation from a space-separated Vietnamese text string.

    Returns:
        clean_text (str): text with punctuation removed from each token.
        punct_map  (list): list of dicts describing each punctuation piece:
            {
                "token_idx": int,   # index in the CLEAN token list
                "punct":     str,   # the punctuation character(s)
                "position":  str,   # "prefix" | "suffix"
                "order":     int,   # order among multiple puncts on same side
            }
    """
    tokens = text.split()
    clean_tokens = []
    punct_map = []

    for tok in tokens:
        prefix_puncts, clean, suffix_puncts = _attach_punct_to_token(tok)
        tok_idx = len(clean_tokens)

        for order, p in enumerate(prefix_puncts):
            punct_map.append(
                {
                    "token_idx": tok_idx,
                    "punct": p,
                    "position": "prefix",
                    "order": order,
                }
            )

        if clean:  # skip entirely-punctuation tokens
            clean_tokens.append(clean)

        # suffix puncts belong to the last added clean token
        actual_idx = len(clean_tokens) - 1 if clean_tokens else 0
        for order, p in enumerate(suffix_puncts):
            punct_map.append(
                {
                    "token_idx": actual_idx,
                    "punct": p,
                    "position": "suffix",
                    "order": order,
                }
            )

    return " ".join(clean_tokens), punct_map


def build_nopunct_csv(
    original_csv: Path, nopunct_csv: Path, vi_col: str, encoding: str
):
    """
    Read original CSV, strip punctuation from vi_col, write cleaned CSV,
    and return a dict mapping sentence_id → punct_map.
    """
    global_map = {}

    with (
        open(original_csv, encoding=encoding, newline="") as fin,
        open(nopunct_csv, "w", encoding=encoding, newline="") as fout,
    ):
        reader = csv.DictReader(fin)
        fieldnames = reader.fieldnames
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            sid = row.get("sentence_id", "")
            original_vi = row[vi_col]
            clean_vi, punct_map = strip_punctuation(original_vi)
            row[vi_col] = clean_vi
            writer.writerow(row)
            if punct_map:
                global_map[sid] = punct_map

    return global_map


# ---------------------------------------------------------------------------
# Step 2 – run align_texts.py
# ---------------------------------------------------------------------------


def run_alignment(config_path: Path):
    """Call align_texts.py as a subprocess."""
    align_script = Path(__file__).parent / "align_texts.py"
    if not align_script.exists():
        raise FileNotFoundError(f"align_texts.py not found at {align_script}")

    cmd = [sys.executable, str(align_script), str(config_path)]
    print(f"\n[prepare_and_align] Running: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"align_texts.py exited with code {result.returncode}")


# ---------------------------------------------------------------------------
# Step 3 – restore punctuation into _align_color.xlsx → _align_punctuation.xlsx
# ---------------------------------------------------------------------------


def _build_punct_index(punct_map: list):
    """Return (prefixes, suffixes) dicts: real_token_idx → list[str]."""
    from collections import defaultdict

    prefixes: dict = defaultdict(list)
    suffixes: dict = defaultdict(list)
    for entry in sorted(
        punct_map, key=lambda e: (e["token_idx"], e["position"], e["order"])
    ):
        if entry["position"] == "prefix":
            prefixes[entry["token_idx"]].append(entry["punct"])
        else:
            suffixes[entry["token_idx"]].append(entry["punct"])
    return prefixes, suffixes


def _restore_row_vi(aligned_vi: str, punct_map: list) -> str:
    """
    Given the aligned vi_txt (space-separated tokens, may contain '_'),
    restore punctuation according to punct_map.

    Strategy:
      - Walk through aligned tokens; maintain a counter of *real* (non-'_')
        tokens seen so far → that counter is the effective token_idx.
      - For each punct_map entry keyed by token_idx, attach it as
        prefix/suffix to the matching real token.
    """
    if not punct_map:
        return aligned_vi

    tokens = aligned_vi.split()

    # Build mapping: real_token_idx → (prefix_puncts, suffix_puncts)
    from collections import defaultdict

    prefixes = defaultdict(list)  # real_idx → [punct, ...]
    suffixes = defaultdict(list)  # real_idx → [punct, ...]

    for entry in sorted(
        punct_map, key=lambda e: (e["token_idx"], e["position"], e["order"])
    ):
        idx = entry["token_idx"]
        p = entry["punct"]
        if entry["position"] == "prefix":
            prefixes[idx].append(p)
        else:
            suffixes[idx].append(p)

    # Reconstruct
    result_tokens = []
    real_idx = 0
    for tok in tokens:
        if tok == "_":
            result_tokens.append(tok)
            continue
        pre = "".join(prefixes.get(real_idx, []))
        suf = "".join(suffixes.get(real_idx, []))
        result_tokens.append(pre + tok + suf)
        real_idx += 1

    return " ".join(result_tokens)


def _restore_rich_text(cell_value, punct_map: list):
    """
    Insert punctuation into a CellRichText (from _align_color.xlsx) or
    plain string, preserving per-token font colors.

    Each TextBlock in CellRichText corresponds to exactly one aligned token.
    Tokens whose stripped text is '_' are skipped when counting clean indices.

    Punctuation is added as a *separate* TextBlock with black (#000000) font
    so it is visually distinct from the alignment-colored tokens.
      - prefix punct  → new black TextBlock BEFORE the token's TextBlock
      - suffix punct  → new black TextBlock AFTER  the token's TextBlock
    The trailing space (added by align_texts.py) is kept on the token block,
    NOT on the punctuation block, so word spacing is preserved.
    """
    from openpyxl.cell.rich_text import CellRichText, TextBlock
    from openpyxl.cell.text import InlineFont

    if not punct_map:
        return cell_value

    # Plain string fallback (single-token cells written without rich text)
    if isinstance(cell_value, str):
        return _restore_row_vi(cell_value, punct_map)

    if not isinstance(cell_value, CellRichText):
        return cell_value

    BLACK_FONT = InlineFont(color="FF000000")

    prefixes, suffixes = _build_punct_index(punct_map)

    result_blocks = []
    real_idx = 0

    for blk in cell_value:
        if not isinstance(blk, TextBlock):
            result_blocks.append(blk)
            continue

        raw = blk.text  # e.g. "biên" or "biên " or "_ "
        inner = raw.strip()  # token without surrounding space
        trailing = raw[len(raw.rstrip()) :]  # "" or " "

        if inner == "_":
            result_blocks.append(blk)
            continue

        pre_str = "".join(prefixes.get(real_idx, []))
        suf_str = "".join(suffixes.get(real_idx, []))

        # 1) prefix punctuation block (black, no extra space)
        if pre_str:
            result_blocks.append(TextBlock(BLACK_FONT, pre_str))

        # 2) original token block — strip trailing space; we'll re-attach it
        #    after the suffix punctuation so the space comes at the very end
        token_block = TextBlock(blk.font, inner) if (pre_str or suf_str) else blk
        result_blocks.append(token_block)

        # 3) suffix punctuation block (black)
        if suf_str:
            result_blocks.append(TextBlock(BLACK_FONT, suf_str))

        # 4) restore trailing space on a neutral block so spacing is correct
        if trailing and (pre_str or suf_str):
            result_blocks.append(TextBlock(BLACK_FONT, trailing))

        real_idx += 1

    return CellRichText(result_blocks)


def restore_punctuation_xlsx(
    align_color_xlsx: Path,  # source: _align_color.xlsx (has rich-text colors)
    output_xlsx: Path,
    punct_global_map: dict,
    vi_col: str,
    id_col: str,
):
    """
    Load _align_color.xlsx with rich_text=True, restore punctuation into
    vi_col while preserving per-token font colors, write _align_punctuation.xlsx.
    """
    from openpyxl import load_workbook as _load

    wb = _load(str(align_color_xlsx), rich_text=True)
    ws = wb.active

    # Build header map; cell.value may be CellRichText for bold headers
    header = {str(cell.value): cell.column for cell in ws[1]}
    if vi_col not in header:
        raise KeyError(
            f"Column '{vi_col}' not found in {align_color_xlsx}. "
            f"Available: {list(header.keys())}"
        )

    vi_col_idx = header[vi_col]
    id_col_idx = header.get(id_col)

    for row in ws.iter_rows(min_row=2):
        sid = None
        if id_col_idx:
            sid_cell = row[id_col_idx - 1]
            sid = str(sid_cell.value) if sid_cell.value is not None else None

        punct_map = punct_global_map.get(sid, []) if sid else []
        if not punct_map:
            continue

        vi_cell = row[vi_col_idx - 1]
        if vi_cell.value is None:
            continue

        vi_cell.value = _restore_rich_text(vi_cell.value, punct_map)

    wb.save(str(output_xlsx))
    print(f"[prepare_and_align] Punctuation-restored Excel saved to: {output_xlsx}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Strip punctuation → align → restore punctuation pipeline"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to alignment config YAML (e.g. configs/alignment_configs/T1_...yaml)",
    )
    args = parser.parse_args()

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        return 1

    # Load config
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Resolve paths from config
    # align_texts.py resolves input relative to its own parent's parent
    align_script_dir = Path(__file__).parent  # …/Project/src  or …/Project
    base_dir = align_script_dir.parent  # one level up

    # Try both: script lives at Project/ or Project/src/
    input_rel = config["dataset"]["input_file"]  # e.g. "Project/T1_.../file.csv"
    input_csv = (base_dir / input_rel).resolve()
    if not input_csv.exists():
        # Maybe align_texts.py is at the same level as the data
        input_csv = (align_script_dir / input_rel).resolve()
    if not input_csv.exists():
        # Last resort: try relative to cwd
        input_csv = Path(input_rel).resolve()
    if not input_csv.exists():
        print(f"Error: Input CSV not found: {input_rel}")
        return 1

    columns_config = config["dataset"].get("columns", {})
    vi_col = columns_config.get("quocngu_column", "vi_txt")
    id_col = columns_config.get("id_column", "sentence_id")
    encoding = columns_config.get("encoding", "utf-8-sig")

    # Determine output xlsx path from config (mirrors align_texts.py logic)
    output_cfg = config["output"]
    out_dir_raw = output_cfg.get("directory", str(input_csv.parent))
    out_dir = Path(out_dir_raw).expanduser()
    if not out_dir.is_absolute():
        out_dir = align_script_dir / out_dir

    out_filename = output_cfg.get("filename", input_csv.stem + "_align.tsv")
    out_stem = Path(out_filename).stem  # e.g. "T1_..._align"
    align_xlsx = out_dir / (out_stem + ".xlsx")
    align_color_xlsx = out_dir / (out_stem + "_color.xlsx")
    punct_xlsx = out_dir / (out_stem + "_punctuation.xlsx")

    # ------------------------------------------------------------------
    # Step 1 – strip punctuation
    # ------------------------------------------------------------------
    nopunct_csv = input_csv.with_name(input_csv.stem + "_nopunct.csv")
    print(f"[prepare_and_align] Stripping punctuation from: {input_csv}")
    punct_global_map = build_nopunct_csv(input_csv, nopunct_csv, vi_col, encoding)
    print(f"[prepare_and_align] Rows with punctuation: {len(punct_global_map)}")
    print(f"[prepare_and_align] No-punct CSV written to: {nopunct_csv}")

    # Temporarily swap the input file so align_texts.py reads the clean CSV
    backup_csv = input_csv.with_name(input_csv.stem + "_original_backup.csv")
    shutil.copy2(input_csv, backup_csv)
    shutil.copy2(nopunct_csv, input_csv)
    print(f"[prepare_and_align] Original CSV backed up to: {backup_csv}")

    # Save punct map alongside the CSV for reference / debugging
    punct_map_path = input_csv.with_name(
        input_csv.stem.replace("_nopunct", "") + "_punct_map.json"
    )
    punct_map_path.write_text(
        json.dumps(punct_global_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[prepare_and_align] Punctuation map saved to: {punct_map_path}")

    # ------------------------------------------------------------------
    # Step 2 – run alignment
    # ------------------------------------------------------------------
    try:
        run_alignment(config_path)
    finally:
        # Always restore original CSV, even if alignment fails
        shutil.copy2(backup_csv, input_csv)
        backup_csv.unlink(missing_ok=True)
        nopunct_csv.unlink(missing_ok=True)
        print(f"[prepare_and_align] Original CSV restored.")

    # ------------------------------------------------------------------
    # Step 3 – restore punctuation
    # ------------------------------------------------------------------
    if not align_color_xlsx.exists():
        print(
            f"Error: Expected colorized alignment output not found: {align_color_xlsx}"
        )
        return 1

    print(
        f"[prepare_and_align] Restoring punctuation (with colors) from: {align_color_xlsx}"
    )
    restore_punctuation_xlsx(
        align_color_xlsx, punct_xlsx, punct_global_map, vi_col, id_col
    )

    print("\n[prepare_and_align] Done.")
    print(f"  Aligned (no punct)   : {align_xlsx}")
    print(f"  Aligned (color)      : {align_color_xlsx}")
    print(f"  Aligned (with punct) : {punct_xlsx}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
