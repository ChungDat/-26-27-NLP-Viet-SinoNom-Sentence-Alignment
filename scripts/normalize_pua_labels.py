"""Normalize PUA, invalid, and unassigned characters in PPOCRLabel ``Label.txt`` files.

Reads ``<image_path>\\t<json_list>`` lines, normalizes each item's
``"transcription"`` field using the same rules as ``highlight_diff.py``
(removing variation selectors and replacing PUA / ``U+FFFD`` / ``Co`` / ``Cn`` /
``Cs`` characters with ``U+3013`` ``〓``), and writes the result to a new file
(default: ``Label_normalized.txt``) alongside each input ``Label.txt``.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

PLACEHOLDER_CHAR = "\u3013"  # 〓
DEFAULT_OUTPUT_NAME = "Label_normalized.txt"


@dataclass
class FileStats:
    """Normalization statistics for a single Label.txt file."""

    path: Path
    output_path: Path
    lines: int = 0
    lines_changed: int = 0
    items_changed: int = 0
    chars_replaced: int = 0
    vs_removed: int = 0


def _is_variation_selector(ch: str) -> bool:
    """Return True if *ch* is a Unicode variation selector."""
    cp = ord(ch)
    return (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF)


def _is_pua_or_invalid(ch: str) -> bool:
    """Return True if *ch* is PUA, U+FFFD, or category Co/Cn/Cs."""
    cp = ord(ch)
    if cp == 0xFFFD:
        return True
    if (
        (0xE000 <= cp <= 0xF8FF)
        or (0xF0000 <= cp <= 0xFFFFD)
        or (0x100000 <= cp <= 0x10FFFD)
    ):
        return True
    return unicodedata.category(ch) in ("Co", "Cn", "Cs")


def normalize_text(text: str) -> tuple[str, int, int]:
    """Normalize *text* by stripping variation selectors and replacing PUA/invalid chars.

    Returns ``(normalized_text, chars_replaced, vs_removed)``.
    """
    out: list[str] = []
    chars_replaced = 0
    vs_removed = 0
    for ch in text:
        if _is_variation_selector(ch):
            vs_removed += 1
            continue
        if _is_pua_or_invalid(ch):
            out.append(PLACEHOLDER_CHAR)
            chars_replaced += 1
        else:
            out.append(ch)
    return "".join(out), chars_replaced, vs_removed


def normalize_label_file(
    label_path: Path,
    output_name: str = DEFAULT_OUTPUT_NAME,
    dry_run: bool = False,
) -> FileStats:
    """Normalize all transcriptions in *label_path* and write to *output_name*."""
    output_path = label_path.with_name(output_name)
    stats = FileStats(path=label_path, output_path=output_path)
    out_lines: list[str] = []

    raw_lines = label_path.read_text(encoding="utf-8").splitlines()
    for line_no, line in enumerate(raw_lines, start=1):
        if not line.strip():
            out_lines.append(line)
            continue

        stats.lines += 1
        if "\t" not in line:
            raise ValueError(f"{label_path}:{line_no}: expected tab-separated '<path>\\t<json>'")

        img_path, json_part = line.split("\t", 1)
        items = json.loads(json_part)
        if not isinstance(items, list):
            raise ValueError(f"{label_path}:{line_no}: expected JSON list")

        line_modified = False
        for item in items:
            if not isinstance(item, dict) or "transcription" not in item:
                continue
            orig = item["transcription"]
            if not isinstance(orig, str):
                continue
            norm, replaced, vs = normalize_text(orig)
            if replaced or vs:
                item["transcription"] = norm
                stats.items_changed += 1
                stats.chars_replaced += replaced
                stats.vs_removed += vs
                line_modified = True

        if line_modified:
            stats.lines_changed += 1

        out_lines.append(f"{img_path}\t{json.dumps(items, ensure_ascii=False)}")

    if not dry_run:
        content = "\n".join(out_lines) + ("\n" if raw_lines else "")
        output_path.write_text(content, encoding="utf-8")

    return stats


def collect_label_files(inputs: list[Path]) -> list[Path]:
    """Resolve CLI file/directory inputs into a deduplicated list of Label.txt paths."""
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        resolved = p.resolve()
        if resolved not in seen:
            seen.add(resolved)
            found.append(p)

    for target in inputs:
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {target}")
        if target.is_file():
            _add(target)
        elif target.is_dir():
            if target.name == "ch" and (target / "Label.txt").is_file():
                _add(target / "Label.txt")
            else:
                matches = sorted(target.glob("**/ch/Label.txt"))
                if not matches:
                    raise FileNotFoundError(f"No ch/Label.txt found under directory: {target}")
                for m in matches:
                    _add(m)
        else:
            raise ValueError(f"Unsupported path type: {target}")

    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Normalize PUA/invalid characters in ch/Label.txt files to U+3013 (〓)."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Label.txt files or directories containing ch/Label.txt.",
    )
    parser.add_argument(
        "--output-name",
        default=DEFAULT_OUTPUT_NAME,
        help=f"Output filename in each Label.txt directory (default: {DEFAULT_OUTPUT_NAME}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report statistics without writing output files.",
    )
    args = parser.parse_args(argv)

    try:
        label_files = collect_label_files(args.paths)
        all_stats = [
            normalize_label_file(p, output_name=args.output_name, dry_run=args.dry_run)
            for p in label_files
        ]
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    mode = "[DRY-RUN] " if args.dry_run else ""
    total_replaced = 0
    total_vs = 0
    for s in all_stats:
        total_replaced += s.chars_replaced
        total_vs += s.vs_removed
        print(
            f"{mode}{s.path} -> {s.output_path} | "
            f"lines: {s.lines_changed}/{s.lines}, "
            f"boxes: {s.items_changed}, "
            f"U+3013 replaced: {s.chars_replaced}, "
            f"VS removed: {s.vs_removed}"
        )

    print(
        f"{mode}Total files: {len(all_stats)}, "
        f"U+3013 replaced: {total_replaced}, "
        f"VS removed: {total_vs}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
