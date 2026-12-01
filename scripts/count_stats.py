"""Count U+3013 (〓) characters and yellow-highlighted (warn) words in the 3 CSV files."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

PLACEHOLDER_CHAR = "\u3013"  # 〓

DEFAULT_CSV_FILES = [
    Path("T1_Sách Truyện Các Thánh (Tháng 1)/T1_Sách Truyện Các Thánh (Tháng 1).csv"),
    Path("T1_Sách Truyện Các Thánh (Tháng 2)/T1_Sách Truyện Các Thánh (Tháng 2).csv"),
    Path("T1_Sách Truyện Các Thánh (Tháng 3)/T1_Sách Truyện Các Thánh (Tháng 3).csv"),
]


@dataclass
class CsvStats:
    """Aggregated counts for a single CSV file."""

    name: str
    rows: int = 0
    ch_chars: int = 0
    u3013_ch: int = 0
    u3013_vi: int = 0
    warn_spans: int = 0
    warn_nom_chars: int = 0
    err_nom_chars: int = 0
    warn_vi_words: int = 0

    def add(self, other: CsvStats) -> None:
        self.rows += other.rows
        self.ch_chars += other.ch_chars
        self.u3013_ch += other.u3013_ch
        self.u3013_vi += other.u3013_vi
        self.warn_spans += other.warn_spans
        self.warn_nom_chars += other.warn_nom_chars
        self.err_nom_chars += other.err_nom_chars
        self.warn_vi_words += other.warn_vi_words


def count_csv_stats(csv_path: Path) -> CsvStats:
    """Count U+3013 occurrences and yellow-highlighted (warn) entries in a CSV file."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    stats = CsvStats(name=csv_path.name)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            stats.rows += 1
            ch_txt = row.get("ch_txt") or ""
            vi_txt = row.get("vi_txt") or ""
            stats.ch_chars += sum(1 for ch in ch_txt if not ch.isspace())
            stats.u3013_ch += ch_txt.count(PLACEHOLDER_CHAR)
            stats.u3013_vi += vi_txt.count(PLACEHOLDER_CHAR)

            raw_diff = row.get("text_diff") or "[]"
            for item in json.loads(raw_diff):
                item_type = item.get("type")
                nom_sub = item.get("nom_sub_text") or ""
                nom_len = sum(1 for ch in nom_sub if not ch.isspace())
                if item_type == "error":
                    stats.err_nom_chars += nom_len
                elif item_type == "warn":
                    stats.warn_spans += 1
                    stats.warn_nom_chars += nom_len
                    vi_sub = (item.get("vi_sub_text") or "").strip()
                    if vi_sub:
                        stats.warn_vi_words += len(vi_sub.split())

    return stats


def _pct(part: int, whole: int) -> str:
    return f"{(part / whole * 100) if whole else 0.0:.2f}%"


def _print_report(results: list[CsvStats], total: CsvStats) -> None:
    header = (
        f"{'File':<40} | {'Số câu':>6} | {'Tổng Nôm':>9} | {'U+3013':>7} | "
        f"{'Cụm vàng':>8} | {'Nôm vàng':>15} | {'Nôm đỏ':>13} | {'Tổng tô màu':>16} | {'Từ Việt vàng':>12}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for s in results:
        u3013_total = s.u3013_ch + s.u3013_vi
        colored = s.warn_nom_chars + s.err_nom_chars
        print(
            f"{s.name:<40} | {s.rows:>6,} | {s.ch_chars:>9,} | {u3013_total:>7,} | "
            f"{s.warn_spans:>8,} | {s.warn_nom_chars:>6,} ({_pct(s.warn_nom_chars, s.ch_chars):>6}) | "
            f"{s.err_nom_chars:>5,} ({_pct(s.err_nom_chars, s.ch_chars):>5}) | "
            f"{colored:>6,} ({_pct(colored, s.ch_chars):>6}) | {s.warn_vi_words:>12,}"
        )
    print(sep)
    total_u3013 = total.u3013_ch + total.u3013_vi
    total_colored = total.warn_nom_chars + total.err_nom_chars
    print(
        f"{total.name:<40} | {total.rows:>6,} | {total.ch_chars:>9,} | {total_u3013:>7,} | "
        f"{total.warn_spans:>8,} | {total.warn_nom_chars:>6,} ({_pct(total.warn_nom_chars, total.ch_chars):>6}) | "
        f"{total.err_nom_chars:>5,} ({_pct(total.err_nom_chars, total.ch_chars):>5}) | "
        f"{total_colored:>6,} ({_pct(total_colored, total.ch_chars):>6}) | {total.warn_vi_words:>12,}"
    )
    print(sep)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Count U+3013 (〓) characters and yellow-highlighted (warn) words in CSV files."
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        default=DEFAULT_CSV_FILES,
        help="CSV files to inspect (defaults to the 3 main T1 CSV files).",
    )
    args = parser.parse_args(argv)

    results: list[CsvStats] = []
    total = CsvStats(name="TỔNG")

    try:
        for csv_path in args.files:
            s = count_csv_stats(csv_path)
            results.append(s)
            total.add(s)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _print_report(results, total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
