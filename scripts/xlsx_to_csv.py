"""Export an .xlsx workbook sheet to a .csv file with the same base name."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import openpyxl


def _resolve_sheet(wb: openpyxl.Workbook, sheet: str | None):
    """Return the target worksheet by name, 0-based index, or active default."""
    if sheet is None:
        ws = wb.active or wb.worksheets[0]
        return ws

    if sheet in wb.sheetnames:
        return wb[sheet]

    try:
        index = int(sheet)
    except ValueError:
        available = ", ".join(wb.sheetnames)
        raise ValueError(
            f"Sheet {sheet!r} not found. Available sheets: {available}"
        ) from None

    if index < 0 or index >= len(wb.worksheets):
        raise ValueError(
            f"Sheet index {index} out of range (0..{len(wb.worksheets) - 1})."
        )
    return wb.worksheets[index]


def export_xlsx_to_csv(
    xlsx_path: Path,
    *,
    sheet: str | None = None,
    encoding: str = "utf-8-sig",
    force: bool = False,
) -> Path:
    """Export a single .xlsx file's sheet to a .csv file with the same stem."""
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Input file not found: {xlsx_path}")
    if not xlsx_path.is_file():
        raise ValueError(f"Input path is not a file: {xlsx_path}")
    if xlsx_path.suffix.lower() != ".xlsx":
        raise ValueError(f"Expected an .xlsx file, got: {xlsx_path.name}")

    csv_path = xlsx_path.with_suffix(".csv")
    if csv_path.exists() and not force:
        raise FileExistsError(
            f"Output file already exists: {csv_path} (use --force to overwrite)"
        )

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        ws = _resolve_sheet(wb, sheet)
        with csv_path.open("w", encoding=encoding, newline="") as f:
            writer = csv.writer(f)
            for row in ws.iter_rows(values_only=True):
                writer.writerow(["" if cell is None else cell for cell in row])
    finally:
        wb.close()

    return csv_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export an .xlsx file to a .csv file with the same name."
    )
    parser.add_argument("input_file", type=Path, help="Path to the .xlsx file.")
    parser.add_argument(
        "--sheet",
        default=None,
        help="Sheet name or 0-based index to export (defaults to the active sheet).",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8-sig",
        help="Output CSV encoding (default: utf-8-sig).",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite the output .csv file if it already exists.",
    )
    args = parser.parse_args(argv)

    try:
        csv_path = export_xlsx_to_csv(
            args.input_file,
            sheet=args.sheet,
            encoding=args.encoding,
            force=args.force,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Exported: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
