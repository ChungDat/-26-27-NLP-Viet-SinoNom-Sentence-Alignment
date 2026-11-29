"""Map Vietnamese (vi) and Sino-Nom (ch) page images using Label.txt metadata."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _strip_folder_prefix(image_path: str) -> str:
    """Return the image filename without its leading folder prefix (e.g. 'vi/' or 'ch/')."""
    return Path(image_path.replace("\\", "/")).name


def _load_label_entries(label_path: Path, field: str) -> dict[int | None, list[str]]:
    """Parse a Label.txt file and group image filenames by the given annotation field."""
    if not label_path.exists():
        raise FileNotFoundError(f"Label.txt not found: {label_path}")

    grouped: dict[int | None, list[str]] = {}
    for lineno, raw_line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split("\t", 1)
        if len(parts) != 2:
            raise ValueError(
                f"{label_path}:{lineno}: expected '<image_path>\\t<json>', got {line!r}"
            )

        image_path, json_str = parts
        filename = _strip_folder_prefix(image_path.strip())
        annotations: list[dict[str, Any]] = json.loads(json_str)

        field_value: int | None = None
        for ann in annotations:
            if ann.get(field) is not None:
                field_value = int(ann[field])
                break

        grouped.setdefault(field_value, []).append(filename)

    return grouped


def build_image_map(book_dir: Path) -> dict[str, list[dict[str, list[str]]]]:
    """Build the image mapping dictionary for a book directory containing vi/ and ch/."""
    vi_groups = _load_label_entries(book_dir / "vi" / "Label.txt", "align_to")
    ch_groups = _load_label_entries(
        book_dir / "ch" / "Label.txt", "document_page_number"
    )

    vi_pairs: list[dict[str, list[str]]] = []
    ch_only_pairs: list[dict[str, list[str]]] = []

    all_keys = set(vi_groups.keys()) | set(ch_groups.keys())
    for key in all_keys:
        if key is None:
            for img in sorted(vi_groups.get(None, [])):
                vi_pairs.append({"ch": [], "vi": [img]})
            for img in sorted(ch_groups.get(None, []), reverse=True):
                ch_only_pairs.append({"ch": [img], "vi": []})
            continue

        vi_imgs = sorted(vi_groups.get(key, []))
        ch_imgs = sorted(ch_groups.get(key, []), reverse=True)
        pair = {"ch": ch_imgs, "vi": vi_imgs}
        if vi_imgs:
            vi_pairs.append(pair)
        elif ch_imgs:
            ch_only_pairs.append(pair)

    # Sort all pairs that have 'vi' ascending by vi[0]
    vi_pairs.sort(key=lambda p: p["vi"][0])

    # Sort ch-only pairs descending by ch[0] (T1 Sino-Nom reading order)
    ch_only_pairs.sort(key=lambda p: p["ch"][0], reverse=True)

    # Interleave ch-only pairs into vi_pairs by ch descending order
    pairs = list(vi_pairs)
    for ch_pair in ch_only_pairs:
        ch_name = ch_pair["ch"][0]
        insert_idx = len(pairs)
        for idx, existing in enumerate(pairs):
            if existing["ch"] and existing["ch"][0] < ch_name:
                insert_idx = idx
                break
        pairs.insert(insert_idx, ch_pair)

    return {"pairs": pairs}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Map vi and ch images using vi/Label.txt (align_to) and ch/Label.txt (document_page_number)."
    )
    parser.add_argument(
        "book_dir",
        type=Path,
        help="Path to the book folder containing vi/ and ch/ subdirectories.",
    )
    args = parser.parse_args(argv)

    book_dir: Path = args.book_dir.resolve()
    if not book_dir.is_dir():
        print(f"Error: '{args.book_dir}' is not a directory.", file=sys.stderr)
        return 1

    image_map = build_image_map(book_dir)
    output_path = book_dir / f"{book_dir.name}_image_map.json"
    output_path.write_text(
        json.dumps(image_map, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved image map to: {output_path}")

    unpaired_vi = [img for p in image_map["pairs"] if not p["ch"] for img in p["vi"]]
    unpaired_ch = [img for p in image_map["pairs"] if not p["vi"] for img in p["ch"]]

    if unpaired_vi or unpaired_ch:
        print("\nImages without a pair:")
        for img in unpaired_vi:
            print(f"  [vi without ch] {img}")
        for img in unpaired_ch:
            print(f"  [ch without vi] {img}")
    else:
        print("\nAll images have a pair.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
