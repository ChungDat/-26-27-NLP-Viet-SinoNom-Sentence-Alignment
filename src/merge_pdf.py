from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)
DEFAULT_SUBFOLDERS: tuple[str, ...] = ("vi", "ch", "extra")
MISSING_DIR_NAME: str = "missing"

_TRAILING_DOT_INDEX_RE = re.compile(r"\.(\d+)(?:_(\d+))?$")
_FALLBACK_INDEX_RE = re.compile(r"(\d+)(?:_(\d+))?(?!.*\d)")


@dataclass(frozen=True)
class ImageCandidate:
    """Represents a single image file discovered inside a document subfolder."""

    filename: str
    folder: str
    path: Path
    page_index: int | None
    sub_index: int = 0

    @property
    def index_tuple(self) -> tuple[int, int] | None:
        if self.page_index is None:
            return None
        return (self.page_index, self.sub_index)

    @property
    def sort_key(self) -> tuple[int, int, int, str]:
        if self.page_index is None:
            return (1, 0, 0, self.filename.lower())
        return (0, self.page_index, self.sub_index, self.filename.lower())

    @property
    def index_label(self) -> str:
        if self.page_index is None:
            return "unindexed"
        if self.sub_index:
            return f"{self.page_index}.{self.sub_index}"
        return str(self.page_index)


def parse_image_index(filename: str) -> tuple[int | None, int]:
    """Parse ``(page_index, sub_index)`` from an image filename.

    Supports PPOCRLabel naming such as ``<stem>.020.jpg`` -> ``(20, 0)`` and
    ``<stem>.020_1.jpg`` -> ``(20, 1)``, with a fallback to the last numeric
    token in the stem. Returns ``(None, 0)`` if no digits are found.
    """
    stem = Path(filename).stem
    match = _TRAILING_DOT_INDEX_RE.search(stem)
    if not match:
        match = _FALLBACK_INDEX_RE.search(stem)
    if not match:
        return None, 0
    page_num = int(match.group(1))
    sub_num = int(match.group(2)) if match.group(2) is not None else 0
    return page_num, sub_num


def discover_missing_subfolders(
    document_dir: str | Path,
    missing_dir: str = MISSING_DIR_NAME,
) -> list[str]:
    """Return sorted relative paths (e.g. ``missing/vi``) for subfolders inside ``missing/``."""
    missing_root = Path(document_dir) / missing_dir
    if not missing_root.is_dir():
        return []
    return [
        f"{missing_dir}/{entry.name}"
        for entry in sorted(missing_root.iterdir(), key=lambda p: p.name.lower())
        if entry.is_dir() and not entry.name.startswith(".")
    ]


def collect_unique_images(
    document_dir: str | Path,
    folders_priority: list[str] | tuple[str, ...] | None = None,
    folder_overrides: dict[str, str] | None = None,
) -> tuple[list[ImageCandidate], dict[str, list[ImageCandidate]]]:
    """Collect images from selected subfolders, deduplicating by filename.

    Args:
        document_dir: Root directory of the document (``<document_name>``).
        folders_priority: Subfolder names in priority order (first wins on
            filename collisions unless overridden). When ``None``, defaults to
            :data:`DEFAULT_SUBFOLDERS` followed by any subfolders inside ``missing/``.
        folder_overrides: Optional mapping of ``filename -> folder`` to choose
            a specific folder's copy when a filename exists in multiple folders.

    Returns:
        A tuple ``(unique_sorted_images, collisions)`` where
        ``unique_sorted_images`` contains at most one :class:`ImageCandidate`
        per filename sorted by ascending parsed index, and ``collisions`` maps
        each colliding filename to all its :class:`ImageCandidate` occurrences
        in priority order.
    """
    doc_path = Path(document_dir)
    effective_folders: list[str] | tuple[str, ...] = (
        list(DEFAULT_SUBFOLDERS) + discover_missing_subfolders(doc_path)
        if folders_priority is None
        else folders_priority
    )
    overrides = folder_overrides or {}
    grouped: dict[str, list[ImageCandidate]] = {}

    for folder in effective_folders:
        subdir = doc_path / folder
        if not subdir.is_dir():
            continue
        for entry in sorted(subdir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file():
                continue
            if entry.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            page_idx, sub_idx = parse_image_index(entry.name)
            candidate = ImageCandidate(
                filename=entry.name,
                folder=folder,
                path=entry,
                page_index=page_idx,
                sub_index=sub_idx,
            )
            grouped.setdefault(entry.name, []).append(candidate)

    unique: list[ImageCandidate] = []
    collisions: dict[str, list[ImageCandidate]] = {}

    for filename, candidates in grouped.items():
        if len(candidates) > 1:
            collisions[filename] = candidates
        chosen_folder = overrides.get(filename)
        chosen = next(
            (c for c in candidates if c.folder == chosen_folder),
            candidates[0],
        )
        unique.append(chosen)

    unique.sort(key=lambda c: c.sort_key)
    return unique, collisions


def find_non_increasing_indices(
    ordered_images: list[ImageCandidate],
) -> list[tuple[int, str]]:
    """Return ``(position, reason)`` for any item violating strictly increasing indices."""
    issues: list[tuple[int, str]] = []
    prev_tuple: tuple[int, int] | None = None
    prev_name: str | None = None

    for idx, item in enumerate(ordered_images):
        curr_tuple = item.index_tuple
        if curr_tuple is None:
            issues.append((idx, f"`{item.filename}` has no numeric index."))
            continue
        if prev_tuple is not None and curr_tuple <= prev_tuple:
            issues.append(
                (
                    idx,
                    f"`{item.filename}` (index {item.index_label}) is not strictly "
                    f"greater than previous `{prev_name}` ({prev_tuple[0]}"
                    + (f".{prev_tuple[1]}" if prev_tuple[1] else "")
                    + ").",
                )
            )
        prev_tuple = curr_tuple
        prev_name = item.filename

    return issues


def merge_images_to_pdf(
    image_paths: list[str | Path],
    output_path: str | Path | None = None,
) -> bytes:
    """Merge ordered images into a single PDF matching each image's native dimensions.

    Args:
        image_paths: Ordered list of image file paths to embed, one per page.
        output_path: Optional path to write the resulting PDF file.

    Returns:
        The generated PDF document as bytes.

    Raises:
        ValueError: If ``image_paths`` is empty.
        FileNotFoundError: If any image path does not exist.
    """
    if not image_paths:
        raise ValueError("Cannot merge an empty list of images.")

    resolved_paths = [Path(p) for p in image_paths]
    for p in resolved_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Image file not found: {p}")

    out_doc = pymupdf.open()
    try:
        for img_path in resolved_paths:
            with pymupdf.open(img_path) as img_doc:
                pdf_bytes = img_doc.convert_to_pdf()
            with pymupdf.open("pdf", pdf_bytes) as img_pdf:
                out_doc.insert_pdf(img_pdf)

        result_bytes = out_doc.tobytes(deflate=True)
    finally:
        out_doc.close()

    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(result_bytes)

    return result_bytes
