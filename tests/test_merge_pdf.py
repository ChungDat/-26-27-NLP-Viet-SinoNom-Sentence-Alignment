from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pymupdf
from PIL import Image

from src.merge_pdf import (
    collect_unique_images,
    discover_missing_subfolders,
    find_non_increasing_indices,
    merge_images_to_pdf,
    parse_image_index,
)


def _create_dummy_image(path: Path, size: tuple[int, int] = (100, 150)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=(200, 210, 220))
    img.save(path)


class TestMergePDF(unittest.TestCase):
    def test_parse_image_index(self) -> None:
        self.assertEqual(parse_image_index("Doc.020.jpg"), (20, 0))
        self.assertEqual(parse_image_index("Doc.020_1.jpg"), (20, 1))
        self.assertEqual(
            parse_image_index("T1_Sách Truyện Các Thánh (Tháng 1).005.jpg"), (5, 0)
        )
        self.assertEqual(parse_image_index("page_12.png"), (12, 0))
        self.assertEqual(parse_image_index("cover.jpg"), (None, 0))

    def test_collect_unique_images_dedup_priority_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc_dir = Path(tmp) / "MyDoc"
            _create_dummy_image(doc_dir / "vi" / "MyDoc.003.jpg")
            _create_dummy_image(doc_dir / "vi" / "MyDoc.001.jpg")
            _create_dummy_image(doc_dir / "ch" / "MyDoc.002.jpg")
            _create_dummy_image(doc_dir / "ch" / "MyDoc.003.jpg")
            _create_dummy_image(doc_dir / "extra" / "MyDoc.004.png")
            _create_dummy_image(doc_dir / "missing" / "MyDoc.999.jpg")
            _create_dummy_image(doc_dir / "missing" / "vi" / "MyDoc.005.jpg")
            _create_dummy_image(doc_dir / "missing" / "ch" / "MyDoc.006.jpg")
            # Non-image files should be ignored
            (doc_dir / "vi" / "Label.txt").write_text("ignored", encoding="utf-8")

            self.assertEqual(
                discover_missing_subfolders(doc_dir),
                ["missing/ch", "missing/vi"],
            )

            unique, collisions = collect_unique_images(doc_dir)
            self.assertEqual(
                [(c.filename, c.folder) for c in unique],
                [
                    ("MyDoc.001.jpg", "vi"),
                    ("MyDoc.002.jpg", "ch"),
                    ("MyDoc.003.jpg", "vi"),
                    ("MyDoc.004.png", "extra"),
                    ("MyDoc.005.jpg", "missing/vi"),
                    ("MyDoc.006.jpg", "missing/ch"),
                ],
            )
            self.assertIn("MyDoc.003.jpg", collisions)
            self.assertEqual(
                [c.folder for c in collisions["MyDoc.003.jpg"]], ["vi", "ch"]
            )

            # Override collision to pick ch instead of vi
            unique_overridden, _ = collect_unique_images(
                doc_dir,
                folders_priority=("vi", "ch", "extra"),
                folder_overrides={"MyDoc.003.jpg": "ch"},
            )
            self.assertEqual(
                dict((c.filename, c.folder) for c in unique_overridden)["MyDoc.003.jpg"],
                "ch",
            )

    def test_find_non_increasing_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc_dir = Path(tmp) / "MyDoc"
            _create_dummy_image(doc_dir / "vi" / "MyDoc.001.jpg")
            _create_dummy_image(doc_dir / "vi" / "MyDoc.002.jpg")
            _create_dummy_image(doc_dir / "vi" / "MyDoc.003.jpg")
            _create_dummy_image(doc_dir / "extra" / "cover.jpg")

            unique, _ = collect_unique_images(doc_dir)
            # First 3 are strictly increasing; 4th is unindexed
            issues = find_non_increasing_indices(unique[:3])
            self.assertEqual(issues, [])

            issues_with_cover = find_non_increasing_indices(unique)
            self.assertEqual(len(issues_with_cover), 1)
            self.assertEqual(issues_with_cover[0][0], 3)

            # Swap 003 before 002
            swapped = [unique[0], unique[2], unique[1]]
            swapped_issues = find_non_increasing_indices(swapped)
            self.assertEqual(len(swapped_issues), 1)
            self.assertEqual(swapped_issues[0][0], 2)

    def test_merge_images_to_pdf_preserves_native_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img1 = root / "Doc.001.jpg"
            img2 = root / "Doc.002.png"
            out_pdf = root / "Doc_updated.pdf"
            _create_dummy_image(img1, size=(120, 80))
            _create_dummy_image(img2, size=(200, 300))

            pdf_bytes = merge_images_to_pdf([img1, img2], output_path=out_pdf)
            self.assertTrue(out_pdf.is_file())
            self.assertGreater(len(pdf_bytes), 0)

            with pymupdf.open(out_pdf) as pdf:
                self.assertEqual(len(pdf), 2)
                self.assertAlmostEqual(
                    pdf[0].rect.width / pdf[0].rect.height, 120.0 / 80.0, places=3
                )
                self.assertAlmostEqual(
                    pdf[1].rect.width / pdf[1].rect.height, 200.0 / 300.0, places=3
                )
                img0_info = pdf.extract_image(pdf[0].get_images()[0][0])
                img1_info = pdf.extract_image(pdf[1].get_images()[0][0])
                self.assertEqual((img0_info["width"], img0_info["height"]), (120, 80))
                self.assertEqual((img1_info["width"], img1_info["height"]), (200, 300))

    def test_merge_images_to_pdf_errors(self) -> None:
        with self.assertRaises(ValueError):
            merge_images_to_pdf([])
        with self.assertRaises(FileNotFoundError):
            merge_images_to_pdf([Path("/nonexistent/image.jpg")])


if __name__ == "__main__":
    unittest.main()
