"""Tests for Sino-Nom OCR staging persistence and reload restoration."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import streamlit as st

from src.ppocr import (
    PPOCRLabelAnnotation,
    PPOCRLabelPage,
    parse_label_txt,
    write_label_txt,
)


def _load_sino_module():
    module_path = Path(__file__).parent.parent / "src" / "pages" / "3_ocr_sino_nom.py"
    spec = importlib.util.spec_from_file_location(
        "src.pages.3_ocr_sino_nom", module_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["src.pages.3_ocr_sino_nom"] = mod
    spec.loader.exec_module(mod)
    return mod


SINO_MOD = _load_sino_module()


def _sample_page(image_name: str, doc_page: int | None = 5) -> PPOCRLabelPage:
    return PPOCRLabelPage(
        image_path=f"ch/{image_name}",
        annotations=[
            PPOCRLabelAnnotation(
                transcription="天主",
                points=[[10, 20], [50, 20], [50, 60], [10, 60]],
                document_page_number=doc_page,
                align_to=None,
            )
        ],
    )


class TestSinoNomStaging(unittest.TestCase):
    def test_sync_and_load_sino_staging_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc_dir = Path(tmp) / "DocA"
            p0 = _sample_page("DocA.001.jpg", doc_page=1)
            p2 = _sample_page("DocA.003.jpg", doc_page=3)

            SINO_MOD._sync_sino_staging_file(
                {2: p2.model_dump(), 0: p0.model_dump()},
                str(doc_dir),
            )

            staging_file = doc_dir / "ch" / "ocr_result_staging.jsonl"
            self.assertTrue(staging_file.exists())

            loaded = SINO_MOD._load_sino_staging(str(doc_dir))
            self.assertEqual(
                [p.image_path for p in loaded],
                ["ch/DocA.001.jpg", "ch/DocA.003.jpg"],
            )
            self.assertEqual(loaded[0].annotations[0].document_page_number, 1)
            self.assertEqual(loaded[1].annotations[0].transcription, "天主")

    def test_load_sino_staging_falls_back_to_label_txt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc_dir = Path(tmp) / "DocB"
            ch_dir = doc_dir / "ch"
            ch_dir.mkdir(parents=True)
            p0 = _sample_page("DocB.001.jpg", doc_page=7)
            write_label_txt([p0], ch_dir / "Label.txt")

            loaded = SINO_MOD._load_sino_staging(str(doc_dir))
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].image_path, "ch/DocB.001.jpg")
            self.assertEqual(loaded[0].annotations[0].document_page_number, 7)

    def test_reconstruct_bbox_state_marks_missing_api_boxes_removed(self) -> None:
        raw_api = [
            {"transcription": "天主", "points": [[10, 20], [50, 20], [50, 60], [10, 60]]},
            {
                "transcription": "噪聲",
                "points": [[100, 100], [120, 100], [120, 120], [100, 120]],
            },
        ]
        staged = _sample_page("DocC.001.jpg", doc_page=2)

        state = SINO_MOD._reconstruct_bbox_state_from_staged(raw_api, staged)
        self.assertEqual(len(state), 2)
        self.assertEqual(state[0]["transcription"], "天主")
        self.assertFalse(state[0]["removed"])
        self.assertEqual(state[1]["transcription"], "噪聲")
        self.assertTrue(state[1]["removed"])

    def test_perform_export_uses_staged_pages_without_visiting_each_page(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc_dir = Path(tmp) / "DocD"
            ch_dir = doc_dir / "ch"
            ch_dir.mkdir(parents=True)
            img0 = ch_dir / "DocD.001.jpg"
            img1 = ch_dir / "DocD.002.jpg"
            img0.write_bytes(b"")
            img1.write_bytes(b"")

            staged_p0 = _sample_page("DocD.001.jpg", doc_page=10)
            staged_p1 = _sample_page("DocD.002.jpg", doc_page=11)

            fake_state = {
                "sino_confirmed_pages": {
                    0: staged_p0.model_dump(),
                    1: staged_p1.model_dump(),
                }
            }
            with patch.object(st, "session_state", fake_state):
                n_pages, label_path, state_path = SINO_MOD._perform_export(
                    [img0, img1],
                    str(doc_dir),
                    {0: True, 1: True},
                    overwrite=True,
                )

            self.assertEqual(n_pages, 2)
            self.assertTrue(label_path.exists())
            self.assertTrue(state_path.exists())
            parsed = parse_label_txt(label_path)
            self.assertEqual(
                [p.image_path for p in parsed],
                ["ch/DocD.001.jpg", "ch/DocD.002.jpg"],
            )
            self.assertEqual(parsed[0].annotations[0].document_page_number, 10)
            self.assertEqual(parsed[1].annotations[0].document_page_number, 11)

    def test_perform_export_preserves_page_number_when_widget_key_gc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc_dir = Path(tmp) / "DocE"
            ch_dir = doc_dir / "ch"
            ch_dir.mkdir(parents=True)
            img0 = ch_dir / "DocE.001.jpg"
            img1 = ch_dir / "DocE.002.jpg"
            img0.write_bytes(b"")
            img1.write_bytes(b"")

            staged_p0 = _sample_page("DocE.001.jpg", doc_page=241)
            staged_p1 = _sample_page("DocE.002.jpg", doc_page=242)
            bbox_entry = {
                "original_index": 1,
                "transcription": "天主",
                "points": [[10, 20], [50, 20], [50, 60], [10, 60]],
                "removed": False,
            }

            # Simulate visiting both pages (so sino_bbox_state_* exists) and navigating
            # away from page 1 (so widget key sino_page_num_1 was deleted by Streamlit).
            fake_state = {
                "sino_bbox_state_0": [bbox_entry],
                "sino_bbox_state_1": [bbox_entry],
                "sino_page_num_0": "241",
                "sino_page_numbers": {0: "241", 1: "242"},
                "sino_confirmed_pages": {
                    0: staged_p0.model_dump(),
                    1: staged_p1.model_dump(),
                },
            }
            with patch.object(st, "session_state", fake_state):
                n_pages, label_path, _ = SINO_MOD._perform_export(
                    [img0, img1],
                    str(doc_dir),
                    {0: True, 1: True},
                    overwrite=True,
                )

            self.assertEqual(n_pages, 2)
            parsed = parse_label_txt(label_path)
            self.assertEqual(parsed[0].annotations[0].document_page_number, 241)
            self.assertEqual(parsed[1].annotations[0].document_page_number, 242)

    def test_apply_ocr_result_tess_fallback_and_reextract_on_confirmed(self) -> None:
        fake_state: dict = {
            "sino_page_numbers": {},
            "sino_force_ocr_populate": 0,
        }
        with patch.object(st, "session_state", fake_state):
            # Confirmed page with empty page number + VLM empty -> falls back to tess
            SINO_MOD._apply_ocr_result_to_page_num(
                0,
                {"vlm": "", "tess": "241"},
                confirmed=True,
            )
            self.assertEqual(fake_state["sino_page_numbers"][0], "241")
            self.assertEqual(fake_state["sino_page_num_0"], "241")
            self.assertNotIn("sino_force_ocr_populate", fake_state)


if __name__ == "__main__":
    unittest.main()
