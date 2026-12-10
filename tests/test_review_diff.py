"""Unit tests for src/review_diff.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.review_diff import (
    ARGB_BY_COLOR,
    COLOR_ERROR,
    COLOR_NORMAL,
    COLOR_WARN,
    ReviewRow,
    ReviewWorkbook,
    compute_stats,
    extract_text_and_colors,
    get_original_path,
    get_reviewed_path,
    load_review_workbook,
    merge_diff_items,
    save_review_workbook,
    set_diff_item_color,
    set_token_color,
    split_diff_item,
    tokenize_text,
    update_diff_item_text,
    update_row_text,
)


class TestReviewDiff(unittest.TestCase):
    def _make_sample_row(self) -> ReviewRow:
        # ch: "AB C" (no spaces: "ABC")
        # vi: "mot hai ba"
        # item 0: A <-> mot (warn)
        # item 1: B <-> hai (error)
        ch_text = "ABC"
        vi_text = "mot hai ba"
        ch_colors = [COLOR_WARN, COLOR_ERROR, COLOR_NORMAL]
        vi_colors = [
            COLOR_WARN,
            COLOR_WARN,
            COLOR_WARN,
            COLOR_NORMAL,
            COLOR_ERROR,
            COLOR_ERROR,
            COLOR_ERROR,
            COLOR_NORMAL,
            COLOR_NORMAL,
            COLOR_NORMAL,
        ]
        text_diff = [
            {
                "nom_pos": [[0, 1]],
                "nom_sub_text": "A",
                "vi_pos": [[0, 3]],
                "vi_sub_text": "mot",
                "type": COLOR_WARN,
            },
            {
                "nom_pos": [[1, 2]],
                "nom_sub_text": "B",
                "vi_pos": [[4, 7]],
                "vi_sub_text": "hai",
                "type": COLOR_ERROR,
            },
        ]
        return ReviewRow(
            img_id="doc.001.jpg",
            sentence_id="doc.001.1",
            ch_text=ch_text,
            vi_text=vi_text,
            ch_colors=ch_colors,
            vi_colors=vi_colors,
            text_diff=text_diff,
        )

    def test_split_diff_item_into_1_to_1(self) -> None:
        row = ReviewRow(
            img_id="doc.001.jpg",
            sentence_id="doc.001.1",
            ch_text="樞極瑪",
            vi_text="Giuse Maria",
            ch_colors=[COLOR_WARN] * 3,
            vi_colors=[COLOR_WARN] * 11,
            text_diff=[
                {
                    "nom_pos": [[0, 3]],
                    "nom_sub_text": "樞極瑪",
                    "vi_pos": [[0, 11]],
                    "vi_sub_text": "Giuse Maria",
                    "type": COLOR_WARN,
                }
            ],
        )
        split_row = split_diff_item(row, 0)
        self.assertEqual(len(split_row.text_diff), 3)
        self.assertEqual(split_row.text_diff[0]["nom_sub_text"], "樞")
        self.assertEqual(split_row.text_diff[0]["vi_sub_text"], "Giuse")
        self.assertEqual(split_row.text_diff[1]["nom_sub_text"], "極")
        self.assertEqual(split_row.text_diff[1]["vi_sub_text"], "Maria")
        self.assertEqual(split_row.text_diff[2]["nom_sub_text"], "瑪")
        self.assertEqual(split_row.text_diff[2]["vi_pos"], [])

    def test_explicit_merge_diff_items(self) -> None:
        row = self._make_sample_row()
        # Merging item 0 (warn) and item 1 (error) -> 1 error item
        merged_row = merge_diff_items(row, [0, 1])
        self.assertEqual(len(merged_row.text_diff), 1)
        merged = merged_row.text_diff[0]
        self.assertEqual(merged["type"], COLOR_ERROR)
        self.assertEqual(merged["nom_pos"], [[0, 2]])
        self.assertEqual(merged["nom_sub_text"], "AB")
        self.assertEqual(merged["vi_pos"], [[0, 7]])
        self.assertEqual(merged["vi_sub_text"], "mot hai")
        self.assertEqual(merged_row.ch_colors[:2], [COLOR_ERROR, COLOR_ERROR])
        self.assertEqual(merged_row.vi_colors[:3], [COLOR_ERROR] * 3)
        self.assertEqual(merged_row.vi_colors[4:7], [COLOR_ERROR] * 3)

    def test_click_single_token_only_recolors_that_token_and_keeps_sorted_disjoint_pos(
        self,
    ) -> None:
        row = ReviewRow(
            img_id="doc.001.jpg",
            sentence_id="doc.001.1",
            ch_text="樞極",
            vi_text="Giuse Maria",
            ch_colors=[COLOR_WARN, COLOR_WARN],
            vi_colors=[COLOR_WARN] * 11,
            text_diff=[
                {
                    "nom_pos": [[0, 2]],
                    "nom_sub_text": "樞極",
                    "vi_pos": [[0, 11]],
                    "vi_sub_text": "Giuse Maria",
                    "type": COLOR_WARN,
                }
            ],
        )
        # Click only '樞' ([0, 1)) to ERROR -> '極' and 'Giuse Maria' stay WARN, '樞' becomes new ERROR item
        r1 = set_token_color(row, "ch", 0, 1, COLOR_ERROR)
        self.assertEqual(r1.ch_colors, [COLOR_ERROR, COLOR_WARN])
        self.assertEqual(r1.vi_colors, [COLOR_WARN] * 11)
        self.assertEqual(len(r1.text_diff), 2)
        self.assertEqual(r1.text_diff[0]["nom_pos"], [[0, 1]])
        self.assertEqual(r1.text_diff[0]["type"], COLOR_ERROR)
        self.assertEqual(r1.text_diff[1]["nom_pos"], [[1, 2]])
        self.assertEqual(r1.text_diff[1]["vi_pos"], [[0, 11]])
        self.assertEqual(r1.text_diff[1]["type"], COLOR_WARN)

        # Click only 'Giuse' ([0, 5)) to ERROR -> pairs 1-1 with '樞', 'Maria' ([6, 11)) stays WARN
        r2 = set_token_color(r1, "vi", 0, 5, COLOR_ERROR)
        self.assertEqual(len(r2.text_diff), 2)
        self.assertEqual(r2.text_diff[0]["nom_pos"], [[0, 1]])
        self.assertEqual(r2.text_diff[0]["vi_pos"], [[0, 5]])
        self.assertEqual(r2.text_diff[0]["vi_sub_text"], "Giuse")
        self.assertEqual(r2.text_diff[0]["type"], COLOR_ERROR)
        self.assertEqual(r2.text_diff[1]["nom_pos"], [[1, 2]])
        self.assertEqual(r2.text_diff[1]["vi_pos"], [[6, 11]])
        self.assertEqual(r2.text_diff[1]["vi_sub_text"], "Maria")
        self.assertEqual(r2.text_diff[1]["type"], COLOR_WARN)

    def test_set_diff_item_to_normal_removes_it(self) -> None:
        row = self._make_sample_row()
        updated = set_diff_item_color(row, 0, COLOR_NORMAL)
        self.assertEqual(len(updated.text_diff), 1)
        self.assertEqual(updated.text_diff[0]["type"], COLOR_ERROR)
        self.assertEqual(updated.ch_colors[0], COLOR_NORMAL)
        self.assertEqual(
            updated.vi_colors[:3], [COLOR_NORMAL, COLOR_NORMAL, COLOR_NORMAL]
        )

    def test_paint_normal_tokens_stay_1_to_1_and_pair(self) -> None:
        row = self._make_sample_row()
        # Paint 'C' ([2, 3)) on ch side to ERROR -> creates new 3rd item (does NOT auto-merge with B)
        r1 = set_token_color(row, "ch", 2, 3, COLOR_ERROR)
        self.assertEqual(len(r1.text_diff), 3)
        self.assertEqual(r1.text_diff[2]["nom_pos"], [[2, 3]])
        self.assertEqual(r1.text_diff[2]["vi_pos"], [])
        # Paint 'ba' ([8, 10)) on vi side to ERROR -> pairs 1-1 with 'C'
        r2 = set_token_color(r1, "vi", 8, 10, COLOR_ERROR)
        self.assertEqual(len(r2.text_diff), 3)
        self.assertEqual(r2.text_diff[2]["nom_sub_text"], "C")
        self.assertEqual(r2.text_diff[2]["vi_sub_text"], "ba")

    def test_update_diff_item_text_shifts_subsequent_pos(self) -> None:
        row = self._make_sample_row()
        # Change item 0: "A" -> "A1", "mot" -> "mot12" -> item 1 shifts by +1 on ch and +2 on vi
        updated = update_diff_item_text(row, 0, new_nom_sub="A1", new_vi_sub="mot12")
        self.assertEqual(updated.ch_text, "A1BC")
        self.assertEqual(updated.vi_text, "mot12 hai ba")
        self.assertEqual(updated.text_diff[0]["nom_pos"], [[0, 2]])
        self.assertEqual(updated.text_diff[0]["vi_pos"], [[0, 5]])
        self.assertEqual(updated.text_diff[1]["nom_pos"], [[2, 3]])
        self.assertEqual(updated.text_diff[1]["nom_sub_text"], "B")
        self.assertEqual(updated.text_diff[1]["vi_pos"], [[6, 9]])
        self.assertEqual(updated.text_diff[1]["vi_sub_text"], "hai")

    def test_click_independent_ch_and_vi_tokens_pairs_into_one_item(self) -> None:
        row = ReviewRow(
            img_id="doc.001.jpg",
            sentence_id="doc.001.1",
            ch_text="傳各聖",
            vi_text="Truyền các thánh",
            ch_colors=[COLOR_NORMAL] * 3,
            vi_colors=[COLOR_NORMAL] * 16,
            text_diff=[],
        )
        # Click '傳' ([0, 1)) as error, then 'Truyền' ([0, 6)) as error
        r1 = set_token_color(row, "ch", 0, 1, COLOR_ERROR)
        self.assertEqual(len(r1.text_diff), 1)
        r2 = set_token_color(r1, "vi", 0, 6, COLOR_ERROR)
        self.assertEqual(len(r2.text_diff), 1)
        self.assertEqual(r2.text_diff[0]["nom_pos"], [[0, 1]])
        self.assertEqual(r2.text_diff[0]["nom_sub_text"], "傳")
        self.assertEqual(r2.text_diff[0]["vi_pos"], [[0, 6]])
        self.assertEqual(r2.text_diff[0]["vi_sub_text"], "Truyền")
        self.assertEqual(r2.text_diff[0]["type"], COLOR_ERROR)

    def test_paint_normal_vi_token_alone_creates_new_diff_item(self) -> None:
        row = self._make_sample_row()
        # Paint 'ba' ([8, 10)) on vi side to WARN
        updated = set_token_color(row, "vi", 8, 10, COLOR_WARN)
        self.assertEqual(len(updated.text_diff), 3)
        last = updated.text_diff[-1]
        self.assertEqual(last["type"], COLOR_WARN)
        self.assertEqual(last["nom_pos"], [])
        self.assertEqual(last["vi_pos"], [[8, 10]])
        self.assertEqual(last["vi_sub_text"], "ba")

    def test_direct_text_edit_remaps_positions_and_colors(self) -> None:
        row = self._make_sample_row()
        # Insert "X " at beginning of vi_text and replace "B" with "Z" in ch_text
        updated = update_row_text(row, new_ch_text="AZC", new_vi_text="X mot hai ba")
        self.assertEqual(updated.ch_text, "AZC")
        self.assertEqual(updated.vi_text, "X mot hai ba")
        self.assertEqual(updated.text_diff[0]["nom_pos"], [[0, 1]])
        self.assertEqual(updated.text_diff[0]["vi_pos"], [[2, 5]])
        self.assertEqual(updated.text_diff[0]["vi_sub_text"], "mot")
        self.assertEqual(updated.text_diff[1]["nom_pos"], [[1, 2]])
        self.assertEqual(updated.text_diff[1]["nom_sub_text"], "Z")
        self.assertEqual(updated.text_diff[1]["vi_pos"], [[6, 9]])
        self.assertEqual(updated.text_diff[1]["vi_sub_text"], "hai")

    def test_save_and_load_roundtrip_xlsx(self) -> None:
        row = self._make_sample_row()
        book = ReviewWorkbook(rows=[row])
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "sample_reviewed.xlsx"
            save_review_workbook(book, out_path)
            loaded = load_review_workbook(out_path)
            self.assertEqual(len(loaded.rows), 1)
            r = loaded.rows[0]
            self.assertEqual(r.img_id, "doc.001.jpg")
            self.assertEqual(r.sentence_id, "doc.001.1")
            self.assertEqual(r.ch_text, "ABC")
            self.assertEqual(r.vi_text, "mot hai ba")
            self.assertEqual(r.ch_colors, [COLOR_WARN, COLOR_ERROR, COLOR_NORMAL])
            self.assertEqual(len(r.text_diff), 2)

    def test_stats_and_paths(self) -> None:
        row = self._make_sample_row()
        stats = compute_stats([row])
        self.assertEqual(stats["total_rows"], 1)
        self.assertEqual(stats["diff_rows"], 1)
        self.assertEqual(stats["warn_items"], 1)
        self.assertEqual(stats["error_items"], 1)

        p = Path("/tmp/doc.xlsx")
        rev = get_reviewed_path(p)
        self.assertEqual(rev, Path("/tmp/doc_reviewed.xlsx"))
        self.assertEqual(get_original_path(rev), p)

    def test_tokenize_text(self) -> None:
        ch_tokens = tokenize_text(
            "傳各聖", [COLOR_ERROR, COLOR_NORMAL, COLOR_NORMAL], is_ch=True
        )
        self.assertEqual([t.text for t in ch_tokens], ["傳", "各", "聖"])
        self.assertEqual(ch_tokens[0].color, COLOR_ERROR)

        vi_tokens = tokenize_text(
            "Giuse Maria.", [COLOR_WARN] * 5 + [COLOR_NORMAL] * 7, is_ch=False
        )
        self.assertEqual([t.text for t in vi_tokens], ["Giuse", "Maria", "."])
        self.assertEqual(vi_tokens[0].color, COLOR_WARN)


if __name__ == "__main__":
    unittest.main()
