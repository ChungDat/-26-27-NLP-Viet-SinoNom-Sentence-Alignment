"""Unit tests for src/pages/6_label_to_csv.py."""

import importlib.util
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parent.parent / "src" / "pages" / "6_label_to_csv.py"
SRC_DIR = MODULE_PATH.parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
SPEC = importlib.util.spec_from_file_location("label_to_csv", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
l2c = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(l2c)


def test_build_ch_stream_order_and_whitespace() -> None:
    ch_label = {
        "doc.465.jpg": ["甲 乙", "丙丁"],
        "doc.464.jpg": ["戊己庚"],
        "doc.463.jpg": ["辛壬"],
    }
    ch_sorted = ["doc.463.jpg", "doc.464.jpg", "doc.465.jpg"]
    vi_to_ch = {"doc.013.jpg": ["doc.465.jpg"]}

    stream = l2c.build_ch_stream("doc.013.jpg", ch_sorted, ch_label, vi_to_ch)
    assert stream == [
        ("doc.465.jpg", 1, "甲乙"),
        ("doc.465.jpg", 2, "丙丁"),
        ("doc.464.jpg", 1, "戊己庚"),
        ("doc.463.jpg", 1, "辛壬"),
    ]


def test_add_vi_pulls_ch_until_gte_and_merges_incomplete() -> None:
    vi_stream = [
        ("doc.013.jpg", 1, "Một hai. Ba"),
        ("doc.013.jpg", 2, "bốn năm."),
    ]
    ch_stream = [
        ("doc.465.jpg", 1, "AB"),
        ("doc.465.jpg", 2, "CD"),
        ("doc.464.jpg", 1, "EF"),
    ]
    state = l2c.create_alignment_state(vi_stream, ch_stream)

    # First vi transcription has 3 words -> needs >= 3 ch chars ("AB" + "CD" = 4 chars)
    assert l2c.add_next_vi_transcription(state)
    assert state["ch_cursor"] == 2
    assert state["ch_buf"] == "ABCD"

    rows = l2c.materialize_rows(state)
    assert [r["vi_txt"] for r in rows] == ["Một hai.", "Ba"]
    assert [r["ch_txt"] for r in rows] == ["AB", "C"]
    assert [r["sentence_id"] for r in rows] == ["doc.465.1", "doc.465.2"]

    # Second vi transcription ("bốn năm.", 2 words) merges with incomplete "Ba" -> "Ba bốn năm." (3 words)
    # Remaining ch_buf after "Một hai." (2 chars) is "CD" (2 chars) < 3, so pulls "EF" -> "ABCDEF"
    assert l2c.add_next_vi_transcription(state)
    assert state["ch_cursor"] == 3
    rows = l2c.materialize_rows(state)
    assert [r["vi_txt"] for r in rows] == ["Một hai.", "Ba bốn năm."]
    assert [r["vi_len"] for r in rows] == [2, 3]
    assert [r["ch_txt"] for r in rows] == ["AB", "CDE"]
    assert [r["sentence_id"] for r in rows] == ["doc.465.1", "doc.465.2"]


def test_adjust_ch_len_preserves_other_lengths() -> None:
    vi_stream = [
        ("doc.013.jpg", 1, "Một hai. Ba bốn. Năm sáu."),
    ]
    ch_stream = [
        ("doc.465.jpg", 1, "ABCD"),
        ("doc.464.jpg", 1, "EFGH"),
    ]
    state = l2c.create_alignment_state(vi_stream, ch_stream)
    l2c.add_next_vi_transcription(state)

    # Initial: 2, 2, 2 -> AB | CD | EF
    rows = l2c.materialize_rows(state)
    assert [r["ch_txt"] for r in rows] == ["AB", "CD", "EF"]
    assert [r["sentence_id"] for r in rows] == ["doc.465.1", "doc.465.2", "doc.464.1"]

    # Increase row 0 from 2 -> 3 (+1): row 1 and row 2 keep ch_len = 2, cursor shifts
    l2c.adjust_ch_len(state, 0, 3)
    rows = l2c.materialize_rows(state)
    assert [r["ch_len"] for r in rows] == [3, 2, 2]
    assert [r["ch_txt"] for r in rows] == ["ABC", "DE", "FG"]
    assert [r["sentence_id"] for r in rows] == ["doc.465.1", "doc.465.2", "doc.464.1"]

    # Undo restores 2, 2, 2
    assert l2c.undo_last_action(state)
    rows = l2c.materialize_rows(state)
    assert [r["ch_txt"] for r in rows] == ["AB", "CD", "EF"]


def test_add_vi_without_merging_incomplete() -> None:
    vi_stream = [
        ("doc.013.jpg", 1, "SÁCH TRUYỆN CÁC THÁNH"),
        ("doc.013.jpg", 2, "In tại Ninh"),
        ("doc.013.jpg", 3, "Phú Đường."),
    ]
    ch_stream = [
        ("doc.465.jpg", 1, "ABCDEFGHIJK"),
    ]
    state = l2c.create_alignment_state(vi_stream, ch_stream)

    l2c.add_next_vi_transcription(state)
    l2c.add_next_vi_transcription(state, merge_incomplete=False)
    rows = l2c.materialize_rows(state)
    assert [r["vi_txt"] for r in rows] == ["SÁCH TRUYỆN CÁC THÁNH", "In tại Ninh"]

    # Next default add still merges into "In tại Ninh" because it lacks ending punctuation
    l2c.add_next_vi_transcription(state, merge_incomplete=True)
    rows = l2c.materialize_rows(state)
    assert [r["vi_txt"] for r in rows] == ["SÁCH TRUYỆN CÁC THÁNH", "In tại Ninh Phú Đường."]
    assert [r["vi_len"] for r in rows] == [4, 5]
