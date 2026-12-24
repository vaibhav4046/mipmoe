"""Graders and file building of the long-context sets."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import bench_long as long  # noqa: E402


@pytest.mark.parametrize(("kind", "gold", "text", "want"), [
    ("letter", "D", "B was tempting.\nANSWER: D", 1.0),
    ("letter", "D", "ANSWER: (B)", 0.0),
    ("letters", "A,B,F", "ANSWER: \\boxed{A, B, F}", 1.0),
    ("all", ["111", "222"], "ANSWER: 111 and 333", 0.5),
    ("any", ["France"], "ANSWER: france.", 1.0),
    ("word", "bathroom", "ANSWER: the bathroom", 1.0),
    ("word", "bathroom", "ANSWER: kitchen, hallway, garden, office or bathroom", 0.0),
    ("number", "7", "ANSWER: 9", 0.5625),
    ("exact", "2023-10-21", "ANSWER: 2023-10-21", 1.0),
    ("exact", "more common than", "I am not sure.", 0.0),
])
def test_grades(kind, gold, text, want):
    assert long.grade({"kind": kind, "gold": gold}, text) == pytest.approx(want)


def test_phrase_lists_ignore_order_only_when_the_rule_allows_it():
    item = {"gold": "Reports;Problems", "separators": ";"}
    assert long.grade(item | {"kind": "phrases"}, "\\boxed{problems; reports}") == 1.0
    assert long.grade(item | {"kind": "phrases_ordered"}, "\\boxed{problems; reports}") == 0.0
    assert long.grade({"kind": "judge", "gold": "x"}, "ANSWER: x") is None


def test_files_keep_every_sentence_and_stay_small():
    text = " ".join(f"Sentence number {i} ends here." for i in range(6000))
    files = long.parts("text", text)
    assert len(files) > 1 and max(map(len, files.values())) < long.PART + 500
    assert " ".join(" ".join(files.values()).split()) == text


def test_a_repository_is_split_into_its_files():
    text = "Repository:\n[start of a.py]\nx = 1\n[end of a.py]\n[start of src/b.py]\ny = 2\n[end of src/b.py]\n[start of ../c]\nz\n[end of ../c]\n"
    assert long.repository(text) == {"a.py": "x = 1", "src/b.py": "y = 2"}
