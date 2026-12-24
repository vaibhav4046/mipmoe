"""The grader of the big-project test reads the final line only."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("psutil")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import bench_big_project as big  # noqa: E402


@pytest.mark.parametrize(("name", "text", "want"), [
    ("active", "It is not 128.\nANSWER: 256 MiB", True),
    ("active", "I saw 256 somewhere.\nANSWER: 128", False),
    ("active", "256", False),
    ("facts", "ANSWER: 7319, 2864, 5507", True),
    ("facts", "ANSWER: 2864, 7319, 5507", False),
    ("cold", "**ANSWER:** `GGML_TYPE_Q3_K`", True),
    ("shortlist", "ANSWER: 16,384", True),
])
def test_only_the_final_line_counts(name, text, want):
    assert big.right(name, text) is want
