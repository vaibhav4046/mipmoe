"""Tests for incremental LightRAG-style graph and read-only RLM context pager."""
import ast
from pathlib import Path

import pytest

from apex_harness.agent.paths import PathEscape
from apex_harness.context_pager.incremental_graph import IncrementalGraph
from apex_harness.context_pager.rlm_repl import RLMContextPager


def _build_1m_token_fixture(root: Path, n_files: int = 120) -> Path:
    """Create ~4.1 MB (~1M tokens) synthetic Python repo with a unique needle symbol."""
    src = root / "pkg"
    src.mkdir(parents=True)
    filler = "# " + ("memory bandwidth roofline analysis sparse moe expert layer " * 14) + "\n"
    padding = filler * 42  # ~36 KiB per file * 120 files ~= 1.05M tokens
    for i in range(n_files):
        extra = "\n\ndef find_needle_turbo_kv(x: int) -> int:\n    return x * 3 + 7\n" if i == 77 else ""
        (src / f"mod_{i:03d}.py").write_text(
            f"def compute_{i:03d}(val: int) -> int:\n    return val + {i}\n{extra}\n{padding}",
            encoding="utf-8",
        )
    return src / "mod_077.py"


def test_rlm_1m_token_fixture_stays_under_24k_active_tokens(tmp_path):
    _build_1m_token_fixture(tmp_path, n_files=120)
    graph = IncrementalGraph(tmp_path, index_path=tmp_path / ".apex_work/graph.json")
    stats = graph.update()
    assert stats["reindexed"] == 120

    pager = RLMContextPager(tmp_path, graph=graph, max_active_tokens=24_000)
    manifest = pager.manifest()
    assert manifest["total_files"] == 120
    assert manifest["approx_total_tokens"] >= 900_000

    hits = pager.symbol_def("find_needle_turbo_kv")
    assert len(hits) == 1
    assert hits[0]["path"] == "pkg/mod_077.py"
    assert "return x * 3 + 7" in hits[0]["text"]

    slices = [{"slice_id": f"s{i}", "text": "x" * 2000, "question": "summarize"} for i in range(40)]
    batch = pager.call_worker_batch(slices, lambda sid, txt, q: "\n".join(f"{sid} line {k}" for k in range(30)))
    assert batch["approx_active_tokens"] <= 24_000
    assert all(len(s["summary"].splitlines()) <= 15 for s in batch["summaries"])


def test_incremental_single_file_edit_under_50ms(tmp_path):
    target = _build_1m_token_fixture(tmp_path, n_files=120)
    graph = IncrementalGraph(tmp_path)
    first = graph.update()
    assert first["reindexed"] == 120

    updated_text = target.read_text(encoding="utf-8") + "\ndef added_helper() -> bool:\n    return True\n"
    target.write_text(updated_text, encoding="utf-8")

    stats = graph.update(rel_paths=["pkg/mod_077.py"])
    assert stats["reindexed"] == 1
    assert stats["skipped"] == 0
    assert stats["elapsed_ms"] < 50.0, f"expected <50 ms, got {stats['elapsed_ms']}"

    full_warm = graph.update()
    assert full_warm["reindexed"] == 0
    assert full_warm["skipped"] == 120
    assert graph.find_symbol("added_helper")[0]["path"] == "pkg/mod_077.py"


def test_rlm_security_no_dynamic_exec_and_no_path_escape(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    pager = RLMContextPager(tmp_path)
    with pytest.raises((PathEscape, ValueError)):
        pager.peek("../secret.txt")

    source_path = Path(__file__).resolve().parents[1] / "apex_harness/context_pager/rlm_repl.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    forbidden = {"eval", "exec", "compile", "__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "subprocess" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module != "subprocess"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in forbidden
