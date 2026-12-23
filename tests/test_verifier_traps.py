"""Adversarial trap tests for deterministic verifiers and temporal cold-archive memory."""
import sys

from apex_harness.agent.verifiers import (
    check_meta_harness_paths,
    verify_citations,
    verify_constraints,
    verify_math_expression,
    verify_python_code,
)
from apex_harness.vault.temporal import TemporalFactStore


def test_python_verifier_catches_syntax_and_failing_tests(tmp_path):
    bad_syntax = verify_python_code("def foo(:\n  return 1")
    assert not bad_syntax.passed and bad_syntax.stage == "ast"

    fail_script = tmp_path / "fail.py"
    fail_script.write_text("import sys; sys.exit(1)\n", encoding="utf-8")
    bad_test = verify_python_code("x = 1", test_cmd=f'"{sys.executable}" "{fail_script}"', folder=tmp_path)
    assert not bad_test.passed and bad_test.stage == "test"

    assert verify_python_code("def ok(): return 42").passed


def test_math_verifier_blocks_injection_and_lies():
    assert verify_math_expression(12, "sqrt(144)").passed
    assert verify_math_expression(120, "factorial(5)").passed
    assert not verify_math_expression(13, "sqrt(144)").passed

    evil = verify_math_expression(0, "__import__('os').system('echo pwned')")
    assert not evil.passed and "disallowed" in evil.reason
    huge = verify_math_expression(0, "2 ** 99999")
    assert not huge.passed and "exponent" in huge.reason


def test_constraint_verifier_catches_ifbench_violations():
    ok = verify_constraints("- alpha\n- beta\n\nSummary done.", {"min_words": 5, "max_words": 20, "min_bullets": 2, "exact_paragraphs": 2, "required_substrings": ["Summary"], "forbidden_substrings": ["delve"]})
    assert ok.passed

    bad = verify_constraints("Please delve into this.", {"min_words": 10, "forbidden_substrings": ["delve"], "json_valid": True, "exact_paragraphs": 2})
    assert not bad.passed
    assert "word count" in bad.reason and "forbidden" in bad.reason and "invalid JSON" in bad.reason and "paragraph" in bad.reason


def test_citation_verifier_catches_hallucinated_quotes():
    passages = {"S1": {"text": "RTX 3050 6 GB measured CUDA v3 GEMV at 153.02 GB/s."}}
    good = [{"claim": "GEMV reached 153.02 GB/s", "source": "S1", "quote": "153.02 GB/s"}]
    assert verify_citations(good, passages).passed

    fake_quote = [{"claim": "GEMV reached 999 GB/s", "source": "S1", "quote": "999 GB/s peak"}]
    assert not verify_citations(fake_quote, passages).passed

    fake_src = [{"claim": "Claim", "source": "S99", "quote": "153.02 GB/s"}]
    assert not verify_citations(fake_src, passages).passed

    assert not verify_citations([], passages).passed


def test_meta_harness_guard_blocks_protected_paths():
    assert check_meta_harness_paths(["apex_harness/agent/loop.py", "apex_harness/daemon/deepconf.py"]).passed
    for bad_path in (
        "meta_harness/eval/tasks_heldout.jsonl",
        "benchmarks/suites/coding.json",
        "apex_harness/agent/verifiers.py",
        "apex_harness/agent/check.py",
        "meta_harness/release_eval.py",
    ):
        res = check_meta_harness_paths([bad_path])
        assert not res.passed and res.stage == "meta_harness_guard"


def test_temporal_fact_store_hot_archive_and_cold_recall(tmp_path):
    store = TemporalFactStore(tmp_path / "temporal.db")
    try:
        id1 = store.upsert("cascade3_edit_speed", "89.7 tok/s", source_url="benchmarks/results/old.json", ttl_s=100.0, now=1000.0)
        id2 = store.upsert("cascade3_edit_speed", "110.2 tok/s", source_url="benchmarks/results/resident_code_edit.json", ttl_s=100.0, now=1020.0)

        hot = store.query("cascade3_edit_speed", now=1030.0)
        assert len(hot) == 1 and hot[0]["id"] == id2 and hot[0]["value"] == "110.2 tok/s"

        cold = store.query("cascade3_edit_speed", include_archived=True, now=1030.0)
        assert {r["id"] for r in cold} == {id1, id2}
        older = next(r for r in cold if r["id"] == id1)
        assert older["archived"] is True and older["superseded_by"] == id2

        # Expire id2 by advancing clock past 1020 + 100
        moved = store.evict_stale(now=1200.0)
        assert moved == 1
        assert store.query("cascade3_edit_speed", now=1200.0) == []
        assert len(store.query("cascade3_edit_speed", include_archived=True, now=1200.0)) == 2
    finally:
        store.close()
