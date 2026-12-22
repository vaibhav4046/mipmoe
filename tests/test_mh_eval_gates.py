"""Eval v3.1: cached-artifact gate verification, live-probe hook, unverified status."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meta_harness.eval import run_eval

HEALTHY = {"vram_mib": "100", "ram_mib": "4096", "temp_c": "60"}


def write_artifacts(root: Path, recalled: bool = True, delta_pct: float = -0.1) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "live_1m_verified.json").write_text(
        json.dumps({"needle_test": {"recalled": recalled}}), encoding="utf-8"
    )
    (root / "measure_1m_kvtier_needle_check.json").write_text(
        json.dumps({"recalled": recalled}), encoding="utf-8"
    )
    (root / "ppl_kv_ab.json").write_text(json.dumps({"delta_pct": delta_pct}), encoding="utf-8")
    return root


@pytest.fixture
def healthy_host(monkeypatch):
    monkeypatch.setattr(run_eval, "telemetry_sample", lambda: dict(HEALTHY))


def test_default_mode_leaves_needle_and_ppl_unverified(healthy_host):
    gates = run_eval.evaluate_gates()
    for name in ("needle_1m_recall", "ppl_delta_pct"):
        assert gates[name]["pass"] is None
        assert gates[name]["status"] == "unverified"
    assert run_eval.gates_enforced(gates) is False


def test_cached_pass_records_path_mtime_and_hash(tmp_path, healthy_host):
    root = write_artifacts(tmp_path / "results")
    gates = run_eval.evaluate_gates(cached=True, results_dir=root)

    needle = gates["needle_1m_recall"]
    assert needle["pass"] is True and needle["status"] == "verified_cached"
    assert {Path(item["path"]).name for item in needle["evidence"]} == {
        "live_1m_verified.json",
        "measure_1m_kvtier_needle_check.json",
    }
    assert all(item["mtime"] and len(item["sha256"]) == 64 for item in needle["evidence"])
    assert gates["ppl_delta_pct"]["pass"] is True and gates["ppl_delta_pct"]["value"] == -0.1
    # a cached pass is admissible once the remaining gates are measured and pass
    gates["raw_traces"] = {"pass": True}
    assert run_eval.gates_enforced(gates) is True


def test_missing_artifact_is_unverified_never_a_pass(tmp_path, healthy_host):
    root = write_artifacts(tmp_path / "results")
    (root / "ppl_kv_ab.json").unlink()
    (root / "measure_1m_kvtier_needle_check.json").unlink()

    gates = run_eval.evaluate_gates(cached=True, results_dir=root)

    for name in ("needle_1m_recall", "ppl_delta_pct"):
        assert gates[name]["pass"] is None and gates[name]["status"] == "unverified"
        assert "missing or unreadable" in gates[name]["reason"]
    assert run_eval.gates_enforced({**gates, "raw_traces": {"pass": True}}) is False


def test_failing_cached_values_fail_the_gate(tmp_path, healthy_host):
    root = write_artifacts(tmp_path / "results", recalled=False, delta_pct=3.5)
    gates = run_eval.evaluate_gates(cached=True, results_dir=root)
    assert gates["needle_1m_recall"]["pass"] is False
    assert gates["ppl_delta_pct"]["pass"] is False


def test_malformed_artifact_value_is_unverified(tmp_path, healthy_host):
    root = write_artifacts(tmp_path / "results")
    (root / "ppl_kv_ab.json").write_text(json.dumps({"delta_pct": "n/a"}), encoding="utf-8")
    gates = run_eval.evaluate_gates(cached=True, results_dir=root)
    assert gates["ppl_delta_pct"]["status"] == "unverified"


def test_cached_gates_refuse_a_mock_backend(tmp_path, healthy_host):
    root = write_artifacts(tmp_path / "results")
    gates = run_eval.evaluate_gates(cached=True, results_dir=root, verifier="mock")
    assert gates["needle_1m_recall"]["status"] == "unverified"
    assert "real backend" in gates["needle_1m_recall"]["reason"]


def test_live_probe_wins_over_cache_and_failure_falls_back(tmp_path, healthy_host):
    root = write_artifacts(tmp_path / "results")
    calls = []

    def probe(name):
        calls.append(name)
        return {"value": False, "pass": False, "source": "probe"} if name == "needle_1m_recall" else None

    gates = run_eval.evaluate_gates(cached=True, results_dir=root, live_probe=probe)
    assert gates["needle_1m_recall"]["status"] == "verified_live"
    assert gates["needle_1m_recall"]["pass"] is False
    assert gates["ppl_delta_pct"]["status"] == "verified_cached"  # probe returned None
    assert calls == ["needle_1m_recall", "ppl_delta_pct"]

    def broken(name):
        raise RuntimeError("no server")

    gates = run_eval.evaluate_gates(live_probe=broken)
    assert gates["needle_1m_recall"]["pass"] is None
    assert "live probe failed: RuntimeError" in gates["needle_1m_recall"]["reason"]


def test_load_live_probe_validates_spec():
    assert run_eval.load_live_probe("json:dumps") is json.dumps
    with pytest.raises(ValueError):
        run_eval.load_live_probe("no_colon")


def test_real_repo_artifacts_verify_when_present():
    # Reads the actual benchmarks/results files; skipped if they were never produced.
    if not all((run_eval.RESULTS_DIR / f).is_file() for _, srcs in run_eval.CACHED_GATE_SOURCES.items() for f, _ in srcs):
        pytest.skip("measured artifacts not present")
    for name in run_eval.CACHED_GATE_SOURCES:
        gate = run_eval.cached_gate(name)
        assert gate["status"] == "verified_cached" and gate["pass"] is True


def test_heldout_refusal_is_unchanged(capsys):
    assert run_eval.main(["--candidate", "x", "--tasks", str(run_eval.TASKS_HELDOUT)]) == 2
    assert "REFUSED" in capsys.readouterr().err
