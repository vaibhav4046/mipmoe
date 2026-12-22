"""Meta-harness tests: validator, held-out refusal, raw traces, pareto, flat stop, rollback."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meta_harness import mh_loop, pareto_frontier  # noqa: E402
from meta_harness.eval import run_eval, validator  # noqa: E402

HARNESS_DIR = ROOT / "meta_harness"
BASELINE = HARNESS_DIR / "candidates" / "cand_0000_baseline"


def copy_candidate(tmp_path: Path, name: str = "cand_0000_baseline") -> Path:
    target = tmp_path / "candidates" / name
    target.mkdir(parents=True)
    shutil.copyfile(BASELINE / "harness.py", target / "harness.py")
    shutil.copyfile(BASELINE / "config.json", target / "config.json")
    return target


def candidate_metrics(**overrides) -> dict:
    metrics = {
        "task_pass_rate": 1.0,
        "single_stream_tok_s": 10.0,
        "swarm_aggregate_tok_s": 20.0,
        "mean_context_tokens": 100.0,
        "gates": {
            "temp_c": {"value": 60.0, "pass": True},
            "ram_gib": {"value": 8.0, "pass": True},
        },
        "gate_pass": True,
    }
    metrics.update(overrides)
    return metrics


# --- validator ---------------------------------------------------------------


def test_validator_accepts_baseline_and_rejects_bad_candidate(tmp_path):
    assert validator.validate_candidate(BASELINE) == []

    bad = copy_candidate(tmp_path)
    config = json.loads((bad / "config.json").read_text(encoding="utf-8"))
    config["tasks_heldout"] = "meta_harness/eval/tasks_heldout.jsonl"  # forbidden field
    config["swarm_slots"] = 999  # outside the bounded space
    (bad / "config.json").write_text(json.dumps(config), encoding="utf-8")

    errors = validator.validate_candidate(bad)

    assert any("allowed set" in reason for reason in errors)
    assert any("forbidden config field" in reason for reason in errors)
    assert any("outside bounded space" in reason for reason in errors)
    assert validator.main([str(bad)]) == 1


def test_validator_rejects_missing_harness(tmp_path):
    candidate = tmp_path / "candidates" / "empty"
    candidate.mkdir(parents=True)
    (candidate / "config.json").write_text("{}", encoding="utf-8")

    errors = validator.validate_candidate(candidate)

    assert "harness.py is missing" in errors
    assert validator.main([str(candidate)]) == 1


# --- held-out refusal --------------------------------------------------------


def test_run_eval_refuses_the_heldout_path(tmp_path, capsys):
    code = run_eval.main(
        ["--candidate", str(BASELINE), "--tasks", str(HARNESS_DIR / "eval" / "tasks_heldout.jsonl")]
    )
    assert code == 2
    assert "held-out" in capsys.readouterr().err

    # a copy under another name is still refused
    copy = tmp_path / "tasks_held_out.jsonl"
    copy.write_text("{}", encoding="utf-8")
    assert run_eval.main(["--candidate", str(BASELINE), "--tasks", str(copy)]) == 2


# --- raw traces --------------------------------------------------------------


def test_run_eval_saves_full_raw_traces(tmp_path):
    candidate = copy_candidate(tmp_path)
    backend = mh_loop.MockBackend().start()
    try:
        code = run_eval.main(["--candidate", str(candidate), "--backend-url", backend.url])
    finally:
        backend.stop()

    assert code == 0
    metrics = json.loads((candidate / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["verifier"] == "mock"
    assert metrics["task_pass_rate"] == 1.0
    assert metrics["single_stream_tok_s"] is not None
    assert metrics["swarm_aggregate_tok_s"] is not None
    assert metrics["mean_context_tokens"] is not None
    assert set(metrics["gates"]) == {
        "needle_1m_recall",
        "ppl_delta_pct",
        "ram_gib",
        "temp_c",
        "raw_traces",
    }
    # eval v3: unmeasured gates are enforced, never a null-pass
    assert metrics["gates"]["raw_traces"]["pass"] is True
    assert "needle_1m_recall" in metrics["unmeasured_gates"]
    assert metrics["gate_pass"] is False

    traces = sorted((candidate / "traces").glob("task_*.jsonl"))
    assert len(traces) == 3
    records = [json.loads(line) for line in traces[0].read_text(encoding="utf-8").splitlines() if line.strip()]
    requests = [record for record in records if record["kind"] == "request"]
    assert requests, "raw request records must be saved"
    assert requests[0]["request"]["messages"]  # the exact payload that was sent
    assert requests[0]["response"]["choices"]  # the exact response that came back
    assert any(record["kind"] == "final" for record in records)
    assert (candidate / "backend_eval.log").is_file()
    assert (candidate / "telemetry.csv").read_text(encoding="utf-8").startswith("timestamp,")


# --- pareto ------------------------------------------------------------------


def test_pareto_keeps_only_non_dominated_gated_candidates(tmp_path):
    candidates = tmp_path / "candidates"
    fixtures = {
        "a": candidate_metrics(),
        "b": candidate_metrics(single_stream_tok_s=9.0, swarm_aggregate_tok_s=18.0, mean_context_tokens=120.0),
        "c": candidate_metrics(
            gates={"temp_c": {"value": 91.0, "pass": False}}, gate_pass=False
        ),
        "d": candidate_metrics(
            task_pass_rate=0.5, single_stream_tok_s=12.0, swarm_aggregate_tok_s=None, mean_context_tokens=50.0
        ),
        "placeholder": {
            "task_pass_rate": None,
            "single_stream_tok_s": None,
            "swarm_aggregate_tok_s": None,
            "mean_context_tokens": None,
            "gates": {},
        },
    }
    for name, metrics in fixtures.items():
        directory = candidates / name
        directory.mkdir(parents=True)
        (directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    frontier = pareto_frontier.build_frontier(candidates)
    kept = [item["candidate"] for item in frontier["frontier"]]
    dropped = {item["candidate"] for item in frontier["dropped"]}

    assert kept == ["a", "d"]
    assert "b" in dropped  # dominated by a
    assert "c" in dropped  # gate failure
    assert "placeholder" in dropped  # nothing measured

    out = tmp_path / "pareto.json"
    assert pareto_frontier.main(["--candidates-dir", str(candidates), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["frontier"][0]["candidate"] == "a"


# --- loop --------------------------------------------------------------------


def test_loop_stops_after_three_flat_rounds(tmp_path, monkeypatch):
    monkeypatch.setattr(mh_loop, "round_improved", lambda before, pareto: False)
    backend = mh_loop.MockBackend().start()
    try:
        summary = mh_loop.run(
            rounds=10,
            k=1,
            flat_stop=3,
            backend_url=backend.url,
            workdir=tmp_path,
            ledger_path=tmp_path / "ledger.json",
        )
    finally:
        backend.stop()

    assert summary["stop_reason"] == "max_flat"
    assert summary["flat_rounds"] == 3
    assert len(summary["round_log"]) == 3
    ledger = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert [entry["round"] for entry in ledger["meta_harness_rounds"]] == [1, 2, 3]


def test_broken_candidate_is_rolled_back(tmp_path, monkeypatch):
    real_create = mh_loop.create_candidate

    def broken_create(candidates_dir, proposal):
        candidate = real_create(candidates_dir, proposal)
        (candidate / "harness.py").write_text(
            "class Harness:\n"
            "    def __init__(self, *args, **kwargs):\n"
            "        raise RuntimeError('broken candidate')\n",
            encoding="utf-8",
        )
        return candidate

    monkeypatch.setattr(mh_loop, "create_candidate", broken_create)
    backend = mh_loop.MockBackend().start()
    try:
        summary = mh_loop.run(
            rounds=1,
            k=1,
            backend_url=backend.url,
            workdir=tmp_path,
            ledger_path=tmp_path / "ledger.json",
        )
    finally:
        backend.stop()

    entry = summary["round_log"][0]
    assert len(entry["rolled_back"]) == 1
    rolled = entry["rolled_back"][0]
    assert "eval crashed" in rolled["reason"]
    moved = tmp_path / "rolled_back" / rolled["candidate"]
    assert (moved / "ROLLBACK_REASON.txt").is_file()
    assert not (tmp_path / "candidates" / rolled["candidate"]).exists()


def test_hypothesis_cites_exact_raw_trace_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(mh_loop, "round_improved", lambda before, pareto: False)
    backend = mh_loop.MockBackend().start()
    try:
        mh_loop.run(
            rounds=2,
            k=1,
            backend_url=backend.url,
            workdir=tmp_path,
            ledger_path=tmp_path / "ledger.json",
        )
    finally:
        backend.stop()

    hypothesis = (tmp_path / "round_002" / "hypothesis.md").read_text(encoding="utf-8")
    assert "Cited raw evidence" in hypothesis
    assert "traces/task_" in hypothesis  # file:line citation
    assert '"kind": "final"' in hypothesis  # verbatim raw JSON line
