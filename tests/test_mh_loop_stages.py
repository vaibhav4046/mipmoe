"""7-stage branch rounds in meta_harness.mh_loop (no model, no GPU: fake evaluator + fake host)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meta_harness import branch_router, mh_loop

GOOD_HOST = {"free_ram_gib": 12.0, "pagefile_used_mib": 100.0, "gpu_mem_mib": 0.0, "gpu_temp_c": 50.0}
LOW_RAM_HOST = {**GOOD_HOST, "free_ram_gib": 4.12}


def make_evaluator(single_by_tokens: dict[int, float]):
    """Fake run_eval: writes metrics.json from the candidate's max_tokens; passing gates."""

    def evaluate(candidate: Path, _url: str, _cached: bool = False) -> tuple[int, str]:
        config = json.loads((Path(candidate) / "config.json").read_text(encoding="utf-8"))
        single = single_by_tokens[config["max_tokens"]]
        metrics = {
            "candidate": Path(candidate).name, "verifier": "real", "task_pass_rate": 1.0,
            "single_stream_tok_s": single, "swarm_aggregate_tok_s": 1.5, "mean_context_tokens": 82.0,
            "gates": {
                "needle_1m_recall": {"value": True, "pass": True},
                "ppl_delta_pct": {"value": -0.1, "pass": True},
                "ram_gib": {"value": 8.5, "pass": True},
                "temp_c": {"value": 70.0, "pass": True},
            },
            "gate_pass": True,
        }
        (Path(candidate) / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        return 0, "ok"

    return evaluate


def go(tmp_path: Path, evaluator, host=GOOD_HOST, **kwargs) -> dict:
    return mh_loop.run_branches(
        workdir=tmp_path / "run", ledger_path=tmp_path / "ledger.json", backend_url="http://127.0.0.1:1",
        evaluator=evaluator, snapshot=lambda: dict(host), run_tests=False, repeats=3, **kwargs,
    )


def test_probes_route_to_their_own_branch(tmp_path):
    for branch, probe in mh_loop.BRANCH_PROBES.items():
        assert branch_router.route_request(probe, tmp_path / "none.json")["branch"] == branch


def test_each_branch_round_records_all_seven_stages_in_order(tmp_path):
    summary = go(tmp_path, make_evaluator({64: 1.0, 128: 1.0, 256: 1.0}), max_rounds=1)
    assert [r["branch"] for r in summary["round_log"]] == list(branch_router.BRANCHES)
    for res in summary["round_log"]:
        path = ROOT / res["round_dir"] / res["branch"] / "stages.json" if not Path(res["round_dir"]).is_absolute() \
            else Path(res["round_dir"]) / res["branch"] / "stages.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        assert list(record["stages"]) == list(mh_loop.STAGES)
        assert record["stages"]["frame"]["routing_matches"] is True
        assert record["stages"]["define"]["hypothesis"] and record["stages"]["define"]["prediction"]
        assert record["stages"]["design"]["edit_count"] == 1 <= record["stages"]["define"]["edit_budget"]
        assert (path.parent / "hypothesis.md").is_file()


def test_blocked_when_free_ram_too_low_creates_nothing_and_stops(tmp_path):
    called = []

    def evaluator(*args):
        called.append(args)
        return 0, ""

    summary = go(tmp_path, evaluator, host=LOW_RAM_HOST, max_rounds=3)
    assert summary["stop_reason"] == "blocked" and not called
    assert [r["status"] for r in summary["round_log"]] == ["blocked"] * 3  # every branch is logged, then stop
    run = summary["round_log"][0]["stages"]["run"]
    assert run["status"] == "blocked" and "4.12" in run["reason"]
    names = {p.name for p in (tmp_path / "run" / "candidates").iterdir()}
    assert names == {mh_loop.BASELINE_NAME}


def test_within_noise_is_rolled_back_and_branches_stop_after_three_flat_rounds(tmp_path):
    summary = go(tmp_path, make_evaluator({64: 1.1, 128: 1.0, 256: 0.9}), max_rounds=8)
    assert summary["stop_reason"] == "max_flat"
    assert all(count == 3 for count in summary["flat_rounds"].values())
    assert summary["best"] == {}
    assert all(res["verdict"] == "within_noise" for res in summary["round_log"] if res["status"] == "evaluated")
    assert not [p for p in (tmp_path / "run" / "candidates").iterdir() if p.name != mh_loop.BASELINE_NAME]
    assert (tmp_path / "run" / "rolled_back").is_dir()


def test_real_improvement_is_kept_and_becomes_the_next_parent(tmp_path):
    summary = go(tmp_path, make_evaluator({64: 2.0, 128: 1.0, 256: 1.0}), max_rounds=2, branches=("chat_fast_tools",))
    first, second = summary["round_log"]
    assert first["verdict"] == "improved" and first["stages"]["evolve"]["action"] == "keep"
    kept = summary["best"]["chat_fast_tools"]
    assert second["stages"]["frame"]["parent"] == kept


def test_regression_beyond_noise_is_rolled_back(tmp_path):
    summary = go(tmp_path, make_evaluator({64: 0.5, 128: 1.0, 256: 1.0}), max_rounds=1, branches=("chat_fast_tools",))
    res = summary["round_log"][0]
    assert res["verdict"] == "regressed" and res["stages"]["evolve"]["action"] == "rollback"
    assert summary["best"] == {}


def test_wall_clock_budget_stops_before_any_round(tmp_path):
    summary = go(tmp_path, make_evaluator({64: 1, 128: 1, 256: 1}), max_rounds=5, budget_s=0)
    assert summary["stop_reason"] == "wall_clock_budget" and summary["round_log"] == []


def test_compare_metrics_uses_noise_band_and_absolute_pass_rate():
    parent = {"task_pass_rate": 1.0, "single_stream_tok_s": 1.0, "swarm_aggregate_tok_s": None, "mean_context_tokens": 80.0}
    inside = {**parent, "single_stream_tok_s": 1.19, "mean_context_tokens": 90.0}
    assert mh_loop.verdict(mh_loop.compare_metrics(inside, parent), True) == "within_noise"
    faster = {**parent, "single_stream_tok_s": 1.3}
    assert mh_loop.verdict(mh_loop.compare_metrics(faster, parent), True) == "improved"
    assert mh_loop.verdict(mh_loop.compare_metrics(faster, parent), False) == "regressed"
    worse_pass = {**faster, "task_pass_rate": 0.6667}
    assert mh_loop.verdict(mh_loop.compare_metrics(worse_pass, parent), True) == "regressed"


def test_median_metrics_and_preflight_unmeasured_blocks():
    runs = [{"single_stream_tok_s": v} for v in (1.0, 5.0, 2.0)]
    assert mh_loop.median_metrics(runs)["single_stream_tok_s"] == 2.0
    assert mh_loop.median_metrics(runs)["swarm_aggregate_tok_s"] is None
    assert "could not be measured" in mh_loop.preflight_block({"free_ram_gib": None})
    assert mh_loop.preflight_block(GOOD_HOST) is None
    assert "GPU memory" in mh_loop.preflight_block({**GOOD_HOST, "gpu_mem_mib": 4000})


def test_max_tokens_direction_follows_truncation_evidence(tmp_path):
    cands = tmp_path / "candidates"
    (cands / "p").mkdir(parents=True)
    (cands / "p" / "config.json").write_text(json.dumps(
        {"backend": "llama", "max_tokens": 128, "pager_budget_tokens": 8192, "routing": "none", "swarm_slots": 4}))
    up = mh_loop.propose_for_branch("coding_long_horizon", "p", cands, {"truncated_requests": 2})
    down = mh_loop.propose_for_branch("coding_long_horizon", "p", cands, {"truncated_requests": 0})
    assert up["mutation"] == {"max_tokens": 256} and "stopped at the max_tokens cap" in up["hypothesis"]
    assert down["mutation"] == {"max_tokens": 64}


def _snaps(*items):
    it = iter(items)
    last = items[-1]

    def snap():
        return dict(next(it, last))

    return snap


def test_guarded_eval_aborts_on_gpu_temp_with_numbers(tmp_path):
    guard: dict = {}
    code, out = mh_loop.eval_guarded(tmp_path / "nope", "http://127.0.0.1:1", guard=guard, poll_s=0.01,
                                     snapshot=_snaps(GOOD_HOST, {**GOOD_HOST, "gpu_temp_c": 84.0}))
    assert code == mh_loop.ABORT_CODE and "84" in out and guard["max_temp_c"] == 84.0


def test_guarded_eval_aborts_on_pagefile_growth_and_low_available_ram(tmp_path):
    guard: dict = {}
    code, out = mh_loop.eval_guarded(tmp_path / "nope", "http://127.0.0.1:1", guard=guard, poll_s=0.01,
                                     snapshot=_snaps(GOOD_HOST, {**GOOD_HOST, "pagefile_used_mib": 105.0}))
    assert code == mh_loop.ABORT_CODE and "pagefile grew 5.0 MiB" in out
    guard = {}
    code, out = mh_loop.eval_guarded(tmp_path / "nope", "http://127.0.0.1:1", guard=guard, poll_s=0.01,
                                     snapshot=_snaps(GOOD_HOST, {**GOOD_HOST, "free_ram_gib": 0.6}))
    assert code == mh_loop.ABORT_CODE and "0.60 GiB" in out and guard["min_avail_gib"] == 0.6


def test_server_up_preflight_uses_abort_floor_and_ignores_gpu_in_use():
    loaded = {**GOOD_HOST, "free_ram_gib": 2.0, "gpu_mem_mib": 4400.0}
    assert mh_loop.preflight_block(loaded) is not None
    assert mh_loop.preflight_block(loaded, server_up=True) is None
    assert mh_loop.preflight_block({**loaded, "free_ram_gib": 0.7}, server_up=True) is not None
