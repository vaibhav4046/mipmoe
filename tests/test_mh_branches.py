"""pareto.json per-branch winners and the router that reads them."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meta_harness import branch_router, pareto_frontier

CODING = "def f(xs):\n    return xs[len(xs)]\n```python\nxs\n```\nfix this bug in src/a.py"


def make_candidate(root: Path, name: str, config: dict, **metrics) -> None:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    base = {
        "task_pass_rate": 1.0,
        "single_stream_tok_s": 1.0,
        "swarm_aggregate_tok_s": 1.0,
        "mean_context_tokens": 80.0,
        "gates": {"temp_c": {"value": 60.0, "pass": True}, "needle_1m_recall": {"value": None, "pass": None}},
        "gate_pass": True,
    }
    (directory / "metrics.json").write_text(json.dumps({**base, **metrics}), encoding="utf-8")


def build(tmp_path: Path) -> tuple[Path, dict]:
    candidates = tmp_path / "candidates"
    make_candidate(candidates, "cand_a", {"backend": "llama", "swarm_slots": 2},
                   single_stream_tok_s=2.0, swarm_aggregate_tok_s=1.0)
    make_candidate(candidates, "cand_b", {"backend": "mantissa", "swarm_slots": 8},
                   single_stream_tok_s=1.0, swarm_aggregate_tok_s=3.0)
    make_candidate(candidates, "cand_c", {"backend": "polystrata"},
                   task_pass_rate=0.5, single_stream_tok_s=9.0, swarm_aggregate_tok_s=0.5)
    out = tmp_path / "pareto.json"
    assert pareto_frontier.main(["--candidates-dir", str(candidates), "--out", str(out)]) == 0
    return out, json.loads(out.read_text(encoding="utf-8"))


def test_branches_pick_distinct_measured_winners(tmp_path):
    _, data = build(tmp_path)
    branches = data["branches"]

    assert set(branches) == set(branch_router.BRANCHES)
    assert branches["coding_long_horizon"]["candidate"] == "cand_a"  # pass rate, then single stream
    assert branches["research_1m_retrieval"]["candidate"] == "cand_b"  # pass rate, then swarm
    assert branches["chat_fast_tools"]["candidate"] == "cand_c"  # single-stream speed first
    for entry in branches.values():
        measured = next(
            item["metrics"] for item in data["frontier"] if item["candidate"] == entry["candidate"]
        )
        assert entry["metrics"] == measured  # copied from metrics.json, nothing invented
        assert entry["unverified_gates"] == ["needle_1m_recall"]
        assert "not a per-workload measurement" in entry["scope"]


def test_dropped_candidates_never_win_a_branch(tmp_path):
    candidates = tmp_path / "candidates"
    make_candidate(candidates, "cand_ok", {"backend": "llama"}, single_stream_tok_s=1.0)
    make_candidate(candidates, "cand_fast_but_gated", {"backend": "mantissa"}, single_stream_tok_s=99.0,
                   gates={"ram_gib": {"value": 15.0, "pass": False}}, gate_pass=False)

    data = pareto_frontier.build_frontier(candidates)

    assert {entry["candidate"] for entry in data["branches"].values()} == {"cand_ok"}


def test_no_measured_frontier_yields_no_branches(tmp_path):
    (tmp_path / "candidates").mkdir()
    assert pareto_frontier.build_frontier(tmp_path / "candidates")["branches"] == {}


def test_router_reads_branch_winners_instead_of_defaults(tmp_path):
    pareto, _ = build(tmp_path)

    routed = branch_router.route_request(CODING, pareto)

    assert routed["branch"] == "coding_long_horizon"
    assert routed["config_source"] == "pareto.json:branches.coding_long_horizon"
    assert routed["candidate"] == "cand_a" and routed["fallback_reason"] is None
    assert routed["config"]["backend"] == "llama" and routed["config"]["swarm_slots"] == 2
    chat = branch_router.route_request("hello, how are you?", pareto)
    assert chat["candidate"] == "cand_c" and chat["config"]["backend"] == "polystrata"


def test_router_still_falls_back_when_a_branch_is_missing(tmp_path):
    pareto = tmp_path / "pareto.json"
    pareto.write_text(json.dumps({"frontier": [], "branches": {}}), encoding="utf-8")
    result = branch_router.branch_config("chat_fast_tools", pareto)
    assert result["config_source"] == "default" and "no per-branch entry" in result["fallback_reason"]


def test_checked_in_pareto_json_routes_all_three_branches():
    for branch in branch_router.BRANCHES:
        result = branch_router.branch_config(branch)
        assert result["config_source"] != "default", result["fallback_reason"]
        assert result["candidate"] and (ROOT / "meta_harness" / "candidates" / result["candidate"]).is_dir()
