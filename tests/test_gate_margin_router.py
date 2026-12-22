"""Tests for confidence-gated resident routing (Strata port prototype)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.scheduler.gate_margin_router import GateMarginRouter  # noqa: E402


def test_small_margin_reroutes_to_resident():
    router = GateMarginRouter(delta=0.05)
    decisions = router.decide(
        {0: 0.30, 1: 0.28, 2: 0.22, 3: 0.20}, resident_ids=[0, 1]
    )
    actions = {d.expert_id: d.action for d in decisions}
    assert actions[2] == "reroute_vram"
    assert actions[0] == "resident"
    assert router.summary()["reroutes"] >= 1


def test_large_margin_keeps_cold_exact():
    router = GateMarginRouter(delta=0.05)
    decisions = router.decide(
        {0: 0.10, 1: 0.09, 2: 0.60, 3: 0.21}, resident_ids=[0, 1]
    )
    actions = {d.expert_id: d.action for d in decisions}
    assert actions[2] == "cold_exact"


def test_entropy_spike_keeps_tail_exact():
    router = GateMarginRouter(delta=0.0, entropy_spike_factor=1.1, tail_start_rank=2)
    # Flat gates -> high entropy; with a low baseline this is a spike.
    decisions = router.decide(
        {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25},
        resident_ids=[0, 1],
        baseline_entropy=0.1,
    )
    actions = {d.expert_id: d.action for d in decisions}
    assert "keep_exact_cpu" in actions.values()
    assert router.summary()["exact_keeps"] >= 1


def test_reset_clears_stats():
    router = GateMarginRouter()
    router.decide({0: 0.5, 1: 0.5}, [0])
    router.reset()
    assert router.summary()["tokens"] == 0
