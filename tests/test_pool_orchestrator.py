"""CPU-mocked tests for PhaseOrchestrator VRAM mutex, hysteresis, settle hook, locks, and escalation."""
from pathlib import Path

import pytest

from apex_harness.daemon.probes import GpuSample
from apex_harness.pool.orchestrator import (
    FileLockTable,
    OwnershipConflictError,
    PhaseConfig,
    PhaseOrchestrator,
    VramBusyError,
)
from apex_harness.pool.router import Verdict


def test_vram_exclusivity_and_peak_guard():
    resident: list[str] = []
    readings = iter([GpuSample(vram_used_mib=12.0), GpuSample(vram_used_mib=5400.0)])

    def switch(mode: str) -> int:
        assert not resident, f"two models resident: {resident} and {mode}"
        resident.append(mode)
        return 4242

    def stop() -> None:
        resident.clear()

    orch = PhaseOrchestrator(switch_fn=switch, stop_fn=stop, vram_probe=lambda: next(readings))
    res = orch.ensure_phase("fast")
    assert res["swapped"] is True and res["mode"] == "fast"
    assert orch.swap_count == 1

    # Busy VRAM blocks swap
    busy = PhaseOrchestrator(switch_fn=switch, stop_fn=stop, vram_probe=lambda: GpuSample(vram_used_mib=850.0))
    with pytest.raises(VramBusyError, match="did not clear"):
        busy.ensure_phase("resident-full")

    # Peak VRAM limit triggers stop and clears active_mode
    peak_readings = iter([GpuSample(vram_used_mib=10.0), GpuSample(vram_used_mib=6050.0)])
    over = PhaseOrchestrator(switch_fn=switch, stop_fn=stop, vram_probe=lambda: next(peak_readings))
    with pytest.raises(VramBusyError, match="exceeded VRAM limit"):
        over.ensure_phase("too-big")
    assert over.active_mode is None and resident == []


def test_swap_hysteresis_batches_small_workers():
    orch = PhaseOrchestrator(
        config=PhaseConfig(min_explore_batch=3, min_subcode_batch=2),
        switch_fn=lambda m: 100,
        stop_fn=lambda: None,
        vram_probe=lambda: GpuSample(vram_used_mib=0.0),
    )
    orch.ensure_phase("cascade3_30b")
    assert orch.swap_count == 1

    skipped = orch.ensure_phase("lfm3_1.7b", batch_size=1, kind="explore_batch")
    assert skipped["swapped"] is False and skipped["reason"] == "below_batch_threshold"
    assert orch.active_mode == "cascade3_30b" and orch.swap_count == 1

    skipped_sub = orch.ensure_phase("neohorse_4b", batch_size=1, kind="subcode_batch")
    assert skipped_sub["swapped"] is False and skipped_sub["reason"] == "below_batch_threshold"

    swapped = orch.ensure_phase("lfm3_1.7b", batch_size=3, kind="explore_batch")
    assert swapped["swapped"] is True and orch.active_mode == "lfm3_1.7b"
    assert orch.swap_count == 2 and len(orch.swap_overhead_ms) == 2


def test_cold_start_settle_hook_only_for_hybrid_models(tmp_path):
    calls: list[tuple[int, Path, int]] = []
    orch = PhaseOrchestrator(
        switch_fn=lambda m: 777,
        stop_fn=lambda: None,
        vram_probe=lambda: GpuSample(vram_used_mib=0.0),
        settle_hook=lambda pid, path, layers: (calls.append((pid, path, layers)) or 1024),
    )
    model = tmp_path / "model.gguf"
    orch.ensure_phase("lfm3_1.7b", model_path=model, cpu_layers=0)
    assert calls == []

    res = orch.ensure_phase("cascade3_30b", model_path=model, cpu_layers=26)
    assert calls == [(777, model, 26)]
    assert res["settled_bytes"] == 1024


def test_file_lock_table_disjoint_and_release():
    locks = FileLockTable()
    locks.acquire("w1", ["src/a.py", "tests/test_a.py"])
    locks.acquire("w2", ["src/b.py"])
    with pytest.raises(OwnershipConflictError, match="src/a.py"):
        locks.acquire("w3", ["src\\a.py", "src/c.py"])
    assert locks.owner_of("src/c.py") is None
    locks.release("w1")
    locks.acquire("w3", ["src/a.py"])
    assert locks.owner_of("src/a.py") == "w3"


def test_escalation_ladder_retries_and_releases_locks():
    seen: list[str] = []
    orch = PhaseOrchestrator(
        switch_fn=lambda m: 1,
        stop_fn=lambda: None,
        vram_probe=lambda: GpuSample(vram_used_mib=0.0),
    )
    res = orch.run_escalated(
        "fix bug",
        run_fn=lambda stage, task: (seen.append(stage) or stage),
        verify_fn=lambda out: Verdict(out == "cascade3_30b", "" if out == "cascade3_30b" else "fail"),
        owned_files=["src/mod.py"],
        owner_id="job-1",
    )
    assert res["ok"] is True and res["stage"] == "cascade3_30b"
    assert seen == ["lfm3_1.7b", "lfm3_1.7b", "neohorse_4b", "neohorse_4b", "cascade3_30b"]
    assert orch.locks.owner_of("src/mod.py") is None

    fail = orch.run_escalated(
        "impossible",
        run_fn=lambda stage, task: "bad",
        verify_fn=lambda out: Verdict(False, "nope"),
        owned_files=["src/mod.py"],
        owner_id="job-2",
    )
    assert fail["ok"] is False and len(fail["attempts"]) == 8
    assert orch.locks.owner_of("src/mod.py") is None
