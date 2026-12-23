"""Unified phase-swapping orchestrator for a single-GPU model pool.

Reuses ``pool.router`` (``TierController``, ``Verdict``), ``daemon.probes.read_gpu``,
and ``daemon.workingset.settle_experts``. Guarantees at most one GPU model resident at
a time, enforces batch-size swap hysteresis, and rejects overlapping file writes.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from apex_harness.daemon.probes import GpuSample, read_gpu
from apex_harness.daemon.workingset import settle_experts
from apex_harness.pool.router import TierController, Verdict

DEFAULT_LADDER = ("lfm3_1.7b", "neohorse_4b", "cascade3_30b", "qwen4_35b")


class OwnershipConflictError(RuntimeError):
    """Raised when two active workers attempt to write the same file path."""


class VramBusyError(RuntimeError):
    """Raised when GPU VRAM did not clear below the safety threshold before swapping."""


@dataclass(frozen=True)
class PhaseConfig:
    vram_clear_mib: float = 200.0
    peak_vram_limit_mib: float = 5900.0
    min_explore_batch: int = 3
    min_subcode_batch: int = 2
    max_retries_per_stage: int = 2
    ladder: tuple[str, ...] = DEFAULT_LADDER


def _norm_path(path: str) -> str:
    return str(path).replace("\\", "/").strip().removeprefix("./").lower()


class FileLockTable:
    """Thread-safe disjoint file-ownership table for parallel swarm writers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owners: dict[str, str] = {}

    def acquire(self, owner_id: str, paths: Sequence[str]) -> tuple[str, ...]:
        normalized = tuple(dict.fromkeys(_norm_path(p) for p in paths if str(p).strip()))
        with self._lock:
            for path in normalized:
                holder = self._owners.get(path)
                if holder is not None and holder != owner_id:
                    raise OwnershipConflictError(f"{path} is already locked by {holder}")
            for path in normalized:
                self._owners[path] = owner_id
        return normalized

    def release(self, owner_id: str) -> None:
        with self._lock:
            stale = [path for path, holder in self._owners.items() if holder == owner_id]
            for path in stale:
                del self._owners[path]

    def owner_of(self, path: str) -> str | None:
        with self._lock:
            return self._owners.get(_norm_path(path))


class PhaseOrchestrator:
    """Coordinates VRAM-exclusive phase swaps and deterministic verifier escalation."""

    def __init__(
        self,
        *,
        config: PhaseConfig | None = None,
        switch_fn: Callable[[str], int | None] | None = None,
        stop_fn: Callable[[], None] | None = None,
        vram_probe: Callable[[], GpuSample] = read_gpu,
        settle_hook: Callable[[int, Path, int], int] = settle_experts,
        controller: TierController | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or PhaseConfig()
        self._switch_fn = switch_fn
        self._stop_fn = stop_fn
        self._vram_probe = vram_probe
        self._settle_hook = settle_hook
        self.controller = controller or TierController()
        self._clock = clock
        self._vram_lock = threading.Lock()
        self.locks = FileLockTable()
        self.active_mode: str | None = None
        self.swap_count = 0
        self.swap_overhead_ms: list[float] = []

    def _should_skip_swap(self, target_mode: str, *, kind: str, batch_size: int) -> bool:
        if self.active_mode is None or self.active_mode == target_mode:
            return False
        if kind == "explore_batch" and batch_size < self.config.min_explore_batch:
            return True
        if kind == "subcode_batch" and batch_size < self.config.min_subcode_batch:
            return True
        return False

    def ensure_phase(
        self,
        target_mode: str,
        *,
        batch_size: int = 1,
        kind: str = "single",
        model_path: Path | None = None,
        cpu_layers: int = 0,
        pid: int | None = None,
    ) -> dict:
        """Ensure ``target_mode`` is resident unless hysteresis keeps the active model."""
        with self._vram_lock:
            if self.active_mode == target_mode:
                return {"mode": self.active_mode, "swapped": False, "reason": "already_active", "overhead_ms": 0.0}
            if self._should_skip_swap(target_mode, kind=kind, batch_size=batch_size):
                return {"mode": self.active_mode, "swapped": False, "reason": "below_batch_threshold", "overhead_ms": 0.0}

            started = self._clock()
            if self._stop_fn is not None:
                self._stop_fn()
            before = self._vram_probe()
            if before.vram_used_mib is not None and before.vram_used_mib >= self.config.vram_clear_mib:
                raise VramBusyError(
                    f"VRAM did not clear before loading {target_mode}: "
                    f"{before.vram_used_mib:.0f} MiB >= {self.config.vram_clear_mib:.0f} MiB"
                )
            loaded_pid = self._switch_fn(target_mode) if self._switch_fn is not None else None
            effective_pid = pid if pid is not None else loaded_pid
            settled_bytes = 0
            if cpu_layers > 0 and model_path is not None and effective_pid is not None:
                settled_bytes = int(self._settle_hook(effective_pid, model_path, cpu_layers))
            after = self._vram_probe()
            if after.vram_used_mib is not None and after.vram_used_mib > self.config.peak_vram_limit_mib:
                if self._stop_fn is not None:
                    self._stop_fn()
                self.active_mode = None
                raise VramBusyError(
                    f"{target_mode} exceeded VRAM limit: "
                    f"{after.vram_used_mib:.0f} MiB > {self.config.peak_vram_limit_mib:.0f} MiB"
                )
            self.active_mode = target_mode
            overhead_ms = round((self._clock() - started) * 1000.0, 3)
            self.swap_count += 1
            self.swap_overhead_ms.append(overhead_ms)
            return {
                "mode": target_mode,
                "swapped": True,
                "reason": "swapped",
                "overhead_ms": overhead_ms,
                "settled_bytes": settled_bytes,
                "vram_used_mib": after.vram_used_mib,
            }

    def run_escalated(
        self,
        task: str,
        *,
        run_fn: Callable[[str, str], str],
        verify_fn: Callable[[str], Verdict],
        owned_files: Sequence[str] = (),
        owner_id: str = "worker",
    ) -> dict:
        """Run deterministic verification after every attempt and escalate along ``config.ladder``."""
        if owned_files:
            self.locks.acquire(owner_id, owned_files)
        attempts: list[dict] = []
        try:
            for stage in self.config.ladder:
                for retry in range(1, self.config.max_retries_per_stage + 1):
                    self.ensure_phase(stage, batch_size=1, kind="single")
                    output = run_fn(stage, task)
                    verdict = verify_fn(output)
                    self.controller.record(verdict.ok)
                    attempts.append({"stage": stage, "retry": retry, "ok": verdict.ok, "reason": verdict.reason})
                    if verdict.ok:
                        return {"ok": True, "stage": stage, "attempts": attempts, "output": output}
            return {"ok": False, "stage": None, "attempts": attempts, "output": ""}
        finally:
            if owned_files:
                self.locks.release(owner_id)
