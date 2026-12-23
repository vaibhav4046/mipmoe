"""24/7 watchdog: a thin compatibility layer over apex_harness.daemon.

The probes, the temperature limit and the idle-slot shrink come from the daemon; the
full policy (RAM floor, spill, pagefile, the action ladder, crash recovery) is
apex_harness.daemon.Governor. This class keeps the original one-decision-per-tick guard:
given a BackendSupervisor it restarts the backend on a breach; given only a process
object (the legacy call) it terminates that process, as it always did.
"""
from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import asdict, dataclass

from apex_harness.daemon import probes
from apex_harness.daemon.actions import shrink_idle_slots
from apex_harness.daemon.policy import DEFAULT_TEMP_LIMIT_C

DEFAULT_VRAM_MIB = 5600.0
DEFAULT_TEMP_C = DEFAULT_TEMP_LIMIT_C
DEFAULT_IDLE_S = 600.0


@dataclass(frozen=True)
class Metrics:
    """One sample. None means the source could not report that value."""

    vram_mib: float | None = None
    temperature_c: float | None = None
    ram_percent: float | None = None


@dataclass(frozen=True)
class Decision:
    """What the watchdog decided on one tick."""

    ts: float
    action: str
    reason: str
    metrics: Metrics

    def to_dict(self) -> dict:
        return {
            "ts": round(self.ts, 3),
            "action": self.action,
            "reason": self.reason,
            "metrics": asdict(self.metrics),
        }


def read_gpu_metrics() -> Metrics:
    """VRAM used and GPU temperature from nvidia-smi; empty Metrics if unavailable."""
    gpu = probes.read_gpu()
    return Metrics(vram_mib=gpu.vram_used_mib, temperature_c=gpu.temperature_c)


def default_metrics_provider() -> Metrics:
    """nvidia-smi for VRAM and temperature, psutil for RAM."""
    gpu = read_gpu_metrics()
    ram = probes.read_ram()
    ram_percent = None if ram is None else round(100.0 * (1.0 - ram.available_mib / ram.total_mib), 1)
    return Metrics(vram_mib=gpu.vram_mib, temperature_c=gpu.temperature_c, ram_percent=ram_percent)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


class WatchdogGuard:
    """One decision per tick, a bounded history, and at most one action per cause."""

    def __init__(
        self,
        metrics_provider=None,
        vram_limit_mib: float | None = None,
        temp_limit_c: float | None = None,
        idle_s: float | None = None,
        clock=time.monotonic,
        on_idle_shrink=None,
        process=None,
        history: int = 32,
        supervisor=None,
        backend_url: str | None = None,
    ) -> None:
        self.metrics_provider = metrics_provider or default_metrics_provider
        self.vram_limit_mib = (
            float(vram_limit_mib)
            if vram_limit_mib is not None
            else _env_float("APEX_WATCHDOG_VRAM_MIB", DEFAULT_VRAM_MIB)
        )
        self.temp_limit_c = (
            float(temp_limit_c)
            if temp_limit_c is not None
            else _env_float("APEX_WATCHDOG_TEMP_C", DEFAULT_TEMP_C)
        )
        self.idle_s = (
            float(idle_s)
            if idle_s is not None
            else _env_float("APEX_WATCHDOG_IDLE_S", DEFAULT_IDLE_S)
        )
        self.clock = clock
        if on_idle_shrink is None and backend_url:
            on_idle_shrink = lambda: shrink_idle_slots(backend_url)
        self.on_idle_shrink = on_idle_shrink
        self.process = process
        self.supervisor = supervisor
        self.decisions: deque[Decision] = deque(maxlen=max(1, int(history)))
        self._last_activity = clock()
        self._idle_shrunk = False
        self._stop_requested = False

    @property
    def recent(self) -> list[Decision]:
        return list(self.decisions)

    def note_activity(self) -> None:
        """A request was served: restart the idle timer and re-arm the shrink."""
        self._last_activity = self.clock()
        self._idle_shrunk = False

    def _breach(self, reason: str) -> tuple[str, str]:
        """Recover through the supervisor when there is one, else the legacy stop."""
        if self.supervisor is not None:
            self.supervisor.restart(reason)
            return "restart", reason
        return "stop", self._stop(reason)

    def _stop(self, reason: str) -> str:
        if self._stop_requested:
            return reason + " (stop already requested)"
        self._stop_requested = True
        if self.process is None:
            return reason + " (no server process configured)"
        try:
            self.process.terminate()
        except Exception as exc:  # the process may already be gone
            return reason + f" (terminate failed: {exc})"
        return reason

    def _shrink(self, idle_for: float) -> str:
        reason = f"idle {idle_for:.0f}s, KV shrink requested"
        if self.on_idle_shrink is None:
            return reason + " (no callback configured)"
        try:
            self.on_idle_shrink()
        except Exception as exc:
            return reason + f" (callback failed: {exc})"
        return reason

    def tick(self) -> Decision:
        """Sample metrics once and record the resulting decision."""
        now = self.clock()
        metrics = self.metrics_provider()
        if metrics.vram_mib is not None and metrics.vram_mib > self.vram_limit_mib:
            action, reason = self._breach(
                f"vram {metrics.vram_mib:.0f} MiB over cap {self.vram_limit_mib:.0f} MiB"
            )
            decision = Decision(now, action, reason, metrics)
        elif metrics.temperature_c is not None and metrics.temperature_c > self.temp_limit_c:
            action, reason = self._breach(
                f"temperature {metrics.temperature_c:.1f} C over cap {self.temp_limit_c:.0f} C"
            )
            decision = Decision(now, action, reason, metrics)
        elif not self._idle_shrunk and now - self._last_activity >= self.idle_s:
            self._idle_shrunk = True
            decision = Decision(now, "shrink_kv", self._shrink(now - self._last_activity), metrics)
        else:
            decision = Decision(now, "ok", "within limits", metrics)
        self.decisions.append(decision)
        return decision
