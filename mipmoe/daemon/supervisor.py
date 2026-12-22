"""Backend process supervisor: start, watch, restart with backoff, report state.

It owns exactly one process - the one it started - and that is the only process it
will ever terminate. There is deliberately no way to hand it a pid.
"""
from __future__ import annotations

import subprocess
import time
from collections.abc import Callable

STOPPED, STARTING, READY, RESTARTING, FAILED = "stopped", "starting", "ready", "restarting", "failed"
DEFAULT_BACKOFF_S = (1.0, 2.0, 5.0, 15.0, 30.0, 60.0)
DEFAULT_START_TIMEOUT_S = 600.0     # a 30B model with a 1M context loads slowly
STOP_WAIT_S = 20.0


class BackendSupervisor:
    """Keeps one engine process alive. Drive it by calling poll() on an interval."""

    def __init__(self, command: Callable[[], list[str]], healthy: Callable[[], bool], *,
                 env: Callable[[], dict[str, str] | None] | None = None,
                 popen: Callable = subprocess.Popen, clock: Callable[[], float] = time.monotonic,
                 backoff_s: tuple[float, ...] = DEFAULT_BACKOFF_S,
                 start_timeout_s: float = DEFAULT_START_TIMEOUT_S,
                 max_restarts: int | None = None,
                 on_ready: Callable[[int], object] | None = None) -> None:
        """on_ready gets the engine's pid after every successful start, restarts included."""
        self._command, self._healthy, self._env = command, healthy, env
        self._popen, self._clock, self._on_ready = popen, clock, on_ready
        self.backoff_s, self.start_timeout_s, self.max_restarts = backoff_s, start_timeout_s, max_restarts
        self.state = STOPPED
        self.restarts = 0            # restarts since the engine was last ready
        self.total_restarts = 0
        self.last_exit_code: int | None = None
        self.last_reason = ""
        self._proc = None            # only ever a process this object started
        self._started_at = 0.0
        self._restart_at = 0.0

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def accepting(self) -> bool:
        """True when the gateway may forward requests; otherwise it should hold them."""
        return self.state == READY

    def status(self) -> dict:
        wait = max(0.0, self._restart_at - self._clock()) if self.state == RESTARTING else None
        return {"state": self.state, "pid": self.pid, "restarts": self.total_restarts,
                "last_exit_code": self.last_exit_code, "reason": self.last_reason,
                "next_start_in_s": None if wait is None else round(wait, 1)}

    def start(self) -> None:
        if self._proc is None:
            self._spawn()

    def _spawn(self) -> None:
        env = self._env() if self._env is not None else None
        self._proc = self._popen(list(self._command()), env=env)
        self._started_at = self._clock()
        self.state = STARTING

    def _terminate_own(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            proc.kill()

    def stop(self) -> None:
        """Stop the process this supervisor started, if it is still running."""
        self._terminate_own()
        self.state = STOPPED

    def restart(self, reason: str) -> None:
        """Stop our process and start it again after the next backoff step."""
        self._terminate_own()
        self._schedule(reason)

    def _schedule(self, reason: str) -> None:
        self.last_reason = reason
        if self.max_restarts is not None and self.restarts >= self.max_restarts:
            self.state = FAILED
            return
        delay = self.backoff_s[min(self.restarts, len(self.backoff_s) - 1)]
        self.restarts += 1
        self.total_restarts += 1
        self._restart_at = self._clock() + delay
        self.state = RESTARTING

    def poll(self) -> str:
        """One step: notice a crash, a finished start, or a due restart. Returns the state."""
        if self.state == RESTARTING:
            if self._clock() >= self._restart_at:
                self._spawn()
            return self.state
        if self.state not in (STARTING, READY):
            return self.state
        code = self._proc.poll()
        if code is not None:
            self.last_exit_code, self._proc = code, None
            self._schedule(f"backend exited with code {code}")
        elif self.state == STARTING:
            if self._healthy():
                self.state = READY
                if self._on_ready is not None:
                    try:
                        self._on_ready(self._proc.pid)
                    except Exception as exc:  # preparation only: a healthy engine must outlive its failure
                        self.last_reason = f"on_ready failed: {type(exc).__name__}: {exc}"
            elif self._clock() - self._started_at > self.start_timeout_s:
                self.restart(f"backend not healthy after {self.start_timeout_s:.0f} s")
        elif self._healthy():
            self.restarts = 0   # a healthy poll while ready: the backoff starts over
        return self.state
