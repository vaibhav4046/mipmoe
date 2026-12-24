"""One GPU, one engine at a time: start a serve preset, or replace it with another one."""
from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from pathlib import Path

START_TIMEOUT_S = 300.0
STOP_WAIT_S = 20.0


class EngineError(RuntimeError):
    """The engine cannot start: the port is taken, a file is missing, or it exited while loading."""


class EngineSwitch:
    """Owns at most one engine process. It never stops an engine that somebody else started."""

    def __init__(self, port: int = 8080, *, log: Path | None = None, popen: Callable = subprocess.Popen, clock=time.monotonic, sleep=time.sleep) -> None:
        self.port, self.log = port, log
        self.url = f"http://127.0.0.1:{port}"
        self.mode: str | None = None
        self._popen, self._clock, self._sleep, self._proc = popen, clock, sleep, None

    def use(self, mode: str) -> None:
        """Make sure the preset `mode` answers on the port. A no-op when it already does."""
        if self.mode == mode and self._proc is not None and self._proc.poll() is None:
            return
        self.stop()
        from apex_harness import auth, cli
        from apex_harness.backends import all_backends
        from apex_harness.daemon import profiles, workingset

        prof = profiles.get(mode)
        backend = next(b for b in all_backends() if b.name == prof.backend)
        model = Path(cli.resolve_path(prof.model or cli.DEFAULT_MODEL))
        if not model.is_file():
            raise EngineError(f"the model of `{mode}` is missing: {model.name}. {next((n for n in prof.notes if 'apex pull' in n), '')}".strip())
        if backend.health(self.url, timeout=1.0)["ok"]:
            raise EngineError(f"another engine already answers on port {self.port}; stop it first")
        try:
            cmd = cli._apply_profile(backend.serve_command(str(model), prof.ctx, self.port, slots=prof.slots, **cli._profile_opts(prof)), prof)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            raise EngineError(str(exc)) from exc
        out = self.log.open("ab") if self.log else subprocess.DEVNULL
        try:
            self._proc = self._popen(list(cmd), env={**cmd.full_env(), **auth.engine_env()}, stdout=out, stderr=out, stdin=subprocess.DEVNULL,
                                     **({"cwd": cmd.cwd} if cmd.cwd else {}))
        finally:
            if self.log:
                out.close()
        deadline = self._clock() + START_TIMEOUT_S
        while not backend.health(self.url, timeout=2.0)["ok"]:
            if self._proc.poll() is not None:
                code, self._proc = self._proc.returncode, None
                raise EngineError(f"the engine for `{mode}` exited with code {code} while loading")
            if self._clock() > deadline:
                self.stop()
                raise EngineError(f"the engine for `{mode}` was not ready after {START_TIMEOUT_S:.0f} s")
            self._sleep(0.5)
        self.mode = mode
        if prof.resident_cpu_moe_layers:
            try:
                workingset.settle_experts(self._proc.pid, model, prof.resident_cpu_moe_layers)
            except (OSError, ValueError, EOFError):
                pass        # only the first answer is slower without it

    def stop(self) -> None:
        proc, self._proc, self.mode = self._proc, None, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class RunningEngine(EngineSwitch):
    """The engine that the chat uses already. A team shares it: the card has room for one. It never starts or stops it."""

    def __init__(self, url: str) -> None:
        super().__init__()
        self.url = url.rstrip("/")

    def use(self, mode: str) -> None:
        self.mode = mode

    def stop(self) -> None:
        self.mode = None
