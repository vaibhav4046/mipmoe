"""Backend adapter interface for the Apex harness.

Every flag a backend emits was read from that engine's own ``--help`` output (or,
for an engine with no binary here, from the documentation in its local clone);
each backend module names the source next to the flags it uses.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEALTH_TIMEOUT_S = 3.0


class BackendUnavailable(RuntimeError):
    """Raised when a backend's binaries are not installed."""


@dataclass(frozen=True)
class Capabilities:
    """What an engine can do, as its own help text or documentation states it."""

    openai_http: bool                 # serves an OpenAI-compatible HTTP API
    max_parallel: int | None          # simultaneous decode slots; None = no documented limit
    kv_quant: tuple[str, ...] = ()    # KV cache formats the engine accepts
    health_path: str | None = None    # GET path that answers when the server is up
    max_ctx: int | None = None        # largest context the engine accepts; None = not stated
    native_windows: bool = True
    slot_erase_api: bool = False      # POST /slots/{id}?action=erase frees an idle slot's KV
    notes: str = ""


class LaunchCommand(list):
    """An argv (a plain list) plus the environment additions it needs."""

    def __init__(self, argv: list[str], env: dict[str, str] | None = None,
                 notes: tuple[str, ...] = (), cwd: str | None = None) -> None:
        super().__init__(argv)
        self.env: dict[str, str] = dict(env or {})
        self.notes: tuple[str, ...] = tuple(notes)
        self.cwd = cwd      # None: the folder of the caller

    def full_env(self, base: dict[str, str] | None = None) -> dict[str, str]:
        """The process environment to start the argv with."""
        return {**(os.environ if base is None else base), **self.env}


class Backend:
    """A local inference backend that can serve a GGUF model."""

    name = "base"
    verified = False
    # launch_command(model, ctx, port) starts an HTTP server for that model on that port
    launch_real = False
    capabilities = Capabilities(openai_http=False, max_parallel=1)

    def __init__(self, binary: str | None = None) -> None:
        self.binary = binary

    def detect(self) -> str | None:
        """The engine binary's path, or None when it is not installed."""
        if self.binary is not None and Path(self.binary).is_file():
            return self.binary
        return None

    def available(self) -> bool:
        return self.detect() is not None

    def http_ready(self) -> bool:
        """True when launch_command would return a runnable HTTP server command."""
        return self.launch_real and self.available()

    def launch_command(self, model: str, ctx: int, port: int, **opts: object) -> LaunchCommand:
        raise NotImplementedError

    def serve_command(self, model: str, ctx: int, port: int, **opts: object) -> LaunchCommand:
        """The HTTP launch; engines that need a run config look it up here."""
        return self.launch_command(model, ctx, port, **opts)

    def install_hint(self) -> str:
        return f"{self.name}: no install hint"

    def health(self, base_url: str, timeout: float = HEALTH_TIMEOUT_S, transport=None) -> dict:
        """GET the engine's own health endpoint. ok is None when it documents none."""
        path = self.capabilities.health_path
        if path is None:
            return {"ok": None, "url": None, "status": None,
                    "error": f"{self.name} documents no health endpoint"}
        import httpx

        url = base_url.rstrip("/") + path
        try:
            with httpx.Client(timeout=timeout, transport=transport) as client:
                status = client.get(url).status_code
        except httpx.HTTPError as exc:
            return {"ok": False, "url": url, "status": None,
                    "error": f"{type(exc).__name__}: {exc}"}
        return {"ok": status == 200, "url": url, "status": status, "error": None}

    def _require(self) -> None:
        if not self.available():
            raise FileNotFoundError(self.install_hint())


def find_binary(candidates: list[str], names: list[str], env_var: str | None = None) -> str | None:
    """An env override, then the first existing candidate, then the first name on PATH."""
    override = os.environ.get(env_var, "").strip() if env_var else ""
    if override and Path(override).is_file():
        return override
    for c in candidates:
        if Path(c).is_file():
            return c
    for n in names:
        found = shutil.which(n)
        if found:
            return found
    return None


def find_run_config(explicit: object, env_var: str, folder: Path, pattern: str) -> Path | None:
    """A run config the engine's own setup wrote: the argument, the env var, then the folder."""
    for value in (explicit, os.environ.get(env_var)):
        if value and Path(str(value)).is_file():
            return Path(str(value))
    found = sorted(folder.glob(pattern)) if folder.is_dir() else []
    return found[0] if found else None


def set_arg(args: list[str], name: str, value: str) -> list[str]:
    """A copy of args with the value after name replaced, or name value appended."""
    out = [str(a) for a in args]
    if name in out and out.index(name) + 1 < len(out):
        out[out.index(name) + 1] = value
        return out
    return out + [name, value]


def arg_value(args: list[str], name: str) -> str | None:
    items = [str(a) for a in args]
    if name in items and items.index(name) + 1 < len(items):
        return items[items.index(name) + 1]
    return None


def derive_run_config(base: dict, *, exe: str, overrides: dict[str, str],
                      env: dict[str, str] | None = None) -> dict:
    """A copy of a setup-written run config with this host's binary and the given engine args."""
    args = list(base.get("args") or [])
    for name, value in overrides.items():
        args = set_arg(args, name, value)
    return {**base, "exe": exe, "args": args, "env": {**(base.get("env") or {}), **(env or {})}}
