"""Shared launch logic for the engines that serve HTTP through their own bundled server.py.

Mantissa and PolyStrata engines speak a stdin/stdout token protocol; the OpenAI API is
their repository's serve/server.py, started with a run config their own setup writes
(exe, args, tokenizer, model_name). That config holds the pack/tokenizer paths, so it is
read from disk and never rebuilt from a benchmark record.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from apex_harness.backends.base import (
    Backend,
    LaunchCommand,
    arg_value,
    derive_run_config,
    find_run_config,
)


class WrappedBackend(Backend):
    """An engine whose HTTP API is `python serve/server.py --engine E --config C --port P`."""

    server_script: Path          # the engine repository's own HTTP server
    engine_name: str             # its --engine value
    config_env: str              # env var naming a run config
    config_dir: Path             # where the engine's setup writes run configs
    config_glob: str
    model_flag: str              # the config arg that names the model's first GGUF
    setup_hint: str              # what writes the run config

    def run_config(self, explicit: object = None) -> Path | None:
        return find_run_config(explicit, self.config_env, self.config_dir, self.config_glob)

    def http_ready(self) -> bool:
        return self.available() and self.server_script.is_file() and self.run_config() is not None

    def serve_command(self, model: str, ctx: int, port: int, **opts: object) -> LaunchCommand:
        """launch_command with the run config found on this host."""
        config = self.run_config(opts.pop("config", None))
        if config is None:
            raise RuntimeError(
                f"{self.name}: no run config found ({self.config_env}, or "
                f"{self.config_dir / self.config_glob}); {self.setup_hint}")
        return self.launch_command(model, ctx, port, config=config, **opts)

    def _engine_overrides(self, ctx: int, opts: dict) -> dict[str, str]:
        raise NotImplementedError

    def _wrapper_extra(self, opts: dict) -> list[str]:
        return []

    def _wrapper_env(self, opts: dict) -> dict[str, str]:
        return {}

    def _http_command(self, model: str, ctx: int, port: int, config: object,
                      opts: dict) -> LaunchCommand:
        if not self.server_script.is_file():
            raise RuntimeError(f"{self.name}: its HTTP server is missing: {self.server_script}")
        path = Path(str(config))
        base = json.loads(path.read_text(encoding="utf-8"))
        args = base.get("args") or []
        notes: list[str] = []
        configured = arg_value(args, self.model_flag)
        if configured and Path(configured).name != Path(model).name:
            raise RuntimeError(
                f"{self.name}: run config {path} is for {Path(configured).name}, not "
                f"{Path(model).name}; {self.setup_hint}")
        env = self._wrapper_env(opts)
        derive_to = opts.get("derive_to")
        if derive_to:
            derived = derive_run_config(base, exe=str(self.binary), env=env,
                                        overrides=self._engine_overrides(ctx, opts))
            path = Path(str(derive_to)) / f"{self.name}-{ctx}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(derived, indent=1), encoding="utf-8")
        elif arg_value(args, "--max-context") != str(ctx):
            notes.append(f"the run config serves --max-context "
                         f"{arg_value(args, '--max-context')}, not {ctx}: pass derive_to=DIR "
                         "to write a copy with the requested context")
        return LaunchCommand([
            sys.executable, str(self.server_script), "--engine", self.engine_name,
            "--config", str(path), "--host", "127.0.0.1", "--port", str(port),
            *self._wrapper_extra(opts),
        ], env=env, notes=tuple(notes))
