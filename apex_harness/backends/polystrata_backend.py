"""PolyStrata backend (strata-poly, the GGUF-direct low-VRAM engine).

Confirmed in tools/polystrata/build/strata-poly.exe --help: --model, --max-context,
--kv (fp16 q8_0 q4_0 nvfp4 int8 int8k fp8), --batch N (at most 16), --serve, --no-draft.
Confirmed in tools/polystrata/terminal/serve/server.py --help: --engine, --config,
--host, --port, --parallel. STRATA_RAM_KEEP_GIB is in docs/DETAILS.md and docs/SETTINGS.md
and is read by that server.py (not by the engine binary).

The 6 GB + 16 GB profile, as this engine really spells it:
  STRATA_RAM_KEEP_GIB=4   environment of the server (it sets the engine's RAM floor)
  Q4_0 KV cache           --kv q4_0
  MTP drafting            on by default (the draft block; --no-draft turns it off)
  one sequence at a time  the default (--batch 0); N slots: --batch N / server --parallel N
  KV grown on demand      the default (--kv-whole is the opt-out); --kv-grow is a flag of
                          the pack-based strata engine and is not in strata-poly --help
"""
from __future__ import annotations

from apex_harness.backends._wrapped import WrappedBackend
from apex_harness.backends.base import ROOT, Capabilities, LaunchCommand, find_binary

REPO = "https://github.com/simplexai-labs/PolyStrata"
RAM_KEEP_ENV = "STRATA_RAM_KEEP_GIB"
RAM_KEEP_GIB = 4
KV_FORMATS = ("fp16", "q8_0", "q4_0", "nvfp4", "int8", "int8k", "fp8")
MAX_SLOTS = 16


def _slots(opts: dict) -> int:
    slots = int(opts.get("slots", 1))
    if not 1 <= slots <= MAX_SLOTS:
        raise ValueError(f"polystrata: --batch takes at most {MAX_SLOTS} slots, not {slots}")
    return slots


def _kv(opts: dict) -> str:
    kv = str(opts.get("kv", "q4_0"))
    if kv not in KV_FORMATS:
        raise ValueError(f"polystrata: --kv accepts {', '.join(KV_FORMATS)}, not {kv}")
    return kv


class PolyStrataBackend(WrappedBackend):
    name = "polystrata"
    server_script = ROOT / "tools/polystrata/terminal/serve/server.py"
    engine_name = "strata"
    config_env = "APEX_POLYSTRATA_CONFIG"
    config_dir = ROOT / "tools/polystrata/terminal"
    config_glob = "strata-*.json"
    model_flag = "--model"
    setup_hint = "run tools/polystrata/START-HERE.bat (its setup writes terminal/strata-<model>.json)"
    capabilities = Capabilities(
        openai_http=True, max_parallel=MAX_SLOTS, kv_quant=KV_FORMATS, health_path="/health",
        notes="HTTP is its own terminal/serve/server.py over the engine's --serve token "
              "protocol; 11 slots loaded and 16 ran out of VRAM at a 1M context on this host "
              "(benchmarks/results/backend_shootout.json)")

    def __init__(self) -> None:
        super().__init__(find_binary(
            [str(ROOT / "tools/polystrata/polystrata.exe"),
             str(ROOT / "tools/polystrata/build/strata-poly.exe")],
            ["strata-poly", "polystrata"], env_var="APEX_POLYSTRATA_BIN"))

    def _wrapper_env(self, opts: dict) -> dict[str, str]:
        return {RAM_KEEP_ENV: str(opts.get("ram_keep_gib", RAM_KEEP_GIB))}

    def _engine_overrides(self, ctx: int, opts: dict) -> dict[str, str]:
        return {"--max-context": str(ctx), "--kv": _kv(opts)}

    def _wrapper_extra(self, opts: dict) -> list[str]:
        slots = _slots(opts)
        return ["--parallel", str(slots)] if slots > 1 else []

    def launch_command(self, model: str, ctx: int, port: int, **opts: object) -> LaunchCommand:
        """With config=PATH: the HTTP server on port. Without: the engine's token protocol."""
        self._require()
        if opts.get("config"):
            return self._http_command(model, ctx, port, opts["config"], opts)
        slots = _slots(opts)
        return LaunchCommand(
            [self.binary, "--model", model, "--max-context", str(ctx), "--kv", _kv(opts),
             *(["--batch", str(slots)] if slots > 1 else []), "--serve"],
            env=self._wrapper_env(opts),
            notes=("this is the engine's stdin/stdout token protocol and listens on no port; "
                   "serve_command() returns the HTTP server over it",))

    def install_hint(self) -> str:
        return (f"polystrata: git clone {REPO} tools/polystrata && "
                r"tools\polystrata\START-HERE.bat"
                f" (6 GB + 16 GB profile: {RAM_KEEP_ENV}={RAM_KEEP_GIB}, --kv q4_0, MTP draft "
                "on by default, --batch N for N slots)")
