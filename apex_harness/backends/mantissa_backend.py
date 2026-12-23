"""Mantissa backend (MIT CUDA GGUF runtime, github.com/Rccrd12/mantissa).

The engine is pack-based (`mantissa generate --pack DIR ...`): its pack, tokenizer and
engine args are written by its own launcher (tools/mantissa/mantissa.py) into
mantissa-<model>.json. The HTTP API is tools/mantissa/serve/server.py, whose --help
confirms --engine, --config, --host and --port. Of the engine args this module only
ever changes --max-context and --kv, both in mantissa.exe --help.
"""
from __future__ import annotations

from apex_harness.backends._wrapped import WrappedBackend
from apex_harness.backends.base import ROOT, Capabilities, LaunchCommand, find_binary

REPO = "https://github.com/Rccrd12/mantissa"
KV_FORMATS = ("fp16", "int8", "q4_0", "nvfp4", "k8v4")


class MantissaBackend(WrappedBackend):
    name = "mantissa"
    server_script = ROOT / "tools/mantissa/serve/server.py"
    engine_name = "mantissa"
    config_env = "APEX_MANTISSA_CONFIG"
    config_dir = ROOT / "tools/mantissa"
    config_glob = "mantissa-*.json"
    model_flag = "--native"
    setup_hint = "run tools/mantissa/mantissa.py (it builds the pack and writes mantissa-<model>.json)"
    capabilities = Capabilities(
        openai_http=True, max_parallel=None, kv_quant=KV_FORMATS, health_path="/health",
        notes="HTTP is its own serve/server.py; needs a model pack built by mantissa.py; "
              "a slot flag is not in mantissa.exe --help, so the slot count stays whatever "
              "the run config holds")

    def __init__(self) -> None:
        super().__init__(find_binary(
            [str(ROOT / "tools/mantissa/build/mantissa.exe"), str(ROOT / "tools/mantissa/mantissa.exe")],
            ["mantissa"], env_var="APEX_MANTISSA_BIN"))

    def _engine_overrides(self, ctx: int, opts: dict) -> dict[str, str]:
        kv = str(opts.get("kv", "q4_0"))
        if kv not in KV_FORMATS:
            raise ValueError(f"mantissa: --kv accepts {', '.join(KV_FORMATS)}, not {kv}")
        return {"--max-context": str(ctx), "--kv": kv}

    def launch_command(self, model: str, ctx: int, port: int, **opts: object) -> LaunchCommand:
        self._require()
        if not opts.get("config"):
            raise RuntimeError(
                "mantissa needs a model pack: run tools/mantissa/mantissa.py to build the pack "
                "from the GGUF shards, then pass its run config (config=PATH or "
                f"{self.config_env}); serve_command() finds tools/mantissa/mantissa-*.json")
        return self._http_command(model, ctx, port, opts["config"], opts)

    def install_hint(self) -> str:
        return (f"mantissa: git clone {REPO} tools/mantissa && python tools/mantissa/mantissa.py "
                "(needs git, nvcc, cmake; builds for sm_86 and writes the model pack)")
