"""Strata backend (Niko1221/Strata terminal CLI and inference server).

Confirmed in `strata launch --help` (strata 0.2.36): --model-path, --context SIZE (a
number of tokens is accepted), --kv FORMAT (int8 default, q4_0, k8v4, fp16; fp8 and k8v8
on some engines), --parallel N (1 to 64; the Qwen engine keeps 16 on NVIDIA), --mtp
on|off|auto, --port N, --yes, --no-tui. Confirmed in `strata serve --help`: --profile
CONFIG.json, --host, --port, --parallel.

The 6 GB + 16 GB profile, as this CLI really spells it:
  STRATA_RAM_KEEP_GIB=4   environment (docs/DETAILS.md: the same as the engine's
                          --ram-keep-gib "for a program that cannot pass the flag")
  Q4_0 KV cache           --kv q4_0
  KV grown on demand      STRATA_KV_GROW=1 in the environment (docs/DETAILS.md: the same
                          as the engine's --kv-grow, which `strata launch` does not have;
                          the engine says so and stays off when it cannot apply)
  MTP drafting            the CLI's default; --mtp on forces it where the engine would
                          leave it out (its help: not on a card of 12 GB or less), so it
                          is passed only when asked for with mtp="on"
  one request at a time   leave --parallel out ("--parallel 0" is not accepted: 1 to 64)
"""
from __future__ import annotations

import os

from apex_harness.backends.base import ROOT, Backend, Capabilities, LaunchCommand, find_binary

REPO = "https://github.com/Niko1221/Strata"
RAM_KEEP_ENV = "STRATA_RAM_KEEP_GIB"
RAM_KEEP_GIB = 4
KV_GROW_ENV = "STRATA_KV_GROW"
CONFIG_ENV = "APEX_STRATA_CONFIG"
KV_FORMATS = ("int8", "q4_0", "k8v4", "fp16", "fp8", "k8v8")
MTP_MODES = ("on", "off", "auto")
MAX_SLOTS = 64


class StrataBackend(Backend):
    name = "strata"
    launch_real = True
    capabilities = Capabilities(
        openai_http=True, max_parallel=MAX_SLOTS, kv_quant=KV_FORMATS, health_path="/health",
        notes="`strata launch --no-tui` sets the model up, starts the server and returns, so "
              "it cannot be supervised as a child process; with config=RUN_CONFIG the "
              "command is the foreground `strata serve --profile`. --parallel takes 1 to 64 "
              "(its help: the Qwen engine keeps 16 on NVIDIA). --yes answers its questions, one of "
              "which is whether to download an engine on a computer that has none. Not "
              "started or measured on this host")

    def __init__(self) -> None:
        super().__init__(find_binary(
            [str(ROOT / "tools/strata/strata.exe"), str(ROOT / "tools/strata/strata")],
            ["strata"], env_var="APEX_STRATA_BIN"))

    def launch_command(self, model: str, ctx: int, port: int, **opts: object) -> LaunchCommand:
        """`strata launch` for the model, or with config=PATH the foreground `strata serve`."""
        self._require()
        kv = str(opts.get("kv", "q4_0"))
        slots = int(opts.get("slots", 1))
        mtp = opts.get("mtp")
        if kv not in KV_FORMATS:
            raise ValueError(f"strata: --kv accepts {', '.join(KV_FORMATS)}, not {kv}")
        if not 1 <= slots <= MAX_SLOTS:
            raise ValueError(f"strata: --parallel takes 1 to {MAX_SLOTS}, not {slots}")
        if mtp is not None and mtp not in MTP_MODES:
            raise ValueError(f"strata: --mtp accepts {', '.join(MTP_MODES)}, not {mtp}")
        env = {RAM_KEEP_ENV: str(opts.get("ram_keep_gib", RAM_KEEP_GIB))}
        if opts.get("kv_grow", True):
            env[KV_GROW_ENV] = "1"
        parallel = ["--parallel", str(slots)] if slots > 1 else []
        config = opts.get("config") or os.environ.get(CONFIG_ENV)
        if config:
            return LaunchCommand(
                [self.binary, "serve", "--profile", str(config), "--host", "127.0.0.1",
                 "--port", str(port), *parallel],
                env=env, notes=(f"the context and KV format are the run config's; {model} "
                                f"and {ctx} are not passed to `strata serve`",))
        return LaunchCommand(
            [self.binary, "launch", "--model-path", model, "--context", str(ctx), "--kv", kv,
             *parallel, *(["--mtp", str(mtp)] if mtp else []),
             "--port", str(port), "--yes", "--no-tui"],
            env=env, notes=("returns once the server is up and leaves it running: stop it "
                            "with `strata launch --stop`, or pass config=RUN_CONFIG for a "
                            "foreground server",))

    def install_hint(self) -> str:
        return ("strata: irm -TimeoutSec 120 "
                f"{REPO}/releases/latest/download/install.ps1 | iex  "
                "(the installer from its README; then open a new terminal so `strata` is on PATH)")
