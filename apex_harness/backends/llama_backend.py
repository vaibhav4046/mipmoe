"""llama.cpp backend: the verified fallback and 1M-needle baseline.

Flags confirmed in tools/llama_src/build/bin/llama-server.exe --help: -m, --host,
--port, -c, -t, --cache-type-k, --cache-type-v, --cpu-moe, --moe-cache-mib,
--moe-cache-cpu-share, -b, -ub, --flash-attn, -np, -nkvo, -cram, --ctx-checkpoints.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from apex_harness import engine_release
from apex_harness.backends.base import ROOT, Backend, Capabilities, LaunchCommand, find_binary

KV_TYPES = ("f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1")


LARGE_BATCH_MIB = 5960      # peak video memory with -ub 1024 was 5,949 MiB (benchmarks/results/prompt_read.json)


def _card_free_mib() -> int | None:
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],  # noqa: S607
                              capture_output=True, text=True, timeout=10, check=True)
        return int(done.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


# The RAM prompt cache keeps the main conversation while a side request (a title, a summary, a subagent) uses the slot.
# Estimate for Cascade-3 at 32K: a checkpoint is about 47 MiB, so a full conversation with 8 of them is about 530 MiB.
CACHE_RAM_MIB = 1024
CACHE_NEEDS_FREE_MIB = 8192     # free RAM before launch: the engine still has to load its CPU experts after this
CACHE_CHECKPOINTS = 8           # with the default of 32 a long conversation passes the limit, and the engine skips it


def _ram_free_mib() -> int:
    import psutil

    return psutil.virtual_memory().available >> 20


def _cache_flags() -> list[str]:
    """A bounded RAM prompt cache when enough RAM is free, else none. APEX_CACHE_RAM_MIB sets the size by hand (0: off)."""
    asked = os.environ.get("APEX_CACHE_RAM_MIB", "").strip()
    if asked and not asked.isdigit():
        raise ValueError(f"llama: APEX_CACHE_RAM_MIB must be a number of MiB, not {asked}")
    mib = int(asked) if asked else CACHE_RAM_MIB if _ram_free_mib() >= CACHE_NEEDS_FREE_MIB else 0
    return ["-cram", str(mib), *(["--ctx-checkpoints", str(CACHE_CHECKPOINTS)] if mib else [])]


class LlamaBackend(Backend):
    name = "llama"
    verified = True
    launch_real = True
    capabilities = Capabilities(
        openai_http=True, max_parallel=None, kv_quant=KV_TYPES, health_path="/health",
        slot_erase_api=True,
        notes="-np N server slots share the -c context; GET /slots and "
              "POST /slots/{id}?action=erase are in tools/server/README.md")

    def __init__(self) -> None:
        super().__init__(find_binary(
            [str(ROOT / "tools/llama_src/build/bin/llama-server.exe"), str(ROOT / "tools/llama_src/build/bin/llama-server"),
             *map(str, filter(None, [engine_release.installed_binary()]))],
            ["llama-server"], env_var="APEX_LLAMA_BIN"))

    def launch_command(self, model: str, ctx: int, port: int, **opts: object) -> LaunchCommand:
        self._require()
        kv = str(opts.get("kv", "q4_0"))
        if kv not in KV_TYPES:
            raise ValueError(f"llama: --cache-type-k accepts {', '.join(KV_TYPES)}, not {kv}")
        if opts.get("draft_type") == "draft-mtp":
            return self._at_engine(self._small_command(model, ctx, port, kv, opts))
        resident = opts.get("resident_cpu_moe_layers")
        if resident is not None:
            return self._at_engine(self._resident_command(model, ctx, port, kv, int(resident), opts))
        return self._at_engine(LaunchCommand([
            self.binary, "-m", model, "--host", "127.0.0.1", "--port", str(port),
            "-c", str(ctx), "-t", str(opts.get("threads", 8)),
            "--cache-type-k", kv, "--cache-type-v", kv,
            "--cpu-moe", "--moe-cache-mib", "128", "--moe-cache-cpu-share", "0.9",
            "-b", "256", "-ub", "128", "--flash-attn", "on",
            "-np", str(opts.get("slots", 1)), "-nkvo", *_cache_flags(),
        ], env=engine_release.library_env(self.binary)))

    def _at_engine(self, cmd: LaunchCommand) -> LaunchCommand:
        """The downloaded engine needs libraries from PATH, and Windows looks in the current folder first. So it starts
        in its own folder, and the file arguments become full paths."""
        ours = engine_release.installed_binary()
        if ours is not None and Path(self.binary) == ours:
            cmd[:] = [cmd[0], *(str(Path(a).resolve()) if Path(a).is_file() else a for a in cmd[1:])]
            cmd.cwd = str(ours.parent)
        return cmd

    def _small_command(self, model: str, ctx: int, port: int, kv: str, opts: dict) -> LaunchCommand:
        """A small dense model wholly on the card, with its own MTP drafter. These are the flags that were measured."""
        drafter, slots = str(opts.get("drafter") or ""), int(opts.get("slots", 1))
        if not Path(drafter).is_file():
            raise ValueError(f"llama: drafter {drafter or '(none)'} not found; get it with `apex pull neohorse-1-4b`")
        return LaunchCommand([
            self.binary, "-m", model, "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx * slots), "-np", str(slots),
            "-t", str(opts.get("threads", 4)), "-ngl", "99", "-fa", "on", "-fit", "off", "--cache-type-k", kv, "--cache-type-v", kv,
            *_cache_flags(), "--jinja", "-md", drafter, "-ngld", "99", "--spec-type", "draft-mtp", "--spec-draft-n-max", "4",
        ], env=engine_release.library_env(self.binary))

    def _resident_command(self, model: str, ctx: int, port: int, kv: str, cpu_moe_layers: int, opts: dict) -> LaunchCommand:
        """Experts live in VRAM except the first cpu_moe_layers. Repeated text is drafted 48-64 tokens at a time from
        the context, or, with opts["drafter"], new text is drafted 4 tokens at a time by a DFlash2 model.

        MIPMOE_NGRAM_RS=1 (our patch in tools/llama_src/common/common.h) gives n-gram drafts a rollback budget, so a
        round neither checkpoints the recurrent state nor re-decodes kept tokens. An unpatched build ignores it.
        ngram_rollback=False leaves it off: the budget holds 64 copies of the recurrent state, about 3 GiB for Mamba-2.
        """
        slots = int(opts.get("slots", 1))
        ub = int(opts.get("ubatch") or 256)
        if ub > 256 and (_card_free_mib() or 0) < LARGE_BATCH_MIB:      # another program uses the card
            ub = 256
        drafter = opts.get("drafter")
        if drafter and not Path(str(drafter)).is_file():
            raise ValueError(f"llama: drafter {drafter} not found; README.md says how to download and convert it")
        # 4 beat 3, 5 and 7 on this host: longer drafts touch more experts that sit in host RAM
        spec = (["-md", str(drafter), "-ngld", "99", "--spec-type", "draft-dflash2", "--spec-draft-n-max", "4"]
                if drafter else ["--spec-type", "ngram-mod"])
        return LaunchCommand([
            self.binary, "-m", model, "--host", "127.0.0.1", "--port", str(port),
            "-c", str(ctx * slots), "-np", str(slots), "-t", str(opts.get("threads", 8)),
            "-ngl", "99", "-ncmoe", str(cpu_moe_layers), "-fit", "off", "-fa", "on",
            "--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU,token_embd=CPU",
            "--cache-type-k", kv, "--cache-type-v", kv, "-b", str(max(1024, 2 * ub)), "-ub", str(ub), "--jinja",
            *spec, *_cache_flags(), *(["-nkvo"] if opts.get("kv_in_host") else []),
        ], env={**({"MIPMOE_NGRAM_RS": "1"} if opts.get("ngram_rollback", True) else {}), **engine_release.library_env(self.binary)})

    def install_hint(self) -> str:
        return f"llama: get the engine with `apex setup`, or build it with scripts/build_llama_src.bat, or .sh on Linux ({ROOT / 'tools/llama_src'})"
