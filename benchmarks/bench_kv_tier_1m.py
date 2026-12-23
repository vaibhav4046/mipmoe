"""The 1M mode (host KV tier) as `apex serve --mode raw-1m` starts it: VRAM, RAM, speed and recall on one short prompt.

Each prompt holds one fact. The model must return it, so a broken cold store or a broken indexer shows as a miss.
Point --engine at another build of llama-server to compare two engines.

    uv run --no-project --with httpx --with psutil python benchmarks/bench_kv_tier_1m.py --label q3_K
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
from bench_cold_start import PORT, URL, gpu_mib, wait_healthy  # noqa: E402
from apex_harness import cli  # noqa: E402
from apex_harness.backends import LlamaBackend  # noqa: E402
from apex_harness.daemon import profiles  # noqa: E402
from apex_harness.daemon.workingset import settle_experts  # noqa: E402
from apex_harness.tokenomics.system import shared_gpu_spill_mib  # noqa: E402

OUT = ROOT / "benchmarks/results/kv_tier_1m.json"
MAX_TOKENS = 400


def prompt(run: int) -> tuple[str, str]:
    """A different text and code in every run, so the n-gram drafter cannot copy an earlier answer."""
    text = "\n".join((ROOT / "docs" / n).read_text("utf-8") for n in ("ARCHITECTURE.md", "INVENTION_REPORT.md", "ROOFLINE_100TPS_PLAN.md"))
    text, code = text[run * 9000:run * 9000 + 8000], str(7319 + 1234 * run)
    return (f"{text[:4000]}\n\nThe storage code of the harbour is {code}.\n\n{text[4000:]}\n\n"
            "What is the storage code of the harbour? Answer with the code, then explain in 150 words what the text is about."), code


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="name of the engine build in the result file")
    ap.add_argument("--engine", type=Path, help="llama-server binary; default: the one apex finds")
    ap.add_argument("--ctx", type=int, default=1_048_576)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cpu-layers", type=int, help="resident layout: experts in VRAM except this many layers; default: experts streamed")
    a = ap.parse_args()
    opts = {} if a.cpu_layers is None else {**cli._profile_opts(profiles.get("resident-full")), "resident_cpu_moe_layers": a.cpu_layers}
    cmd = LlamaBackend().serve_command(str(cli.DEFAULT_MODEL), a.ctx, PORT, **{**opts, "slots": 1})
    argv = [str(a.engine), *list(cmd)[1:]] if a.engine else list(cmd)
    if a.cpu_layers is not None:
        argv += ["-nkvo"]      # K/V in host RAM, where the tier keeps it
    env = {**cmd.full_env(), "MIPMOE_KV_TIER": "1"}
    if a.engine:
        env["PATH"] = f"{a.engine.parent}{os.pathsep}{env.get('PATH', '')}"
    doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {"rows": []}
    swap = psutil.swap_memory().used
    (ROOT / ".apex_work").mkdir(exist_ok=True)
    with (ROOT / ".apex_work/kv_tier_1m.log").open("w") as log:
        proc = subprocess.Popen(argv, env=env, stdout=log, stderr=log)
        try:
            wait_healthy(proc)
            if a.cpu_layers is not None:
                settle_experts(proc.pid, Path(cli.DEFAULT_MODEL), a.cpu_layers)
            for run in range(a.runs):
                text, code = prompt(run)
                t0 = time.perf_counter()
                r = httpx.post(URL + "/v1/chat/completions", timeout=3600, json={
                    "messages": [{"role": "user", "content": text}], "max_tokens": MAX_TOKENS, "temperature": 0, "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False}})
                r.raise_for_status()
                msg, t = r.json()["choices"][0]["message"], r.json()["timings"]
                row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "engine": a.label, "model": Path(cli.DEFAULT_MODEL).name,
                       "metric": "single_stream", "ctx": a.ctx, "kv_active_mib": int(env.get("MIPMOE_KV_ACTIVE_MIB", 256)), "cpu_expert_layers": a.cpu_layers, "run": run, "prompt_tokens": t["prompt_n"], "found": code in (msg.get("content") or ""),
                       "prompt_tok_s": round(t["prompt_per_second"], 1), "decode_tok_s": round(t["predicted_per_second"], 2),
                       "decode_tokens": t["predicted_n"], "wall_s": round(time.perf_counter() - t0, 1), "vram_mib": gpu_mib(),
                       "shared_gpu_mib": shared_gpu_spill_mib(), "free_ram_gib": round(psutil.virtual_memory().available / 2**30, 2),
                       "engine_private_gib": round(psutil.Process(proc.pid).memory_info().private / 2**30, 2) if os.name == "nt" else None,
                       "pagefile_delta_mib": round((psutil.swap_memory().used - swap) / 2**20)}
                doc["rows"].append(row)
                OUT.write_text(json.dumps(doc, indent=1) + "\n", "utf-8", newline="\n")
                print({k: v for k, v in row.items() if k not in ("at", "model", "metric")}, flush=True)
        finally:
            if proc.poll() is not None:
                print(f"the engine exited with code {proc.returncode:#x}", file=sys.stderr)
            proc.kill()
            proc.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
