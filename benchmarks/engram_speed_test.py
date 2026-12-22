"""Live test of the exact SSD-engram / MTP flag set, with P-core pinning.

No downloads. Uses the existing local GGUF and llama-server b13002.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.diagnose_bottleneck import (  # noqa: E402
    EVAL_TOK_s_RE,
    OFFLOAD_RE,
    PROMPT,
    PROMPT_TOK_s_RE,
)
from benchmarks.moe_cache_sweep import parse_llama_moe_cache_log  # noqa: E402

SERVER = ROOT / "tools" / "llama" / "llama-server.exe"
MODEL = ROOT / "tools" / "models" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
OUT = ROOT / "benchmarks" / "results" / "engram_speed_latest.json"
LOG = ROOT / "benchmarks" / "results" / "engram_speed.log"
P_CORES = list(range(8))  # 8 physical performance cores on this i5 (8P/4E)


def nvidia_sample() -> tuple[float, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            text=True, timeout=3,
        ).strip().splitlines()[0]
        u, m = [float(x) for x in out.split(",")[:2]]
        return u, int(m)
    except Exception:
        return 0.0, 0


def shared_mb() -> float:
    script = (
        "$p=Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage'; "
        "($p.CounterSamples | Measure-Object -Property CookedValue -Sum).Sum/1MB"
    )
    try:
        return float(subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", script], text=True, timeout=8
        ).strip())
    except Exception:
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant", default="full",
        choices=("full", "no_spec", "no_engram", "cache1024",
                 "baseline", "engram_uncached"),
    )
    args = parser.parse_args()
    env = os.environ.copy()
    env["PATH"] = str(SERVER.parent) + os.pathsep + env.get("PATH", "")
    cmd = [
        str(SERVER), "-m", str(MODEL),
        "-ngl", "99", "-ncmoe", "40", "--moe-cache-mib", "1536",
        "--moe-cache-cpu-share", "0.85",
        "-fit", "off", "-fa", "on", "--jinja", "-c", "16384",
        "-b", "1024", "-ub", "512",
        "--load-mode", "mmap", "--lazy-mode", "on",
        "-ot", "per_layer_token_embd=CPU",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
        "-lv", "4", "--host", "127.0.0.1", "--port", "8081",
        "-t", "8",
    ]
    if args.variant == "no_spec":
        cmd[cmd.index("--spec-type") + 1] = "none"
    elif args.variant == "no_engram":
        for flag in ("--lazy-mode", "-ot"):
            idx = cmd.index(flag)
            del cmd[idx : idx + 2]
        cmd[cmd.index("--load-mode") + 1] = "auto"
    elif args.variant == "cache1024":
        cmd[cmd.index("--moe-cache-mib") + 1] = "1024"
    elif args.variant == "baseline":
        for flag in ("--lazy-mode", "-ot"):
            idx = cmd.index(flag)
            del cmd[idx : idx + 2]
        cmd[cmd.index("--load-mode") + 1] = "auto"
        cmd[cmd.index("--spec-type") + 1] = "none"
        cmd[cmd.index("--moe-cache-mib") + 1] = "0"
    elif args.variant == "engram_uncached":
        cmd[cmd.index("--spec-type") + 1] = "none"
        cmd[cmd.index("--moe-cache-mib") + 1] = "0"
    out_path = OUT.with_name(f"engram_speed_{args.variant}.json")
    log_path = LOG.with_name(f"engram_speed_{args.variant}.log")
    print(f"=== SSD-engram test variant: {args.variant} ===")
    print("$ " + " ".join(cmd))
    print(f"P-core affinity: {P_CORES}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    samples: list[dict] = []
    baseline_shared = shared_mb()

    def sampler() -> None:
        disk = psutil.disk_io_counters().read_bytes
        last = time.monotonic()
        while not stop.wait(0.25):
            now = time.monotonic()
            current = psutil.disk_io_counters().read_bytes
            mb_s = (current - disk) / 1e6 / max(now - last, 1e-3)
            util, vram = nvidia_sample()
            samples.append({
                "disk_read_mb_s": round(mb_s, 2),
                "ram_available_gb": round(
                    psutil.virtual_memory().available / 1024 ** 3, 2
                ),
                "gpu_util_pct": util,
                "dedicated_vram_mb": vram,
                "shared_gpu_memory_mb": round(shared_mb(), 2),
            })
            disk, last = current, now

    with log_path.open("wb") as log:
        creation = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        server = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT),
            env=env, creationflags=creation,
        )
        try:
            psutil.Process(server.pid).cpu_affinity(P_CORES)
        except Exception as exc:
            print(f"[WARN] affinity not set: {exc}")
        try:
            ready = False
            for _ in range(240):
                try:
                    if httpx.get("http://127.0.0.1:8081/health", timeout=2).status_code == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError("server did not become healthy")
            sampler_thread = threading.Thread(target=sampler, daemon=True)
            sampler_thread.start()
            payload = {
                "model": "local",
                "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": 128,
                "temperature": 0,
            }
            started = time.monotonic()
            response = httpx.post(
                "http://127.0.0.1:8081/v1/chat/completions",
                json=payload, timeout=900,
            )
            response.raise_for_status()
            wall = round(time.monotonic() - started, 3)
            stop.set()
            sampler_thread.join(timeout=5)
        finally:
            stop.set()
            if hasattr(signal, "CTRL_BREAK_EVENT") and creation:
                server.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()

    text = log_path.read_text(encoding="utf-8", errors="replace")
    prompt = PROMPT_TOK_s_RE.search(text)
    decode = EVAL_TOK_s_RE.search(text)
    offload = OFFLOAD_RE.search(text)
    peak_shared = max((s["shared_gpu_memory_mb"] for s in samples), default=baseline_shared)
    result = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "variant": args.variant,
        "command": cmd,
        "p_core_affinity": P_CORES,
        "prompt_eval_tok_s": float(prompt.group(2)) if prompt else None,
        "prompt_tokens": int(prompt.group(1)) if prompt else None,
        "decode_tok_s": float(decode.group(2)) if decode else None,
        "decode_tokens": int(decode.group(1)) if decode else None,
        "offloaded_layers": f"{offload.group(1)}/{offload.group(2)}" if offload else None,
        "moe_cache": parse_llama_moe_cache_log(text),
        "wall_seconds": wall,
        "baseline_shared_gpu_memory_mb": round(baseline_shared, 2),
        "peak_shared_gpu_memory_mb": round(peak_shared, 2),
        "shared_gpu_memory_growth_mb": round(max(0.0, peak_shared - baseline_shared), 2),
        "peak_disk_read_mb_s": max((s["disk_read_mb_s"] for s in samples), default=0),
        "min_ram_available_gb": min((s["ram_available_gb"] for s in samples), default=0),
        "peak_gpu_util_pct": max((s["gpu_util_pct"] for s in samples), default=0),
        "sample_count": len(samples),
        "log": str(log_path),
    }
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        k: result[k] for k in (
            "prompt_eval_tok_s", "decode_tok_s", "offloaded_layers",
            "moe_cache", "shared_gpu_memory_growth_mb", "peak_disk_read_mb_s",
            "min_ram_available_gb",
        )
    }, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
