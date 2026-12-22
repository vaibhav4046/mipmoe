"""llama-server MoE-cache sweep harness (live runs require an installed llama-server).

Inspired by ggml-org/llama.cpp's moe-cache tuning scripts. This module is fully
unit-testable without llama-server via --dry-run and parse_* helpers. When run
live it starts llama-server with -lv 4, captures the `llama_moe_cache:` summary,
polls dedicated VRAM, and flags configs slower than the uncached baseline or
at risk of Windows Shared GPU Memory spillover.

No weights are downloaded by this script: --model must be a local path.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.hardware_probe import (  # noqa: E402
    OTHER_VRAM_HEADROOM_MIB,
    WINDOWS_VRAM_HEADROOM_MIB,
    probe_hardware,
)

# Current llama.cpp (b13002 / v1.1.1) format, emitted at graceful shutdown.
CACHE_LOG_RE = re.compile(
    r"llama_moe_cache:\s*ubatch\s*<=\s*8:\s*hits\s*=\s*(\d+)\s*,"
    r"\s*misses\s*=\s*(\d+)\s*\((\d+)\s*on the CPU\)\s*,"
    r"\s*hit rate\s*=\s*([\d.]+)\s*%"
    r"\s*,\s*uploaded\s*=\s*([\d.]+)\s*MiB",
    re.IGNORECASE,
)
LARGE_LOG_RE = re.compile(
    r"llama_moe_cache:\s*ubatch\s*>\s*8:\s*hits\s*=\s*(\d+)\s*,"
    r"\s*misses\s*=\s*(\d+)\s*\((\d+)\s*on the CPU\)\s*,"
    r"\s*hit rate\s*=\s*([\d.]+)\s*%",
    re.IGNORECASE,
)
# Older/alternate format retained for compatibility.
LEGACY_CACHE_LOG_RE = re.compile(
    r"llama_moe_cache:\s*hits\s*=\s*(\d+)\s*,\s*misses\s*=\s*(\d+)\s*,"
    r"\s*misses on CPU\s*=\s*(\d+)\s*,\s*hit rate\s*=\s*([\d.]+)\s*%?"
    r"\s*,\s*MiB uploaded\s*=\s*([\d.]+)",
    re.IGNORECASE,
)
TOK_S_RE = re.compile(r"([\d.]+)\s+tokens per second", re.IGNORECASE)


def parse_llama_moe_cache_log(text: str) -> dict | None:
    """Parse the decode (ubatch <= 8) `llama_moe_cache:` summary line."""
    source = text or ""
    match = CACHE_LOG_RE.search(source) or LEGACY_CACHE_LOG_RE.search(source)
    if not match:
        return None
    parsed = {
        "hits": int(match.group(1)),
        "misses": int(match.group(2)),
        "misses_on_cpu": int(match.group(3)),
        "hit_rate_pct": float(match.group(4)),
        "mib_uploaded": float(match.group(5)),
    }
    large = LARGE_LOG_RE.search(source)
    if large:
        parsed["large_batch_hit_rate_pct"] = float(large.group(4))
    return parsed


def parse_decode_tok_per_s(text: str) -> float | None:
    match = TOK_S_RE.search(text or "")
    return float(match.group(1)) if match else None


def build_server_command(args: argparse.Namespace) -> list[str]:
    """Return the exact llama-server argv for one sweep point."""
    cmd = [
        "llama-server",
        "-m", args.model,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-c", str(args.ctx),
        "-t", str(args.threads),
        "-lv", "4",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
    ]
    if args.moe_cache_mib:
        cmd += ["--moe-cache-mib", str(args.moe_cache_mib)]
    if args.cpu_share is not None:
        cmd += ["--moe-cache-cpu-share", str(args.cpu_share)]
    return cmd


def wait_healthy(port: int, timeout: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(0.4)
    return False


def poll_dedicated_vram(seconds: float) -> tuple[int, int]:
    """Return (max_used_mb, total_mb) from nvidia-smi; (0, 0) if unavailable."""
    peak, total = 0, 0
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            ).strip().splitlines()[0]
            used_mb, total_mb = [int(float(x)) for x in out.split(",")[:2]]
            peak = max(peak, used_mb)
            total = total_mb
        except Exception:
            pass
        time.sleep(0.05)
    return peak, total


def poll_wddm_memory() -> tuple[float, float]:
    """Return (shared_mb, dedicated_mb) from Windows GPU Adapter Memory counters.

    Returns (0.0, 0.0) when the counter set is unavailable (non-Windows).
    """
    if os.name != "nt":
        return 0.0, 0.0
    script = (
        "$p = Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage', "
        "'\\GPU Adapter Memory(*)\\Dedicated Usage'; "
        "$s = ($p.CounterSamples | Where-Object {$_.Path -like '*Shared Usage*'} | "
        "Measure-Object -Property CookedValue -Sum).Sum; "
        "$d = ($p.CounterSamples | Where-Object {$_.Path -like '*Dedicated Usage*'} | "
        "Measure-Object -Property CookedValue -Sum).Sum; "
        "Write-Output (\"{0} {1}\" -f ($s/1MB), ($d/1MB))"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", script],
            text=True, timeout=8,
        ).strip().split()
        return float(out[0]), float(out[1])
    except Exception:
        return 0.0, 0.0


def run_one_point(args: argparse.Namespace, cache_mib: int, cpu_share: float | None) -> dict:
    point_args = argparse.Namespace(**vars(args))
    point_args.moe_cache_mib = cache_mib
    point_args.cpu_share = cpu_share
    cmd = build_server_command(point_args)
    print(f"\n$ {' '.join(cmd)}")

    log_path = ROOT / "benchmarks" / "results" / (
        f"sweep_cache{cache_mib}_share{cpu_share}.log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        # A new process group lets CTRL_BREAK_EVENT reach llama-server so it
        # exits gracefully and prints the llama_moe_cache: summary line.
        creation_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        server = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT),
            creationflags=creation_flags,
        )
        stop_sampler = threading.Event()
        vram_peak = {"used": 0, "total": 0}
        baseline_shared, _ = poll_wddm_memory()
        wddm_peak = {"shared": baseline_shared}

        def sample_vram() -> None:
            while not stop_sampler.wait(0.25):
                used, total = poll_dedicated_vram(0.01)
                vram_peak["used"] = max(vram_peak["used"], used)
                vram_peak["total"] = total or vram_peak["total"]
                shared, _ = poll_wddm_memory()
                wddm_peak["shared"] = max(wddm_peak["shared"], shared)

        try:
            if not wait_healthy(args.port):
                raise RuntimeError("llama-server did not become healthy")
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": args.prompt}],
                "temperature": 0,
                "max_tokens": args.tokens,
                "stream": False,
            }
            request = urllib.request.Request(
                f"http://127.0.0.1:{args.port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            sampler = threading.Thread(target=sample_vram, daemon=True)
            sampler.start()
            started = time.monotonic()
            with urllib.request.urlopen(request, timeout=600) as response:
                response.read()
            elapsed = time.monotonic() - started
            stop_sampler.set()
            sampler.join(timeout=5)
        finally:
            stop_sampler.set()
            if hasattr(signal, "CTRL_BREAK_EVENT") and creation_flags:
                server.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
        peak_vram, total_vram = vram_peak["used"], vram_peak["total"]

    text = log_path.read_text(encoding="utf-8", errors="replace")
    cache = parse_llama_moe_cache_log(text)
    tok_s = parse_decode_tok_per_s(text)
    hw = probe_hardware()
    headroom = WINDOWS_VRAM_HEADROOM_MIB if hw.os_name == "Windows" else OTHER_VRAM_HEADROOM_MIB
    risk_cap = max(0, total_vram - headroom) if total_vram else 0
    return {
        "moe_cache_mib": cache_mib,
        "cpu_share": cpu_share,
        "tok_s_from_log": tok_s,
        "wall_seconds": round(elapsed, 2),
        "moe_cache": cache,
        "peak_dedicated_vram_mb": peak_vram,
        "dedicated_vram_total_mb": total_vram,
        "baseline_shared_gpu_memory_mb": round(baseline_shared, 2),
        "peak_shared_gpu_memory_mb": round(wddm_peak["shared"], 2),
        "shared_gpu_memory_growth_mb": round(
            max(0.0, wddm_peak["shared"] - baseline_shared), 2
        ),
        "spillover_risk": bool(risk_cap and peak_vram > risk_cap),
        "spillover_evidence": (
            "Dedicated VRAM vs safe cap (nvidia-smi) plus Windows "
            "'GPU Adapter Memory\\Shared Usage' counter delta; no Task Manager reading required"
        ),
        "log_file": str(log_path),
    }


def aggregate_from_logs() -> list[dict]:
    """Recover results from live sweep logs (e.g. after an interrupted run)."""
    pattern = re.compile(r"sweep_cache(\d+)_share([\d.]+)\.log")
    rows = []
    for path in sorted((ROOT / "benchmarks" / "results").glob("sweep_cache*_share*.log")):
        match = pattern.match(path.name)
        if not match:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        rows.append(
            {
                "moe_cache_mib": int(match.group(1)),
                "cpu_share": float(match.group(2)),
                "tok_s_from_log": parse_decode_tok_per_s(text),
                "moe_cache": parse_llama_moe_cache_log(text),
                "log_file": str(path),
                "vram_telemetry": "not recorded in this run; see WDDM validation JSON",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep llama-server MoE cache settings")
    parser.add_argument(
        "--model",
        default="<local-gguf-path>",
        help="LOCAL GGUF path (no downloads; required for a live run)",
    )
    parser.add_argument("--cache-mib", type=int, nargs="+", default=[0, 1024, 2048, 3072])
    parser.add_argument("--cpu-share", type=float, nargs="+", default=[0.0, 0.5, 0.75, 0.95])
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--prompt", default="Write a short Python function that reverses a string.")
    parser.add_argument("--dry-run", action="store_true", help="print commands, start nothing")
    parser.add_argument(
        "--from-logs", action="store_true",
        help="aggregate existing live sweep logs into JSON (no server started)",
    )
    parser.add_argument("--output", default="benchmarks/results/moe_cache_sweep_latest.json")
    args = parser.parse_args()

    combos = [(cache, share) for cache in args.cache_mib for share in args.cpu_share]
    if args.from_logs:
        rows = aggregate_from_logs()
        baseline = next(
            (r["tok_s_from_log"] for r in rows
             if r["moe_cache_mib"] == 0 and r["cpu_share"] == 0.0),
            None,
        )
        for row in rows:
            speed = row["tok_s_from_log"]
            row["incomplete"] = speed is None or (
                row["moe_cache_mib"] > 0 and row["moe_cache"] is None
            )
            row["slower_than_uncached"] = bool(
                baseline and speed and row["moe_cache_mib"] > 0 and speed < baseline
            )
        payload = {
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "source": "parsed from actual llama-server -lv 4 logs on this host",
            "baseline_uncached_tok_s": baseline,
            "configurations": len(rows),
            "note": "VRAM/Shared Usage was not polled during this interrupted run",
            "results": rows,
        }
        out_path = ROOT / args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Aggregated {len(rows)} live configs -> {out_path}")
        return

    if args.dry_run:
        print("=== MipMoE MoE-cache sweep (DRY RUN — nothing started) ===")
        for cache, share in combos:
            point = argparse.Namespace(**vars(args))
            point.moe_cache_mib = cache
            point.cpu_share = share
            print(" ".join(build_server_command(point)))
        print(f"\n{len(combos)} configurations. Live runs require llama-server + a local GGUF.")
        return

    if shutil.which("llama-server") is None:
        print("[ERROR] llama-server not found in PATH. Use --dry-run or install llama.cpp.")
        sys.exit(1)
    if not Path(args.model).exists():
        print("[ERROR] --model must be a local GGUF path; this script never downloads weights.\n"
              "        Use --dry-run to inspect commands without a model.")
        sys.exit(1)

    results = [run_one_point(args, cache, share) for cache, share in combos]
    baseline = next(
        (r["tok_s_from_log"] for r in results if r["moe_cache_mib"] == 0 and r["cpu_share"] == 0.0),
        None,
    )
    for row in results:
        speed = row["tok_s_from_log"]
        row["slower_than_uncached"] = bool(
            baseline and speed and row["moe_cache_mib"] > 0 and speed < baseline
        )
    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "live llama-server -lv 4 runs (this host)",
        "baseline_uncached_tok_s": baseline,
        "note": "sweep JSON absent until a live run is authorized with llama-server + local GGUF",
        "results": results,
    }
    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
