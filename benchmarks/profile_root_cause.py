"""STEP 1: root-cause profile of the 1M-context decode rate.

Sweeps n_ctx over {4096, 65536, 131072, 1048576} on llama-server with the existing
Qwen4-35B-A3B-UD-IQ2_XXS weights, 128 generated tokens each, and records the
server eval rate, the client rate, VRAM, shared GPU spill, RAM/pagefile delta and
CPU. Writes benchmarks/results/root_cause_profile.json.
"""
from __future__ import annotations
import os

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

ROOT = Path(r"D:\project\mipmoe")
OUT = ROOT / "benchmarks/results/root_cause_profile.json"
MODEL = str(ROOT / "tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
LAUNCH = str(Path(os.environ.get("MIPMOE_WORK_DIR", ".mipmoe_work")) / "start_server_ctx.ps1")
LOG_DIR = Path(os.environ.get("MIPMOE_WORK_DIR", ".mipmoe_work"))
PORT = 8088
CTXS = [4096, 65536, 131072, 1048576]
PROMPT = "The special verification code is PLATINUM-8842. Remember it. What is the code?"
MAX_TOK = 128


def nvidia() -> tuple[int | None, int | None]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        used, total = (int(v) for v in out.split(","))
        return used, total
    except Exception:
        return None, None


def gpu_processes() -> list[dict]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        res = []
        for line in out.splitlines():
            pid, name, mem = line.split(", ")
            res.append({"pid": int(pid), "name": name, "mib": int(mem.split()[0])})
        return res
    except Exception:
        return []


def shared_gpu_mib() -> float | None:
    try:
        ps = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-Counter '\\GPU Process Memory(*)\\Shared Usage' -ErrorAction Stop).CounterSamples | "
             "Measure-Object -Property CookedValue -Sum | Select-Object -ExpandProperty Sum"],
            capture_output=True, text=True, timeout=60)
        return round(float(ps.stdout.strip())/1048576, 1)
    except Exception:
        return None


def stop_server() -> None:
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)


def nvidia_temp_power() -> dict | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10).stdout.strip()
        temp, power = out.split(",")
        return {"temp_c": float(temp), "power_w": float(power)}
    except Exception:
        return None


def server_pid() -> int | None:
    for p in psutil.process_iter(["name", "pid"]):
        if p.info["name"] and p.info["name"].lower() == "llama-server.exe":
            return p.info["pid"]
    return None


def run_ctx(ctx: int) -> dict:
    tag = f"prof_{ctx}"
    log = LOG_DIR / f"src_ctx_{tag}_err.log"
    stop_server()
    # no captured pipes: the started server would inherit them and keep the call blocked
    subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", LAUNCH, "-Tag", tag,
                    "-Ctx", str(ctx), "-Port", str(PORT)],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)

    t_load = time.perf_counter()
    ready = False
    while time.perf_counter() - t_load < 300:
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=3).status_code == 200:
                ready = True
                break
        except Exception:
            pass
        time.sleep(2)
    load_s = time.perf_counter() - t_load
    if not ready:
        return {"n_ctx": ctx, "ready": False}

    pid = server_pid()
    vram_loaded, vram_total = nvidia()
    shared_loaded = shared_gpu_mib()
    mem0 = psutil.virtual_memory()
    swap0 = psutil.swap_memory()
    proc = psutil.Process(pid) if pid else None
    cpu0 = proc.cpu_times() if proc else None

    t0 = time.perf_counter()
    ttft = None
    text = ""
    usage: dict = {}
    status = None
    with httpx.stream("POST", f"http://127.0.0.1:{PORT}/v1/chat/completions", json={
            "model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": MAX_TOK, "temperature": 0.0,
            "stream": True, "stream_options": {"include_usage": True}}, timeout=600) as resp:
        status = resp.status_code
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if ttft is None and obj.get("choices"):
                ttft = time.perf_counter() - t0
            for ch in obj.get("choices") or []:
                text += (ch.get("delta") or {}).get("content") or ""
            if obj.get("usage"):
                usage = obj["usage"]
    elapsed = time.perf_counter() - t0

    cpu1 = proc.cpu_times() if proc else None
    mem1 = psutil.virtual_memory()
    swap1 = psutil.swap_memory()
    vram_after, _ = nvidia()
    shared_after = shared_gpu_mib()
    tp_after = nvidia_temp_power()
    procs = gpu_processes()
    desktop_vram = sum(p["mib"] for p in procs if pid is None or p["pid"] != pid)

    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    evals = re.findall(r"eval time =\s*([\d.]+) ms /\s*(\d+) tokens \(\s*([\d.]+) ms per token,\s*([\d.]+) tokens per second", text)
    prompt_evals = re.findall(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", text)
    server_ms = float(evals[-1][2]) if evals else None
    server_tok_s = float(evals[-1][3]) if evals else None

    cpu_s = None
    if cpu0 and cpu1:
        cpu_s = (cpu1.user + cpu1.system) - (cpu0.user + cpu0.system)

    stop_server()
    time.sleep(3)

    return {
        "n_ctx": ctx,
        "ready": True,
        "load_s": round(load_s, 1),
        "server_eval_ms_per_tok": server_ms,
        "server_tok_s": server_tok_s,
        "prompt_eval_ms": float(prompt_evals[-1][0]) if prompt_evals else None,
        "client_tok_s": round(usage.get("completion_tokens", 0)/elapsed, 3) if usage else None,
        "completion_tokens": usage.get("completion_tokens"),
        "wall_s": round(elapsed, 1),
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "http_status": status,
        "temp_c": tp_after["temp_c"] if tp_after else None,
        "power_w": tp_after["power_w"] if tp_after else None,
        "desktop_vram_mib": desktop_vram,
        "vram_dedicated_mib_loaded": vram_loaded,
        "vram_dedicated_mib_total": vram_total,
        "vram_dedicated_mib_after": vram_after,
        "gpu_processes": gpu_processes(),
        "shared_gpu_mib_loaded": shared_loaded,
        "shared_gpu_mib_after": shared_after,
        "ram_available_mib_before": round(mem0.available/2**20),
        "ram_available_mib_after": round(mem1.available/2**20),
        "pagefile_used_mib_before": round(swap0.used/2**20),
        "pagefile_used_mib_after": round(swap1.used/2**20),
        "pagefile_delta_mib": round((swap1.used - swap0.used)/2**20),
        "cpu_s_during_request": round(cpu_s, 1) if cpu_s is not None else None,
        "cpu_pct_of_wall": round(100.0*cpu_s/elapsed, 1) if cpu_s is not None else None,
    }


def main() -> int:
    ctxs = [int(x) for x in sys.argv[1:]] or CTXS
    rows = []
    for ctx in ctxs:
        print(f"== n_ctx {ctx} ==", flush=True)
        row = run_ctx(ctx)
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ("load_s", "server_eval_ms_per_tok", "server_tok_s",
              "client_tok_s", "vram_dedicated_mib_loaded", "shared_gpu_mib_loaded", "pagefile_delta_mib",
              "cpu_pct_of_wall")}), flush=True)
        OUT.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
