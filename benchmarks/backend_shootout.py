"""STEP 4: head-to-head backend shootout at long contexts with needle recall.

For every live backend and n_ctx in {65536, 131072, 1048576}: sustained server and
client tok/s, peak VRAM/RAM, pagefile delta and needle recall PASS/FAIL.
Writes benchmarks/results/backend_shootout.json.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from profile_root_cause import MODEL, nvidia, gpu_processes, shared_gpu_mib  # noqa: E402

from mipmoe.backends import detect_backends  # noqa: E402

ROOT = Path(r"D:\project\mipmoe")
OUT = ROOT / "benchmarks/results/backend_shootout.json"
LOG_DIR = Path(os.environ.get("MIPMOE_WORK_DIR", ".mipmoe_work"))
PORT = 8088
CTXS = [65536, 131072, 1048576]
NEEDLE = "PLATINUM-8842"
PROMPT = f"The special verification code is {NEEDLE}. Remember it. What is the code?"
MAX_TOK = 128


def wait_health(timeout_s: int) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=3).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def run_one(backend, ctx: int) -> dict:
    tag = f"shootout_{backend.name}_{ctx}"
    log = LOG_DIR / f"{tag}.log"
    try:
        cmd = backend.launch_command(MODEL, ctx, PORT)
    except (FileNotFoundError, RuntimeError) as exc:
        return {"backend": backend.name, "n_ctx": ctx, "supported": False, "error": str(exc)}

    t_load = time.perf_counter()
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    if not wait_health(300):
        proc.terminate()
        return {"backend": backend.name, "n_ctx": ctx, "supported": False, "error": "server not ready in 300 s"}
    load_s = time.perf_counter() - t_load

    vram_loaded, vram_total = nvidia()
    shared_loaded = shared_gpu_mib()
    mem0 = psutil.virtual_memory()
    swap0 = psutil.swap_memory()
    proc_info = psutil.Process(proc.pid) if psutil.pid_exists(proc.pid) else None
    cpu0 = proc_info.cpu_times() if proc_info else None

    t0 = time.perf_counter()
    r = httpx.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json={
        "model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOK, "temperature": 0.0}, timeout=3600)
    elapsed = time.perf_counter() - t0

    cpu1 = proc_info.cpu_times() if proc_info else None
    mem1 = psutil.virtual_memory()
    swap1 = psutil.swap_memory()
    vram_after, _ = nvidia()
    shared_after = shared_gpu_mib()
    usage = r.json().get("usage", {}) if r.status_code == 200 else {}
    text = ""
    if r.status_code == 200:
        msg = r.json()["choices"][0]["message"]
        text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")

    log_text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    evals = re.findall(r"eval time =\s*([\d.]+) ms /\s*(\d+) tokens \(\s*([\d.]+) ms per token,\s*([\d.]+) tokens per second", log_text)
    server_ms = float(evals[-1][2]) if evals else None
    server_tok_s = float(evals[-1][3]) if evals else None

    cpu_s = None
    if cpu0 and cpu1:
        cpu_s = (cpu1.user + cpu1.system) - (cpu0.user + cpu0.system)

    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    time.sleep(3)

    return {
        "backend": backend.name,
        "n_ctx": ctx,
        "supported": True,
        "load_s": round(load_s, 1),
        "server_eval_ms_per_tok": server_ms,
        "server_tok_s": server_tok_s,
        "client_tok_s": round(usage.get("completion_tokens", 0)/elapsed, 3) if usage else None,
        "completion_tokens": usage.get("completion_tokens"),
        "wall_s": round(elapsed, 1),
        "needle_recall": "PASS" if NEEDLE in text else "FAIL",
        "peak_vram_dedicated_mib": max(v for v in (vram_loaded, vram_after) if v is not None) if vram_loaded is not None else None,
        "vram_total_mib": vram_total,
        "shared_gpu_mib": max(v for v in (shared_loaded, shared_after) if v is not None) if shared_loaded is not None else None,
        "ram_available_mib_after": round(mem1.available/2**20),
        "pagefile_delta_mib": round((swap1.used - swap0.used)/2**20),
        "cpu_pct_of_wall": round(100.0*cpu_s/elapsed, 1) if cpu_s is not None else None,
        "gpu_processes_during": gpu_processes(),
    }


def main() -> int:
    rows = []
    for backend in detect_backends():
        if not backend.available():
            rows.append({"backend": backend.name, "supported": False, "error": backend.install_hint()})
            continue
        for ctx in CTXS:
            print(f"== {backend.name} n_ctx {ctx} ==", flush=True)
            row = run_one(backend, ctx)
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("supported", "server_tok_s", "client_tok_s",
                  "needle_recall", "peak_vram_dedicated_mib", "pagefile_delta_mib")}), flush=True)
            OUT.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
