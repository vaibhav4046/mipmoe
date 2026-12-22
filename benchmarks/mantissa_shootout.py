"""Mantissa side of the backend shootout: needle test at long contexts.

Starts Mantissa's own server (tools/mantissa/serve/server.py, the engine in --serve
mode) on the local pack for each n_ctx, sends the needle prompt, and records the
server-reported tok/s (GET /metrics), the client tok/s, needle recall, peak VRAM
(nvidia-smi) and RAM (psutil) - the same fields as backend_shootout.py's rows.

    python benchmarks/mantissa_shootout.py                 # 65536, 131072, 1048576
    python benchmarks/mantissa_shootout.py --ctx 65536     # one context

The rows go under a "mantissa" key of benchmarks/results/backend_shootout.json;
the existing rows are kept as they are.  The GGUF shards are only read.
"""
from __future__ import annotations
import os

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_root_cause import MODEL, nvidia, gpu_processes, shared_gpu_mib  # noqa: E402

ROOT = Path(r"D:\project\mipmoe")
MANT = ROOT / "tools/mantissa"
EXE = MANT / "tools" / "build" / "mantissa.exe"
# the launcher keeps the engine in tools/mantissa/build; accept either place
EXE = MANT / "build" / "mantissa.exe" if (MANT / "build" / "mantissa.exe").exists() else EXE
PACK = Path(os.environ.get("MIPMOE_WORK_DIR", ".mipmoe_work")) / "mantissa_pack"
SHARD1 = Path(MODEL)
SHARD2 = SHARD1.with_name(SHARD1.name.replace("-00001-of-00002", "-00002-of-00002"))
OUT = ROOT / "benchmarks/results/backend_shootout.json"
WORK = Path(os.environ.get("MIPMOE_WORK_DIR", ".mipmoe_work")) / "mantissa_bench"
PORT = 8088
CTXS = [65536, 131072, 1048576]
NEEDLE = "PLATINUM-8842"
PROMPT = f"The special verification code is {NEEDLE}. Remember it. What is the code?"
MAX_TOK = 32


def engine_args(ctx: int) -> list[str]:
    """The setup's own Qwen4 flags (mantissa.py write_config_qwen) for this pack and card, at n_ctx."""
    args = ["--pack", str(PACK), "--native", str(SHARD1), "--ple-gguf", str(SHARD2),
            "--spec", "2", "--prefill", "auto", "--expert-cache", "auto",
            "--max-context", str(ctx), "--kv", "q4_0",
            "--ple-io", "direct", "--ple-inflight", "256",
            "--experts-from-gguf", "auto", "--adapt-every", "1", "--adapt-swaps", "24",
            "--cuda-loading", "lazy", "--vram-reserve-mib", "900"]
    if (PACK / "mtp" / "dense.txt").exists():
        args += ["--mtp", str(PACK / "mtp")]
    if (PACK / "expert-profile.bin").exists():
        args += ["--expert-profile", str(PACK / "expert-profile.bin")]
    # the KV placement qwen4_kv_window chooses for 6 GB of VRAM, in Q4_0
    kv_bytes = 10 * (2 * 2 * 256 // 32 * 18 + 128)      # mantissa_quants.QWEN4_KV_Q4_BYTES
    vram = 6.0
    if ctx * kv_bytes <= 0.12 * vram * 2**30:
        args += ["--kv-streaming", "off"]               # all of it in VRAM
    else:
        cells = int(0.03 * vram * 2**30 / (10 * (2 * 2 * 256 + 2 * 2 * 256 // 64 * 2 + 128))) // 4096 * 4096
        args += ["--kv-resident", str(max(cells, 4096))]
    return args


def write_config(ctx: int, thinking: bool = False) -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    cfg = {
        "exe": str(EXE), "args": engine_args(ctx), "cwd": str(MANT),
        "tokenizer": str(PACK / "tokenizer"), "model_name": "qwen4-35b-a3b",
        "gpu": [0], "port": PORT,
        "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 1},
        # Qwen4's template only accepts xhigh / medium / low while thinking is on (off is a render error)
        "reasoning_effort": "xhigh" if thinking else "off",
        "installer": {"family": "qwen", "quant": "UD-IQ2_XXS", "qwen_quant": "qwen4-35b"},
        "log": str(WORK / f"engine_{ctx}.log"),
    }
    p = WORK / f"mantissa-{ctx}.json"
    p.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return p


def wait_health(timeout_s: int, proc: subprocess.Popen | None = None) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            return False                                # the server (and its engine) exited: no point waiting
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=3).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


class Sampler(threading.Thread):
    """nvidia-smi's used VRAM and psutil's available RAM, every 0.5 s, while it runs."""

    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.pid = pid
        self.stop = threading.Event()
        self.vram = []
        self.ram_avail = []
        self.rss = []

    def run(self) -> None:
        proc = psutil.Process(self.pid)
        while not self.stop.is_set():
            try:
                used, _ = nvidia()
                if used is not None:
                    self.vram.append(used)
                self.ram_avail.append(psutil.virtual_memory().available)
                rss = proc.memory_info().rss
                for c in proc.children(recursive=True):
                    try:
                        rss += c.memory_info().rss
                    except psutil.Error:
                        pass
                self.rss.append(rss)
            except psutil.Error:
                pass
            self.stop.wait(0.5)

    def peak_vram(self):
        return max(self.vram) if self.vram else None

    def min_ram_avail(self):
        return min(self.ram_avail) if self.ram_avail else None

    def peak_rss(self):
        return max(self.rss) if self.rss else None


def kill_tree(proc: subprocess.Popen) -> None:
    """Stop the server and the engine it started (the server's stdin pipe closes: the engine quits)."""
    try:
        children = psutil.Process(proc.pid).children(recursive=True)
    except psutil.Error:
        children = []
    proc.terminate()
    try:
        proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        proc.kill()
    time.sleep(2)
    for c in children:                              # anything left after the server ended
        try:
            if c.is_running() and c.name().lower().startswith("mantissa"):
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(c.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except psutil.Error:
            pass


def run_one(ctx: int, thinking: bool = False) -> dict:
    cfg = write_config(ctx, thinking)
    log = WORK / f"server_{ctx}{'_thinking' if thinking else ''}.log"
    cmd = [sys.executable, str(MANT / "serve" / "server.py"), "--engine", "mantissa",
           "--config", str(cfg), "--port", str(PORT)]
    t_load = time.perf_counter()
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(MANT))
    if not wait_health(900, proc):
        alive = proc.poll() is None
        kill_tree(proc)

        def tail(p: Path, n: int = 8) -> str:
            try:
                lines = [ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            except OSError:
                return ""
            return " | ".join(lines[-n:])

        err = ("server not ready in 900 s" if alive else "server exited before it was ready")
        for part in (tail(log, 6), tail(WORK / f"engine_{ctx}.log", 6)):
            if part:
                err += ": " + part
        return {"backend": "mantissa", "n_ctx": ctx, "supported": False, "error": err}
    load_s = time.perf_counter() - t_load

    vram_loaded, vram_total = nvidia()
    shared_loaded = shared_gpu_mib()
    swap0 = psutil.swap_memory()
    sampler = Sampler(proc.pid)
    sampler.start()

    t0 = time.perf_counter()
    status, body, text = None, {}, ""
    # the template's thinking block: on (its own  thinking opener, xhigh by default) or closed at once
    ctk = {"enable_thinking": True, "reasoning_effort": "xhigh"} if thinking \
        else {"enable_thinking": False, "reasoning_effort": "off"}
    try:
        r = httpx.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json={
            "model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": MAX_TOK, "temperature": 0.0,
            "chat_template_kwargs": ctk},
            timeout=3600)
        elapsed = time.perf_counter() - t0
        status = r.status_code
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        msg = (body.get("choices") or [{}])[0].get("message") or {}
        text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    except Exception as exc:  # noqa: BLE001
        elapsed = time.perf_counter() - t0
        status, text = "error", str(exc)

    sampler.stop.set()
    sampler.join(timeout=5)
    swap1 = psutil.swap_memory()
    mem1 = psutil.virtual_memory()
    vram_after, _ = nvidia()
    shared_after = shared_gpu_mib()
    metrics = {}
    try:
        metrics = httpx.get(f"http://127.0.0.1:{PORT}/metrics?hw=0", timeout=30).json()
    except Exception:  # noqa: BLE001
        pass
    last = (metrics.get("requests") or [{}])[0] if metrics.get("requests") else {}
    usage = body.get("usage") or {}
    finish = (body.get("choices") or [{}])[0].get("finish_reason")
    kill_tree(proc)

    peak_vram = max(v for v in (sampler.peak_vram(), vram_loaded, vram_after) if v is not None) \
        if any(v is not None for v in (sampler.peak_vram(), vram_loaded, vram_after)) else None
    return {
        "backend": "mantissa",
        "n_ctx": ctx,
        "supported": status == 200,
        "load_s": round(load_s, 1),
        "server_eval_ms_per_tok": round(1000.0 / last["decode_tok_s"], 2) if last.get("decode_tok_s") else None,
        "server_tok_s": last.get("decode_tok_s"),
        "client_tok_s": round(usage.get("completion_tokens", 0) / elapsed, 3) if usage and elapsed else None,
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": finish,
        "wall_s": round(elapsed, 1),
        "needle_recall": "PASS" if NEEDLE in text else "FAIL",
        "answer": text[:200],
        "prefill_tok_s": last.get("prefill_tok_s"),
        "prompt_tokens": last.get("prompt_tokens"),
        "prompt_ms": last.get("prompt_ms"),
        "decode_ms": last.get("decode_ms"),
        "peak_vram_dedicated_mib": peak_vram,
        "vram_total_mib": vram_total,
        "shared_gpu_mib": max(v for v in (shared_loaded, shared_after) if v is not None)
        if any(v is not None for v in (shared_loaded, shared_after)) else None,
        "ram_available_mib_after": round(mem1.available / 2**20),
        "min_ram_available_mib": round(sampler.min_ram_avail() / 2**20) if sampler.min_ram_avail() else None,
        "peak_process_rss_mib": round(sampler.peak_rss() / 2**20) if sampler.peak_rss() else None,
        "pagefile_delta_mib": round((swap1.used - swap0.used) / 2**20),
        "gpu_processes_during": gpu_processes(),
        "http_status": status,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, action="append", help="a context to run (default: 65536, 131072, 1048576)")
    ap.add_argument("--thinking", action="store_true",
                    help="send the needle with the template's thinking on (enable_thinking=true, reasoning_effort=xhigh)")
    ap.add_argument("--key", help='JSON key to record the rows under (default: "mantissa", "mantissa_thinking" with --thinking)')
    a = ap.parse_args()
    ctxs = a.ctx or CTXS
    key = a.key or ("mantissa_thinking" if a.thinking else "mantissa")
    doc = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    doc.setdefault(key, [])
    for ctx in ctxs:
        print(f"== mantissa n_ctx {ctx}{' (thinking on)' if a.thinking else ''} ==", flush=True)
        row = run_one(ctx, a.thinking)
        doc[key] = [r for r in doc[key] if r.get("n_ctx") != ctx] + [row]
        doc[key].sort(key=lambda r: r.get("n_ctx") or 0)
        OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(json.dumps({k: row.get(k) for k in ("supported", "server_tok_s", "client_tok_s", "needle_recall",
                                                 "peak_vram_dedicated_mib", "min_ram_available_mib", "error")}),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
