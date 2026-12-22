"""Strata 0.2.37 (engine strata-q4-lite 0.1.89, CUDA 13) shootout on the Qwen4 UD-IQ2_XXS GGUF.

Same request protocol as benchmarks/polystrata_fast_coding_matrix.py (it is imported, not copied): the engine runs
behind the Strata terminal server (tools/strata/terminal/serve/server.py), coding prompts through SwarmScheduler,
server tok/s parsed from the "[strata] done:" log lines, Sampler for VRAM / shared-GPU growth / RSS / pagefile.
Adds: a prefill probe (the 4,742-token system prompt of benchmarks/persistent_prefix_bench.py, varied per run so
no prompt cache hit), per-run safety aborts (pagefile growth, available RAM < 1 GiB, GPU temp > 82 C) and a RAM gate.

Writes benchmarks/results/strata_0_2_37_shootout.json after every phase (partial results are kept).
Run:  uv run --no-project --with psutil --with httpx --with jinja2 --with pyyaml --with regex --with requests \
        --with numpy --with pillow --with zstandard --with tqdm python benchmarks/strata_0_2_37_shootout.py --ctx 32768
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import polystrata_fast_coding_matrix as pm  # noqa: E402

ROOT = pm.ROOT
WORK, URL, CODING = pm.WORK, pm.URL, pm.CODING
OUT = ROOT / "benchmarks/results/strata_0_2_37_shootout.json"
S = ROOT / "tools/strata_0.2.37"
ENGINE = S / "engine/strata.exe"
TRUNK = S / "cache/qwen4-trunk40.gguf"
PACK = S / "cache/pack"
MTP_RT = S / "cache/mtp-rt-blk40"
PROFILE = S / "cache/expert-profile-40x256.bin"
SHARD2 = ROOT / "tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
SERVER = ROOT / "tools/strata/terminal/serve/server.py"
MIN_AVAIL_MIB = 6656          # 6.5 GiB gate before every run
ABORT_AVAIL_MIB, ABORT_TEMP_C = 1024, 82
PREFIX_N = 180                # persistent_prefix_bench.py: 180 modules = 4,742 tokens on llama's tokenizer


class Abort(RuntimeError):
    pass


def gpu_temp() -> float | None:
    r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=False)
    try:
        return float(r.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return None


def gate() -> str | None:
    why = pm.gate(MIN_AVAIL_MIB)
    t = gpu_temp()
    return why or (f"GPU temp {t} C > {ABORT_TEMP_C}" if t is not None and t > ABORT_TEMP_C else None)


class Watchdog(threading.Thread):
    """Kills the engine tree and records the reason when a per-run safety limit is crossed."""

    def __init__(self, proc: subprocess.Popen) -> None:
        super().__init__(daemon=True)
        self.proc, self.stop_flag, self.reason = proc, threading.Event(), None
        self.page0 = psutil.swap_memory().used

    def run(self) -> None:
        while not self.stop_flag.wait(1.0):
            page = psutil.swap_memory().used - self.page0
            avail, t = psutil.virtual_memory().available / 2**20, gpu_temp()
            if page >= 2**20:
                self.reason = f"pagefile grew {page / 2**20:.0f} MiB"
            elif avail < ABORT_AVAIL_MIB:
                self.reason = f"available RAM {avail:.0f} MiB < {ABORT_AVAIL_MIB}"
            elif t is not None and t > ABORT_TEMP_C:
                self.reason = f"GPU temp {t} C > {ABORT_TEMP_C}"
            if self.reason:
                pm.kill_tree(self.proc)
                return


def write_config(ctx: int, kv: str) -> Path:
    tok = WORK / "polystrata_tok" / "tokenizer"       # the same Qwen4 tokenizer files the PolyStrata runs used
    cfg = {"exe": str(ENGINE), "cwd": str(S / "engine"), "model_name": "qwen4-35b-a3b", "arch": "qwen4exp",
           "tokenizer": str(tok), "log": str(WORK / f"strata37_engine_{ctx}.log"),
           "args": ["--pack", str(PACK), "--native", str(TRUNK), "--native-dense-gguf", str(TRUNK),
                    "--ple-gguf", str(SHARD2), "--expert-profile", str(PROFILE), "--expert-cache", "auto",
                    "--prefill", "auto", "--spec", "4", "--spec-min-p", "0.5", "--mtp", str(MTP_RT),
                    "--max-context", str(ctx), "--kv", kv],
           "parallel": pm.SLOTS, "reasoning_effort": "none", "env": {"STRATA_RAM_KEEP_GIB": str(pm.RAM_KEEP_GIB)}}
    path = WORK / f"strata37_cfg_{ctx}.json"
    path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return path


def prefill_run(pid: int, shared_base, run_idx: int) -> dict:
    """One cold 4.7K-token prompt (module numbers shifted per run so no checkpoint matches), max_tokens=1."""
    prefix = "\n".join(f"def module_{i + 1000 * run_idx}(x):\n    # cached repository file {i}\n    return x + {i}\n"
                       for i in range(PREFIX_N))
    sampler = pm.Sampler(pid, shared_base)
    sampler.start()
    t0 = time.monotonic()
    try:
        r = httpx.post(URL + "/v1/chat/completions", timeout=1800, json={
            "model": "local", "max_tokens": 1, "temperature": 0.0,
            "messages": [{"role": "system", "content": prefix}, {"role": "user", "content": "Acknowledge with OK."}]})
        r.raise_for_status()
        usage = r.json().get("usage", {})
    finally:
        wall = time.monotonic() - t0
        sampler.stop_flag.set()
        sampler.join()
    n = usage.get("prompt_tokens")
    return {"prompt_tokens": n, "wall_s": round(wall, 2), "prefill_tok_s": round(n / wall, 2) if n else None,
            "peak_vram_mib": sampler.vram, "shared_gpu_growth_mib": round(sampler.shared, 1),
            "peak_ram_mib": round(sampler.rss / 2**20), "pagefile_delta_mib": round(sampler.page / 2**20),
            "min_ram_available_mib": round(sampler.min_avail / 2**20), "errors": []}


def start_server(ctx: int, kv: str) -> tuple[subprocess.Popen, Path, float | None]:
    log = WORK / f"strata37_server_{ctx}.log"
    shared_base = pm.read_sample().shared_gpu_mib
    with open(log, "wb") as fh:
        proc = subprocess.Popen([pm.server_python(), str(SERVER), "--engine", "strata", "--config",
                                 str(write_config(ctx, kv)), "--host", "127.0.0.1", "--port", "8088"],
                                stdout=fh, stderr=subprocess.STDOUT, cwd=str(SERVER.parents[1]))
    deadline = time.monotonic() + 1500
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early (code {proc.returncode}); see {log.name}")
        try:
            if pm._json("/health").get("loaded"):
                return proc, log, shared_base
        except OSError:
            pass
        time.sleep(3)
    pm.kill_tree(proc)
    raise RuntimeError("model not loaded within 1500 s")


def guarded(proc, fn):
    wd = Watchdog(proc)
    wd.start()
    try:
        return fn()
    except Exception as exc:
        raise Abort(wd.reason or f"{type(exc).__name__}: {exc}") from exc
    finally:
        wd.stop_flag.set()
        if wd.reason:
            raise Abort(wd.reason)


def run_ctx(ctx: int, kv: str, runs: int, max_tokens: int, phases: list[str], doc: dict) -> None:
    why = gate()
    if why:
        doc["rows"].append({"n_ctx": ctx, "status": "blocked", "reason": why})
        raise Abort(why)
    t_start = time.monotonic()
    proc, log, shared_base = start_server(ctx, kv)
    load_s = round(time.monotonic() - t_start, 1)
    eng_log = WORK / f"strata37_engine_{ctx}.log"
    text = log.read_text("utf-8", "replace") + (eng_log.read_text("utf-8", "replace") if eng_log.exists() else "")
    doc["engine_log_head"] = {str(ctx): [ln.strip()[:240] for ln in text.splitlines() if any(
        k in ln.lower() for k in ("mtp", "expert cache", "slots", "vram", "dma", "pinned", "spill"))][:25]}
    try:
        for phase in phases:
            rows_before = len(doc["rows"])
            try:
                if phase == "prefill":
                    guarded(proc, lambda: prefill_run(proc.pid, shared_base, 99))        # warm / compile pass, discarded
                    per = []
                    for i in range(runs):
                        g = gate()
                        if g:
                            raise Abort(g)
                        per.append(guarded(proc, lambda i=i: prefill_run(proc.pid, shared_base, i)))
                    row = {"n_ctx": ctx, "mode": "prefill_4.7k_cold", "n_runs": len(per)}
                    for k in ("prefill_tok_s", "prompt_tokens", "wall_s", "peak_vram_mib", "shared_gpu_growth_mib",
                              "peak_ram_mib", "pagefile_delta_mib", "min_ram_available_mib"):
                        row[k] = pm.med([r[k] for r in per])
                        row[k + "_runs"] = [r[k] for r in per]
                else:
                    slots = 1 if phase == "single" else pm.SLOTS
                    prompts = CODING[:1] if phase == "single" else CODING
                    guarded(proc, lambda: pm.SwarmScheduler(backend_url=URL, max_tokens=max_tokens, slot_limit=slots).run(prompts))
                    per = []
                    for _ in range(runs):
                        g = gate()
                        if g:
                            raise Abort(g)
                        per.append(guarded(proc, lambda: pm.one_run(proc.pid, log, phase, max_tokens, shared_base)))
                    row = pm.aggregate(ctx, phase, per, None)
                row.update(load_s=load_s, kv=kv)
                doc["rows"].append(row)
            except Abort as exc:
                doc["rows"].append({"n_ctx": ctx, "mode": phase, "status": "aborted", "reason": str(exc),
                                    "completed_runs": len(doc["rows"]) - rows_before})
                OUT.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
                return
            OUT.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    finally:
        pm.kill_tree(proc)
        time.sleep(5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, nargs="+", default=[32768])
    ap.add_argument("--phases", nargs="+", default=["single", "swarm4", "prefill"])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--kv", default="q4_0")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {
        "versions": {"strata_release": "0.2.37", "engine": "strata-q4-lite 0.1.89 (windows-x86_64 cuda13, commit eeafb7efee3c)",
                     "server_script": "tools/strata terminal serve/server.py (local clone, engine 0.1.88 era)"},
        "model": "tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (+00002)", "rows": []}
    doc.setdefault("sessions", []).append({
        "at": datetime.datetime.now().isoformat(timespec="seconds"), "argv": ["benchmarks/strata_0_2_37_shootout.py", *sys.argv[1:]],
        "host_before": pm.host_snapshot(), "note": a.note})
    for ctx in a.ctx:
        try:
            run_ctx(ctx, a.kv, a.runs, a.max_tokens, a.phases, doc)
        except (Abort, RuntimeError) as exc:
            doc["sessions"][-1]["stopped"] = f"ctx {ctx}: {exc}"
            print(f"STOPPED: {exc}")
            break
    doc["sessions"][-1]["host_after"] = pm.host_snapshot()
    OUT.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(doc["rows"], indent=1)[-3000:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
