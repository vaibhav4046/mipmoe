"""PolyStrata fast-coding matrix: 32K/64K/128K x {single, swarm4}, RUNS runs per row, medians.

Engine: tools/polystrata/build/strata-poly.exe behind its own serve/server.py, Q4_0 KV (--kv q4_0),
MTP draft block (the engine default; `--spec-type draft-mtp` is a llama-server flag, not an engine flag
here), warm `--expert-profile` (a copy of terminal/data/expert-profile-qwen4.txt, so the shipped file
is never rewritten), STRATA_RAM_KEEP_GIB=4, --parallel 4 for the swarm rows.

Every row records VRAM, Windows shared-GPU spill (NVIDIA adapter counter, growth over the idle baseline),
process-tree RSS, pagefile delta and the per-run values behind each median. The run refuses to start when
host RAM or the GPU is not free enough and writes a "blocked" artifact instead of unreliable numbers.

Writes benchmarks/results/polystrata_fast_coding_rerun.json always, and (only when every row finished with
RUNS runs) overwrites benchmarks/results/polystrata_fast_coding.json, keeping the single-sample file as
polystrata_fast_coding_single_sample.json.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mipmoe.daemon.probes import read_gpu, read_sample  # noqa: E402
from mipmoe.swarm import SwarmScheduler  # noqa: E402

RESULTS = ROOT / "benchmarks" / "results"
WORK = Path(os.environ.get("MIPMOE_WORK_DIR", ROOT / ".mipmoe_work"))
MODEL = ROOT / "tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
POLY = ROOT / "tools/polystrata"
SERVER = POLY / "terminal/serve/server.py"
PROFILE_SRC = POLY / "terminal/data/expert-profile-qwen4.txt"
URL = "http://127.0.0.1:8088"
CTXS = (32768, 65536, 131072)
SLOTS = 4
RAM_KEEP_GIB = 4
SOFT_FLOOR_MIB = 4608          # the engine sheds load below this much available RAM
RECOMMENDED_AVAIL_GIB = 11.5   # recommended free host RAM for fast coding
IDLE_GPU_MIB = 64
CODING = [
    "Write a Python function that returns the nth Fibonacci number.",
    "Write a Python function that reverses a linked list.",
    "Write a Python function that checks whether a string is a palindrome.",
    "Write a Python function that merges two sorted lists.",
]
DONE_RE = re.compile(r"\(([0-9.]+) tok/s\)")


def _json(path: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(URL + path, timeout=timeout) as r:
        return json.loads(r.read().decode())


def server_python() -> str:
    """A Python that has the PolyStrata server's requirements (jinja2 ...); MIPMOE_SERVER_PYTHON overrides."""
    override = os.environ.get("MIPMOE_SERVER_PYTHON")
    for cand in (override, sys.executable, shutil.which("python"), shutil.which("python3")):
        if cand and subprocess.run([cand, "-c", "import jinja2"], capture_output=True, check=False).returncode == 0:
            return cand
    raise RuntimeError("no Python with the PolyStrata server requirements (pip install -r "
                       "tools/polystrata/terminal/requirements.txt); set MIPMOE_SERVER_PYTHON")


def host_snapshot() -> dict:
    mem, swap = psutil.virtual_memory(), psutil.swap_memory()
    return {"ram_available_mib": round(mem.available / 2**20), "ram_total_mib": round(mem.total / 2**20),
            "pagefile_used_mib": round(swap.used / 2**20), "gpu_used_mib": read_gpu().vram_used_mib}


def gate(min_avail_mib: float) -> str | None:
    snap = host_snapshot()
    if snap["ram_available_mib"] < min_avail_mib:
        return (f"host RAM gated: {snap['ram_available_mib']} MiB available < {min_avail_mib:.0f} MiB "
                f"(engine soft floor {SOFT_FLOOR_MIB} MiB; recommended {RECOMMENDED_AVAIL_GIB} GiB)")
    if snap["gpu_used_mib"] is None or snap["gpu_used_mib"] > IDLE_GPU_MIB:
        return f"GPU not idle: memory.used={snap['gpu_used_mib']} MiB"
    return None


def write_config(ctx: int) -> Path:
    tok_src = Path(os.environ.get("MIPMOE_POLY_TOKENIZER", str(Path(os.environ.get("MIPMOE_WORK_DIR", ".mipmoe_work")) / "polystrata_tok" / "tokenizer")))
    tok = WORK / "polystrata_tok" / "tokenizer"
    if not tok.exists():
        if not tok_src.exists():
            raise FileNotFoundError(f"tokenizer dir not found: set MIPMOE_POLY_TOKENIZER ({tok_src})")
        shutil.copytree(tok_src, tok)
    profile = WORK / "polystrata_expert_profile_qwen4.txt"
    if not profile.exists():
        shutil.copyfile(PROFILE_SRC, profile)
    cfg = {"exe": str(POLY / "build/strata-poly.exe"), "cwd": str(POLY), "model_name": "qwen4-35b-a3b",
           "arch": "qwen4exp", "tokenizer": str(tok), "log": str(WORK / f"poly_engine_{ctx}.log"),
           "args": ["--model", str(MODEL), "--max-context", str(ctx), "--kv", "q4_0",
                    "--expert-profile", str(profile)],
           "parallel": SLOTS, "reasoning_effort": "none", "env": {"STRATA_RAM_KEEP_GIB": str(RAM_KEEP_GIB)}}
    path = WORK / f"poly_cfg_{ctx}.json"
    path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return path


def kill_tree(proc: subprocess.Popen) -> None:
    try:
        parent = psutil.Process(proc.pid)
        kids = parent.children(recursive=True)
    except psutil.Error:
        return
    for p in [parent, *kids]:
        try:
            p.terminate()
        except psutil.Error:
            pass
    psutil.wait_procs([parent, *kids], timeout=30)
    for p in [parent, *kids]:
        try:
            p.kill()
        except psutil.Error:
            pass


class Sampler(threading.Thread):
    """Peak dedicated VRAM, shared-GPU growth, process-tree RSS and pagefile growth while a run executes."""

    def __init__(self, pid: int, shared_base: float | None) -> None:
        super().__init__(daemon=True)
        self.pid, self.shared_base = pid, shared_base
        self.stop_flag = threading.Event()
        self.vram = 0.0
        self.shared = 0.0
        self.rss = 0
        self.page0 = psutil.swap_memory().used
        self.page = 0
        self.min_avail = psutil.virtual_memory().available

    def run(self) -> None:
        while not self.stop_flag.is_set():
            try:
                tree = [psutil.Process(self.pid), *psutil.Process(self.pid).children(recursive=True)]
                self.rss = max(self.rss, sum(p.memory_info().rss for p in tree if p.is_running()))
            except psutil.Error:
                pass
            self.page = max(self.page, psutil.swap_memory().used - self.page0)
            self.min_avail = min(self.min_avail, psutil.virtual_memory().available)
            sample = read_sample()      # about a second on Windows (GPU counters)
            if sample.gpu.vram_used_mib is not None:
                self.vram = max(self.vram, sample.gpu.vram_used_mib)
            if sample.shared_gpu_mib is not None and self.shared_base is not None:
                self.shared = max(self.shared, sample.shared_gpu_mib - self.shared_base)
            self.stop_flag.wait(0.2)


def one_run(pid: int, log: Path, mode: str, max_tokens: int, shared_base: float | None) -> dict:
    prompts = CODING[:1] if mode == "single" else CODING
    slots = 1 if mode == "single" else SLOTS
    offset = log.stat().st_size
    sampler = Sampler(pid, shared_base)
    sampler.start()
    t0 = time.monotonic()
    report = SwarmScheduler(backend_url=URL, max_tokens=max_tokens, slot_limit=slots).run(prompts)
    wall = time.monotonic() - t0
    sampler.stop_flag.set()
    sampler.join()
    seg = log.read_bytes()[offset:].decode("utf-8", "replace")
    rates = [float(m) for ln in seg.splitlines() if "[strata] done:" in ln for m in DONE_RE.findall(ln)]
    results = report["results"]
    tokens = sum(r.get("completion_tokens") or 0 for r in results)
    return {"server_tok_s": round(statistics.mean(rates), 2) if mode == "single" and rates else
            (round(sum(rates), 2) if rates else None),
            "server_note": "single: last request rate; swarm4: sum of per-request rates (overlapping requests)",
            "client_tok_s": round(tokens / wall, 2) if wall > 0 else None,
            "completion_tokens": tokens, "wall_s": round(wall, 2), "peak_vram_mib": sampler.vram,
            "shared_gpu_growth_mib": round(sampler.shared, 1), "peak_ram_mib": round(sampler.rss / 2**20),
            "pagefile_delta_mib": round(sampler.page / 2**20),
            "min_ram_available_mib": round(sampler.min_avail / 2**20),
            "errors": [r.get("error") for r in results if r.get("error")]}


def med(values: list) -> float | None:
    vals = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.median(vals), 2) if vals else None


def aggregate(ctx: int, mode: str, runs: list[dict], mtp_line: str | None) -> dict:
    row = {"n_ctx": ctx, "mode": mode, "n_runs": len(runs), "mtp": mtp_line}
    for key in ("server_tok_s", "client_tok_s", "peak_vram_mib", "shared_gpu_growth_mib", "peak_ram_mib",
                "pagefile_delta_mib", "min_ram_available_mib"):
        row[key] = med([r[key] for r in runs])
        row[key + "_runs"] = [r[key] for r in runs]
    row["errors"] = [e for r in runs for e in r["errors"]]
    return row


def run_ctx(ctx: int, runs: int, max_tokens: int) -> list[dict]:
    cfg = write_config(ctx)
    log = WORK / f"poly_server_{ctx}.log"
    shared_base = read_sample().shared_gpu_mib
    with open(log, "wb") as fh:
        proc = subprocess.Popen([server_python(), str(SERVER), "--engine", "strata", "--config", str(cfg),
                                 "--host", "127.0.0.1", "--port", "8088"], stdout=fh, stderr=subprocess.STDOUT,
                                cwd=str(POLY / "terminal"))
    try:
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited early (code {proc.returncode}); see {log.name}")
            try:
                if _json("/health").get("loaded"):
                    break
            except OSError:
                pass
            time.sleep(3)
        else:
            raise RuntimeError("model not loaded within 900 s")
        text = log.read_text(encoding="utf-8", errors="replace") + \
            (WORK / f"poly_engine_{ctx}.log").read_text(encoding="utf-8", errors="replace") \
            if (WORK / f"poly_engine_{ctx}.log").exists() else log.read_text(encoding="utf-8", errors="replace")
        mtp = next((ln.strip() for ln in text.splitlines() if "MTP window" in ln), None)
        rows = []
        for mode in ("single", "swarm4"):
            SwarmScheduler(backend_url=URL, max_tokens=max_tokens,
                           slot_limit=1 if mode == "single" else SLOTS).run(CODING[:1] if mode == "single" else CODING)
            rows.append(aggregate(ctx, mode, [one_run(proc.pid, log, mode, max_tokens, shared_base)
                                              for _ in range(runs)], mtp))
        return rows
    finally:
        kill_tree(proc)
        time.sleep(3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ctx", type=int, nargs="*", default=list(CTXS))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--min-avail-mib", type=float, default=SOFT_FLOOR_MIB)
    ap.add_argument("--write-config-only", action="store_true",
                    help="write the run configs to $MIPMOE_WORK_DIR (what `mipmoe serve --mode fast-coding` reads) and exit")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.write_config_only:
        for ctx in args.ctx:
            print(write_config(ctx))
        return 0
    out = RESULTS / "polystrata_fast_coding_rerun.json"
    doc = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"), "runs_per_row": args.runs,
           "max_tokens": args.max_tokens, "engine_args": f"--kv q4_0 --expert-profile (warm copy) --parallel {SLOTS}; "
           f"STRATA_RAM_KEEP_GIB={RAM_KEEP_GIB}; MTP draft block = engine default",
           "workload": "coding prompts (Fibonacci, linked list, palindrome, merge) for single and swarm4",
           "host_before": host_snapshot(), "variance_note": "run-to-run variance about +/-20%; medians shown, per-run values stored"}
    why = gate(args.min_avail_mib)
    if why:
        doc.update(status="blocked", reason=why, rows=[])
        out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"BLOCKED: {why}")
        return 0
    rows: list[dict] = []
    for ctx in args.ctx:
        try:
            rows += run_ctx(ctx, args.runs, args.max_tokens)
        except Exception as exc:  # record and stop; a partial matrix is still reported as partial
            doc.update(status="partial", error=f"ctx {ctx}: {type(exc).__name__}: {exc}", rows=rows)
            out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            print(f"PARTIAL: {exc}")
            return 0
    doc.update(status="measured", rows=rows, host_after=host_snapshot())
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    legacy = RESULTS / "polystrata_fast_coding.json"
    backup = RESULTS / "polystrata_fast_coding_single_sample.json"
    if legacy.exists() and not backup.exists():
        shutil.copyfile(legacy, backup)
    legacy.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
