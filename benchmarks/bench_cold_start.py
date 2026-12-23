"""Time to the first answer after a cold start of `serve --mode resident-full`, for each way of preparing host RAM.

llama-server maps the whole GGUF. After loading, the pages of tensors that went to VRAM stay in its working set and
crowd out the experts that stay in host RAM, so the first prompt reads those experts from disk. Once the engine is
healthy, `trim` drops those pages, `read` reads the CPU experts in file order, `trim+read` does both (what `serve` does),
and `none` does nothing. Before each run two other weight files are read end to end, so the file cache holds nothing of
this model.

    uv run --no-project --with httpx --with psutil python benchmarks/bench_cold_start.py --runs trim+read none read
"""
from __future__ import annotations

import argparse
import datetime
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apex_harness import cli  # noqa: E402
from apex_harness.backends import LlamaBackend  # noqa: E402
from apex_harness.daemon import profiles  # noqa: E402
from apex_harness.daemon.workingset import read_cpu_experts, trim_working_set  # noqa: E402
from apex_harness.tokenomics.system import shared_gpu_spill_mib  # noqa: E402

OUT = ROOT / "benchmarks/results/cold_start.json"
LOG = ROOT / ".apex_work/cold_start_engine.log"
REAP = ROOT / "tools/models/reap"
EVICT = ("Qwen4-35B-A3B-REAP96-DenseCompact-00002-of-00002.gguf", "Qwen4-35B-A3B-REAP128-UD-IQ2_XXS-00002-of-00002.gguf")
COMPILERS = ("rustc.exe", "cargo.exe", "cl.exe", "link.exe")
MODES = ("trim+read", "none", "read", "trim")
PORT = 8098
URL = f"http://127.0.0.1:{PORT}"


def fill_file_cache() -> None:
    for name in EVICT:
        with (REAP / name).open("rb", buffering=0) as f:
            while f.read(8 << 20):
                pass


def gpu_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    return int(out.stdout.split()[0])


def wait_healthy(proc: subprocess.Popen, timeout_s: float = 240) -> None:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"engine exited with code {proc.returncode}; see {LOG.name}")
        try:
            if httpx.get(URL + "/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError("engine did not become healthy")


def run(mode: str, prompt: str) -> dict:
    fill_file_cache()
    prof = profiles.get("resident-full")
    cmd = LlamaBackend().serve_command(str(cli.DEFAULT_MODEL), prof.ctx, PORT, slots=1, **cli._profile_opts(prof))
    swap = psutil.swap_memory().used
    with LOG.open("w") as log:
        t0 = time.perf_counter()
        proc = subprocess.Popen(list(cmd), env=cmd.full_env(), stdout=log, stderr=log)   # not through serve: it trims
        try:
            wait_healthy(proc)
            load_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            if "trim" in mode and not trim_working_set(proc.pid):
                raise RuntimeError("the trim failed")
            if "read" in mode:
                read_cpu_experts(Path(cli.DEFAULT_MODEL), prof.resident_cpu_moe_layers)
            prepare_s = time.perf_counter() - t1
            r = httpx.post(URL + "/v1/chat/completions", timeout=600, json={
                "messages": [{"role": "user", "content": prompt}], "max_tokens": 32, "temperature": 0})
            r.raise_for_status()
            wall, t = time.perf_counter() - t1, r.json()["timings"]   # wall includes the preparation
            return {"mode": mode, "load_s": round(load_s, 1), "prepare_s": round(prepare_s, 1), "first_answer_s": round(wall, 1), "prompt_tokens": t["prompt_n"],
                    "prompt_tok_s": round(t["prompt_per_second"], 1), "decode_tok_s": round(t["predicted_per_second"], 1),
                    "vram_mib": gpu_mib(), "shared_gpu_mib": shared_gpu_spill_mib(), "free_ram_gib": round(psutil.virtual_memory().available / 2**30, 2),
                    "pagefile_delta_mib": round((psutil.swap_memory().used - swap) / 2**20),
                    "compilers_running": sum(p.info["name"] in COMPILERS for p in psutil.process_iter(["name"]))}
        finally:
            proc.kill()
            proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", choices=MODES, default=list(MODES) * 3)
    a = ap.parse_args()
    prompt = (ROOT / "docs/INVENTION_REPORT.md").read_text("utf-8")[:3800] + "\n\nSummarise the text above in one sentence."
    doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {"rows": []}
    for mode in a.runs:
        row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), **run(mode, prompt)}
        doc["rows"].append(row)
        doc["median"] = {m: {k: statistics.median(r[k] for r in rows) for k in ("first_answer_s", "prompt_tok_s", "decode_tok_s")} | {"runs": len(rows)}
                         for m in MODES if (rows := [r for r in doc["rows"] if r["mode"] == m])}
        OUT.write_text(json.dumps(doc, indent=1) + "\n", "utf-8", newline="\n")
        print(row, flush=True)
    print(doc["median"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
