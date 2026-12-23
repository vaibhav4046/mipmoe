"""Speed of a small model that fits in VRAM: one stream, then several at once, on coding prompts it has not seen.

    python -m benchmarks.bench_workers --label neohorse --streams 1 4 --ctx 16384 --model <gguf> [--extra llama-server flags]

One row per stream count: each stream's own decode speed, and all tokens divided by the wall time. Thinking is off.
Writes benchmarks/results/workers.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures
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
OUT = ROOT / "benchmarks/results/workers.json"
ENGINE = ROOT / "tools/llama_src/build/bin/llama-server.exe"
URL = "http://127.0.0.1:8092"
PROMPTS = [f"Write a complete Python module that implements {what}, with type hints, docstrings and edge cases handled. Then write pytest tests for it." for what in (
    "an LRU cache", "a Markdown table parser", "Roman numeral conversion", "interval merging", "a token bucket rate limiter", "a trie with prefix search", "a CSV to JSON converter",
    "a priority queue with updates", "date arithmetic in months", "a glob matcher", "a retry helper with backoff", "a text wrapper", "a matrix class", "a binary search tree",
    "an INI file parser", "a ring buffer", "a topological sort", "a bank account ledger", "a word counter", "a URL router")]


def ask(prompt: str, tokens: int) -> dict:
    r = httpx.post(URL + "/v1/chat/completions", timeout=600, json={"messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": 0,
                                                                    "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    t = r.json()["timings"]
    return {"tokens": t["predicted_n"], "tok_s": round(t["predicted_per_second"], 1), "drafted": t.get("draft_n", 0), "accepted": t.get("draft_n_accepted", 0)}


def memory() -> tuple[int, float]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return int(out.split()[0]), round(psutil.virtual_memory().available / 2**30, 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--streams", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--ctx", type=int, default=16384, help="window of each stream")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    a = ap.parse_args()
    slots = max(a.streams)
    cmd = [str(ENGINE), "-m", str(a.model), "--host", "127.0.0.1", "--port", "8092", "-c", str(a.ctx * slots), "-np", str(slots), "-ngl", "99", "-fa", "on", "-t", "4", "-fit", "off",
           "-b", "1024", "-ub", "512", "-ctk", "q8_0", "-ctv", "q8_0", "-cram", "0", "--jinja", *a.extra]
    swap = psutil.swap_memory().used
    log = ROOT / ".apex_work/bench_workers.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("wb") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=fh)
    try:
        for _ in range(240):
            if proc.poll() is not None:
                print(a.label, "engine exited:", log.read_text("utf-8", "replace")[-700:])
                return 1
            try:
                if httpx.get(URL + "/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        ask("Say hello.", 16)
        queue = iter(PROMPTS * 9)
        for n in a.streams:
            runs = []
            for _ in range(a.runs):
                prompts = [next(queue) for _ in range(n)]
                start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(n) as pool:
                    got = list(pool.map(lambda p: ask(p, a.tokens), prompts))
                wall = time.perf_counter() - start
                runs.append({"streams": got, "aggregate_tok_s": round(sum(g["tokens"] for g in got) / wall, 1)})
            vram, ram = memory()
            each = [g["tok_s"] for r in runs for g in r["streams"]]
            row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "label": a.label, "model": a.model.name, "metric": "single_stream" if n == 1 else "swarm_aggregate", "streams": n, "ctx_each": a.ctx,
                   "flags": a.extra, "stream_tok_s_median": statistics.median(each), "aggregate_tok_s_median": statistics.median(r["aggregate_tok_s"] for r in runs), "runs": runs,
                   "vram_mib": vram, "free_ram_gib": ram, "pagefile_delta_mib": round((psutil.swap_memory().used - swap) / 2**20)}
            doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {"rows": []}
            doc["rows"].append(row)
            OUT.write_text(json.dumps(doc, indent=1) + "\n", "utf-8", newline="\n")
            drafted, accepted = sum(g["drafted"] for r in runs for g in r["streams"]), sum(g["accepted"] for r in runs for g in r["streams"])
            print(f"{a.label} | {n} streams | each {row['stream_tok_s_median']} tok/s | together {row['aggregate_tok_s_median']} tok/s | {[r['aggregate_tok_s'] for r in runs]} | accepted {accepted}/{drafted} | VRAM {vram} | free RAM {ram}", flush=True)
    finally:
        proc.kill()
        proc.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
