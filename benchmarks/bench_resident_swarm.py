"""Aggregate decode throughput of a fully VRAM-resident model with N batched streams (llama-server -np N).

Tests the estimate in docs/ROOFLINE_100TPS_PLAN.md section 5.4 (about 123 tok/s at 4 streams).
Swarm aggregate only: each stream is slower than a lone stream, so never quote these rows as single-stream speed.

Two rates per run, both client side:
  aggregate_tok_s  tokens from all streams / wall time from request start to last token (prefill included)
  decode_tok_s     tokens produced after every stream has started / that window (batch full, prefill excluded)

Writes benchmarks/results/resident_swarm.json. Run: python benchmarks/bench_resident_swarm.py --streams 1 4 8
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_reap_vram import LLAMA_SERVER, REAP_DIR, ROOT, TelemetryMonitor, make_env  # noqa: E402
from polystrata_fast_coding_matrix import CODING  # noqa: E402

sys.path.insert(0, str(ROOT))
from mipmoe.daemon.workingset import trim_working_set  # noqa: E402

OUT = ROOT / "benchmarks/results/resident_swarm.json"
WORK = ROOT / ".mipmoe_work"
PORT = 8097
URL = f"http://127.0.0.1:{PORT}"
MIN_AVAIL_MIB = 4096
QUALITY = {"REAP96-UD": "FAILS quality gate: PPL +23.29%, 1 of 3 coding cases (docs/RESEARCH_PLAN_1M_100TPS.md)"}


def launch(model: Path, streams: int, ctx: int, ubatch: int, extra: list[str], log: Path) -> subprocess.Popen:
    cmd = [os.environ.get("MIPMOE_LLAMA_BIN", str(LLAMA_SERVER)), "-m", str(model), "--host", "127.0.0.1", "--port", str(PORT),
           "-c", str(ctx * streams), "-np", str(streams), "-t", "8", "-ngl", "99", "-ncmoe", "0", "-fit", "off",
           "-fa", "on", "--load-mode", "mmap", "--lazy-mode", "on",
           "-ot", "per_layer_token_embd=CPU,token_embd=CPU", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
           "-b", "1024", "-ub", str(ubatch), "--jinja", "--spec-type", "none", *extra]
    with open(log, "wb") as fh:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=make_env(), stdout=fh, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited {proc.returncode}: {log.read_text('utf-8', 'replace')[-600:]}")
        try:
            if httpx.get(URL + "/health", timeout=2).status_code == 200:
                if os.environ.get("MIPMOE_BENCH_TRIM") == "1":             # A/B switch for the working-set trim
                    before = psutil.virtual_memory().available
                    ok = trim_working_set(proc.pid)
                    print(f"trim ok={ok}: available {before / 2**30:.2f} -> {psutil.virtual_memory().available / 2**30:.2f} GiB")
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    proc.kill()
    raise RuntimeError("server not healthy in 180 s")


def one_stream(prompt: str, max_tokens: int, stamps: list[float], errors: list[str], texts: list[str]) -> None:
    body = {"prompt": prompt, "n_predict": max_tokens, "temperature": 0.0, "stream": True, "ignore_eos": True,
            "cache_prompt": False, "return_tokens": True}
    out = []
    try:
        with httpx.stream("POST", URL + "/completion", json=body, timeout=300) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                ev = json.loads(line[6:])
                if ev.get("stop"):
                    if ev.get("tokens_predicted") != len(stamps):
                        errors.append(f"client saw {len(stamps)} tokens, server predicted {ev.get('tokens_predicted')}")
                elif ev.get("tokens"):
                    stamps.extend([time.perf_counter()] * len(ev["tokens"]))
                    out.append(ev.get("content", ""))
        texts.append("".join(out))
    except (httpx.HTTPError, ValueError) as exc:
        errors.append(f"{type(exc).__name__}: {exc}")


def one_run(streams: int, max_tokens: int) -> dict:
    stamps: list[list[float]] = [[] for _ in range(streams)]
    errors: list[str] = []
    texts: list[str] = []
    threads = [threading.Thread(target=one_stream, args=(
        f"Task {i}: {CODING[i % len(CODING)]}\n", max_tokens, stamps[i], errors, texts)) for i in range(streams)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors or not all(stamps):
        return {"errors": errors or ["a stream produced no tokens"]}
    full, end = max(s[0] for s in stamps), min(s[-1] for s in stamps)   # window where every stream is decoding
    total = sum(map(len, stamps))
    decode = sum(1 for s in stamps for x in s if full < x <= end) / (end - full)
    return {"tokens": total, "aggregate_tok_s": round(total / (max(s[-1] for s in stamps) - t0), 2),
            "decode_tok_s": round(decode, 2), "per_stream_tok_s": round(decode / streams, 2),
            "sample": texts[0][:160], "errors": []}


def bench(model: Path, streams: int, a: argparse.Namespace) -> dict:
    row = {"model": model.name, "streams": streams, "ctx_per_stream": a.ctx, "ubatch": a.ubatch, "extra": a.extra,
           "metric": "single_stream" if streams == 1 else "swarm_aggregate",
           "quality": next((v for k, v in QUALITY.items() if k in model.name), "not evaluated")}
    avail = psutil.virtual_memory().available / 2**20
    if avail < MIN_AVAIL_MIB:
        return row | {"status": "blocked", "reason": f"available RAM {avail:.0f} MiB < {MIN_AVAIL_MIB}"}
    page0, mon = psutil.swap_memory().used, TelemetryMonitor()
    mon.start()
    proc = None
    try:
        proc = launch(model, streams, a.ctx, a.ubatch, a.extra, WORK / f"resident_swarm_np{streams}.log")
        one_run(streams, 16)                                               # warm-up, discarded
        runs = [one_run(streams, a.max_tokens) for _ in range(a.runs)]
    except RuntimeError as exc:
        return row | {"status": "failed", "reason": str(exc)[:600]}
    finally:
        page = (psutil.swap_memory().used - page0) / 2**20
        tele = mon.stop()
        if proc:
            proc.kill()
            proc.wait(10)
    good = [r for r in runs if not r["errors"]]
    row |= {"status": "ok" if len(good) == a.runs else "partial", "runs": runs, "pagefile_delta_mib": round(page, 1), "telemetry": tele}
    for k in ("aggregate_tok_s", "decode_tok_s", "per_stream_tok_s"):
        row[k + "_median"] = statistics.median(r[k] for r in good) if good else None
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=REAP_DIR / "Qwen4-35B-A3B-REAP96-UD-IQ2_XXS-00001-of-00002.gguf")
    ap.add_argument("--streams", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--ctx", type=int, default=4096, help="context per stream")
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra llama-server flags (last)")
    a = ap.parse_args()
    WORK.mkdir(exist_ok=True)
    doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {"rows": []}
    for n in a.streams:
        row = bench(a.model, n, a) | {"at": datetime.datetime.now().isoformat(timespec="seconds")}
        doc["rows"].append(row)
        OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        t = row.get("telemetry", {})
        print(n, row["status"], row.get("reason", ""), "agg", row.get("aggregate_tok_s_median"), "decode", row.get("decode_tok_s_median"),
              "per-stream", row.get("per_stream_tok_s_median"), "| vram", t.get("peak_dedicated_vram_mib"), "spill",
              t.get("shared_gpu_memory_growth_mb"), "min_ram_gb", t.get("min_ram_avail_gb"), "page", row.get("pagefile_delta_mib"),
              [r["errors"] for r in row.get("runs", []) if r["errors"]][:1], flush=True)
        time.sleep(3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
