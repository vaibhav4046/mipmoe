"""Single-stream decode of NEW text (code and prose that is not in the prompt), with and without a DFlash2 drafter.

The file-edit benchmark (bench_resident_code_edit.py) measures output that repeats the prompt. This one does not, so
n-gram drafting has little to copy and the row shows what a neural drafter adds.

Greedy decoding, thinking off. With an exact verifier the text should match the no-drafter run of the same model;
`same_text_as` compares them, because batched GPU arithmetic can still flip a near-tie token.
Speeds are the server's own decode timing. One run is all prompts once after a discarded warm-up.
Writes benchmarks/results/new_text_drafter.json.
Run: uv run --no-project --with psutil --with httpx python benchmarks/bench_new_text_drafter.py --label plain --extra -ncmoe 8
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
import sys
from pathlib import Path

import httpx
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_reap_vram import REAP_DIR, ROOT, TelemetryMonitor  # noqa: E402
from bench_resident_swarm import URL, WORK, launch  # noqa: E402

from apex_harness.daemon.workingset import settle_experts  # noqa: E402

OUT = ROOT / "benchmarks/results/new_text_drafter.json"
PROMPTS = {
    "code_lru": "Write a Python class LRUCache with get and put in O(1), then a short usage example.",
    "code_csv": "Write a Python function that reads a CSV of orders (id, customer, amount) and returns the top 5 customers by total amount.",
    "prose_tcp": "Explain to a new engineer how TCP congestion control reacts to packet loss.",
    "math": "A tank fills at 12 litres per minute and drains at 5 litres per minute. It holds 350 litres and starts with 70. When is it full? Show the steps.",
}

# Different questions of the same kinds. Warming up on PROMPTS itself would let ngram-mod copy its earlier answers and
# would load exactly the expert pages the measured prompts need.
WARM_PROMPTS = {
    "code_heap": "Write a Python class MinHeap with push and pop, then a short usage example.",
    "code_log": "Write a Python function that reads a web server log and returns the 10 most common client addresses.",
    "prose_dns": "Explain to a new engineer how a DNS lookup works, from the browser to the authoritative server.",
    "math": "A train leaves at 09:10 and averages 84 km/h. A second train leaves the same station at 09:40 at 112 km/h. When does it catch up? Show the steps.",
}


def ask(prompt: str, max_tokens: int) -> dict:
    r = httpx.post(URL + "/v1/chat/completions", timeout=300, json={
        "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "max_tokens": max_tokens,
        "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    d = r.json()
    t = d["timings"]
    drafted, accepted = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
    passes = t["predicted_n"] - accepted
    return {"tokens": t["predicted_n"], "decode_tok_s": round(t["predicted_per_second"], 2), "drafted": drafted, "accepted": accepted,
            "tokens_per_pass": round(t["predicted_n"] / passes, 2), "ms_per_pass": round(t["predicted_ms"] / passes, 1),
            "text": d["choices"][0]["message"].get("content") or ""}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=REAP_DIR / "Qwen4-35B-A3B-REAP128-UD-IQ2_XXS-00001-of-00002.gguf")
    ap.add_argument("--label", required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--ubatch", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--warm", action="store_true", help="ask WARM_PROMPTS first, so experts streamed from disk are in the page cache")
    ap.add_argument("--settle", action="store_true", help="drop the engine's stale pages and read the CPU experts first, as serve --mode resident-* does")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra llama-server flags (last)")
    a = ap.parse_args()
    WORK.mkdir(exist_ok=True)
    doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {"rows": []}
    page0, mon, proc, error = psutil.swap_memory().used, TelemetryMonitor(), None, None
    runs: dict[str, dict] = {}
    cold: dict[str, float] = {}                                            # expert pages still coming from disk
    mon.start()
    try:
        proc = launch(a.model, 1, a.ctx, a.ubatch, a.extra, WORK / "new_text_drafter.log")
        if a.settle:
            settle_experts(proc.pid, a.model, int(a.extra[a.extra.index("-ncmoe") + 1]))
        ask(PROMPTS["prose_tcp"], 48)                                      # warm-up, discarded
        if a.warm:
            cold = {k: ask(p, a.max_tokens)["decode_tok_s"] for k, p in WARM_PROMPTS.items()}
        runs = {k: ask(p, a.max_tokens) for k, p in PROMPTS.items()}
    except (RuntimeError, httpx.HTTPError) as exc:
        error = f"{type(exc).__name__}: {exc}"[:600]
    finally:
        page = (psutil.swap_memory().used - page0) / 2**20
        tele = mon.stop()
        if proc:
            proc.kill()
            proc.wait(10)
    base = next((r for r in doc["rows"] if r["model"] == a.model.name and r.get("max_tokens", 256) == a.max_tokens and not r["error"] and not any(x["drafted"] for x in r["runs"].values())), None)
    row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "label": a.label, "model": a.model.name, "metric": "single_stream",
           "speculative": any(r["drafted"] for r in runs.values()), "ctx": a.ctx, "ubatch": a.ubatch, "flags": a.extra,
           "engine_bin": "APEX_LLAMA_BIN override" if "APEX_LLAMA_BIN" in os.environ else "tools/llama (prebuilt)", "error": error,
           "max_tokens": a.max_tokens, "warm": "other prompts" if a.warm else None, "settled": a.settle, "cold_decode_tok_s": cold,
           "decode_tok_s_median": statistics.median(r["decode_tok_s"] for r in runs.values()) if runs else None,
           "tokens_per_pass_median": statistics.median(r["tokens_per_pass"] for r in runs.values()) if runs else None,
           "ms_per_pass_median": statistics.median(r["ms_per_pass"] for r in runs.values()) if runs else None,
           "same_text_as": {"label": base["label"], "at": base["at"], "same": sum(runs[k]["text"] == base["runs"][k]["text"] for k in runs), "of": len(runs)} if base and runs else None,
           "runs": runs, "pagefile_delta_mib": round(page, 1), "telemetry": tele}
    doc["rows"].append(row)
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(a.label, error or "", row["decode_tok_s_median"], "tok/s | per pass", row["tokens_per_pass_median"], "tok", row["ms_per_pass_median"], "ms |",
          {k: r["decode_tok_s"] for k, r in runs.items()}, "cold", round(statistics.median(cold.values()), 1) if cold else None, "| same", (row["same_text_as"] or {}).get("same"), "| vram", tele["peak_dedicated_vram_mib"],
          "spill", tele["shared_gpu_memory_growth_mb"], "min_ram_gb", tele["min_ram_avail_gb"], "page", row["pagefile_delta_mib"], flush=True)
    return 1 if error else 0


if __name__ == "__main__":
    sys.exit(main())
