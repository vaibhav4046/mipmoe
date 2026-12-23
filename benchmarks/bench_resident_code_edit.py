"""Single-stream speculative_code: rename edits on real repo files, fully VRAM-resident model.

Why this is not the closed "naive ngram speculation" lever: that was measured at 1M context with experts streamed over
PCIe, where every drafted token pulls more experts. Here all experts are in VRAM and drafts are long (48-64 tokens).

The task (rename one identifier, return the whole file) has a known exact answer, so every row carries edit correctness
next to speed. Text-copying work is the best case for these drafters; the rate does not transfer to free-form chat.

Speeds are the server's own decode timing (timings.predicted_per_second) plus client wall including prefill.
Writes benchmarks/results/resident_code_edit.json.
Run: uv run --no-project --with psutil --with httpx python benchmarks/bench_resident_code_edit.py --modes none ngram-mod
"""
from __future__ import annotations

import argparse
import ast
import datetime
import json
import os
import statistics
import sys
import time
from pathlib import Path

import httpx
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_reap_vram import REAP_DIR, ROOT, TelemetryMonitor  # noqa: E402
from bench_resident_swarm import QUALITY, URL, WORK, launch  # noqa: E402

OUT = ROOT / "benchmarks/results/resident_code_edit.json"
MODES = {
    "none": [],
    "ngram-simple": ["--spec-type", "ngram-simple"],
    "ngram-mod": ["--spec-type", "ngram-mod"],
    "mtp1": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"],
    "ngram-simple+mtp1": ["--spec-type", "ngram-simple,draft-mtp", "--spec-draft-n-max", "1"],
}
# Identifiers that appear only as whole names in their file, so the expected answer is unambiguous.
TASKS = ["apex_harness/agent/compaction.py:compact_with_model:summarize_with_model",
         "apex_harness/backends/mantissa_backend.py:KV_FORMATS:CACHE_FORMATS", "apex_harness/tokenomics/pricing.py:LABEL:NOTICE"]


def tasks(specs: list[str]) -> list[dict]:
    """Each spec is path:old:new. The expected answer is the file with every occurrence replaced."""
    out = []
    for spec in specs:
        path, old, new = spec.split(":")
        src = (ROOT / path).read_text("utf-8").strip()
        assert old in src and new not in src, spec
        out.append({"file": path, "old": old, "new": new, "expected": src.replace(old, new), "prompt": (
            f"Here is a Python file:\n```python\n{src}\n```\nRename `{old}` to `{new}` everywhere. "
            "Change nothing else. Return the complete updated file in one python code block and nothing else.")})
    return out


def strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
    return text.rsplit("```", 1)[0].strip()


def parses(code: str) -> bool:
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def ask(task: dict, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    r = httpx.post(URL + "/v1/chat/completions", timeout=300, json={
        "messages": [{"role": "user", "content": task["prompt"]}], "temperature": 0.0, "max_tokens": max_tokens,
        "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    wall, d = time.perf_counter() - t0, r.json()
    t, text = d["timings"], d["choices"][0]["message"].get("content") or ""
    return {"file": task["file"], "tokens": t["predicted_n"], "decode_tok_s": round(t["predicted_per_second"], 2),
            "wall_tok_s": round(t["predicted_n"] / wall, 2), "prompt_tokens": t["prompt_n"],
            "drafted": t.get("draft_n"), "accepted": t.get("draft_n_accepted"),
            "exact": strip_fence(text) == task["expected"], "parses": parses(strip_fence(text)), "text": text}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=REAP_DIR / "Qwen4-35B-A3B-REAP96-UD-IQ2_XXS-00001-of-00002.gguf")
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=["none", "ngram-simple", "ngram-mod"])
    ap.add_argument("--tasks", nargs="+", default=TASKS, help="path:old:new")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra llama-server flags (last)")
    a = ap.parse_args()
    WORK.mkdir(exist_ok=True)
    todo = tasks(a.tasks)
    doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {"rows": []}
    for mode in a.modes:
        page0, mon, proc = psutil.swap_memory().used, TelemetryMonitor(), None
        mon.start()
        runs: list[dict] = []
        error = None
        try:
            proc = launch(a.model, 1, a.ctx, 512, MODES[mode] + a.extra, WORK / f"resident_edit_{mode}.log")
            ask(todo[0], 16)                                               # warm-up, discarded
            runs = [ask(t, a.max_tokens) for _ in range(a.runs) for t in todo]
        except (RuntimeError, httpx.HTTPError) as exc:
            error = f"{type(exc).__name__}: {exc}"[:600]
        finally:
            page = (psutil.swap_memory().used - page0) / 2**20
            tele = mon.stop()
            if proc:
                proc.kill()
                proc.wait(10)
        row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "model": a.model.name, "metric": "speculative_code",
               "mode": mode, "flags": MODES[mode] + a.extra, "ctx": a.ctx, "trim": os.environ.get("APEX_BENCH_TRIM") == "1",
               "engine_bin": "APEX_LLAMA_BIN override" if "APEX_LLAMA_BIN" in os.environ else "tools/llama (prebuilt)", "ngram_rs": os.environ.get("MIPMOE_NGRAM_RS") == "1", "error": error,
               "quality": next((v for k, v in QUALITY.items() if k in a.model.name), "not evaluated"),
               # ngram-mod keeps its table across requests, so later passes over a file draft from the earlier answer
               "first_pass_decode_tok_s_median": statistics.median(r["decode_tok_s"] for r in runs[:len(todo)]) if runs else None,
               "decode_tok_s_median": statistics.median(r["decode_tok_s"] for r in runs) if runs else None,
               "wall_tok_s_median": statistics.median(r["wall_tok_s"] for r in runs) if runs else None,
               "exact": f"{sum(r['exact'] for r in runs)}/{len(runs)}",
               "parses": f"{sum(r['parses'] for r in runs)}/{len(runs)}", "runs": runs,
               "pagefile_delta_mib": round(page, 1), "telemetry": tele}
        doc["rows"].append(row)
        OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print(mode, error or "", "first-pass", row["first_pass_decode_tok_s_median"], "decode", row["decode_tok_s_median"], "wall", row["wall_tok_s_median"], "exact", row["exact"], "parses", row["parses"],
              "| vram", tele["peak_dedicated_vram_mib"], "spill", tele["shared_gpu_memory_growth_mb"], "min_ram_gb",
              tele["min_ram_avail_gb"], "page", row["pagefile_delta_mib"])
        for r in runs[:len(todo)]:
            print("   ", r["file"], r["tokens"], "tok", r["decode_tok_s"], "draft", r["accepted"], "/", r["drafted"], "exact", r["exact"], "parses", r["parses"], flush=True)
        time.sleep(3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
