"""Live Colibri benchmark on the local Qwen4 IQ2_XXS GGUF (real weights)."""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import time
from pathlib import Path

import httpx
import psutil

MODEL = "qwen4-35b-a3b-colibri"
CODE_PROMPT = ("Write a Python function that parses a GGUF header (magic, version, "
               "tensor count, kv count) with type hints and error handling.")
PROSE_PROMPT = "Explain in detail how mixture-of-experts caching works in local LLM inference."


def vram():
    o = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=6).strip().splitlines()[0]
    u, t = [float(x.strip()) for x in o.split(",")[:2]]
    return {"used_mib": u, "total_mib": t, "free_mib": t - u}


def run(port: int, prompt: str, max_tokens: int) -> dict:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    t0 = time.perf_counter()
    r = httpx.post(url, json={
        "model": MODEL, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0.0,
    }, timeout=1800)
    elapsed = time.perf_counter() - t0
    r.raise_for_status()
    d = r.json()
    u = d.get("usage") or {}
    msg = d["choices"][0]["message"]
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    return {
        "prompt_tokens": u.get("prompt_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "elapsed_s": round(elapsed, 2),
        "tok_s": round(u.get("completion_tokens", 0) / elapsed, 3),
        "sanity": {"nonempty": bool(text.strip()), "chars": len(text),
                   "head": text[:100].replace("\n", " ")},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18098)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--tag", default="c32k")
    ap.add_argument("--max-tokens", type=int, default=256)
    a = ap.parse_args()
    ram_before = round(psutil.virtual_memory().available / 2**30, 2)
    result = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "MEASURED live Colibri v2.4.0 CUDA on real Qwen4 IQ2_XXS GGUF",
        "context": a.ctx,
        "vram_before": vram(),
        "ram_free_before_gb": ram_before,
        "code": run(a.port, CODE_PROMPT, a.max_tokens),
        "prose": run(a.port, PROSE_PROMPT, a.max_tokens),
        "vram_after": vram(),
        "ram_free_after_gb": round(psutil.virtual_memory().available / 2**30, 2),
    }
    out = Path(f"benchmarks/results/colibri_live_{a.tag}.json")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
