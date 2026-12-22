"""Sustained 1000-token generation at 128K context cap on real Qwen4 weights."""
from __future__ import annotations

import datetime
import json
import subprocess
import time
from pathlib import Path

import httpx
import psutil

URL = "http://127.0.0.1:8083"
MODEL = "D:\\project\\mipmoe\\tools\\models\\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
OUT = Path("benchmarks/results/llama_128k_sustained.json")


def vram():
    o = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total",
         "--format=csv,noheader,nounits"], text=True, timeout=6).strip().splitlines()[0]
    u, t = [float(x.strip()) for x in o.split(",")[:2]]
    return {"used_mib": u, "total_mib": t, "free_mib": t - u}


def main():
    prompt = ("Explain Mixture of Experts caching in detail. " * 1024)
    vb = vram()
    ram_b = round(psutil.virtual_memory().available / 2**30, 3)
    t0 = time.perf_counter()
    with httpx.Client(timeout=1800) as c:
        r = c.post(URL + "/v1/chat/completions", json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1000, "temperature": 0.0,
        })
        r.raise_for_status()
        data = r.json()
    elapsed = time.perf_counter() - t0
    usage = data["usage"]
    msg = data["choices"][0]["message"]
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    comp = int(usage.get("completion_tokens", 0))
    out = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "MEASURED live llama-server b13002, real Qwen4 GGUF, ctx=131072, q4_0 KV",
        "context_cap": 131072,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": comp,
        "elapsed_s": round(elapsed, 2),
        "sustained_completion_tok_s": round(comp / elapsed, 3),
        "vram_before": vb, "vram_after": vram(),
        "ram_free_before_gb": ram_b,
        "ram_free_after_gb": round(psutil.virtual_memory().available / 2**30, 3),
        "sanity": {"nonempty": bool(text.strip()), "chars": len(text),
                   "head": text[:120].replace("\n", " ")},
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
