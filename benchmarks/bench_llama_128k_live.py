"""Live benchmark of llama-server at 128K context (real Qwen4 weights)."""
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
OUT = Path("benchmarks/results/llama_128k_live.json")


def vram():
    try:
        o = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=6).strip().splitlines()[0]
        u, t = [float(x.strip()) for x in o.split(",")[:2]]
        return {"used_mib": u, "total_mib": t}
    except Exception as e:
        return {"error": str(e)}


def run(prompt: str, max_tokens: int):
    started = time.perf_counter()
    with httpx.Client(timeout=900) as c:
        r = c.post(URL + "/v1/chat/completions", json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        })
        r.raise_for_status()
        data = r.json()
    elapsed = time.perf_counter() - started
    msg = data["choices"][0]["message"]
    usage = data.get("usage") or {}
    comp = int(usage.get("completion_tokens", 0))
    ptok = int(usage.get("prompt_tokens", 0))
    content = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    return {
        "elapsed_s": round(elapsed, 2),
        "prompt_tokens": ptok,
        "completion_tokens": comp,
        "prompt_tok_s": round(ptok / max(1e-9, elapsed), 2),
        "decode_tok_s": round(comp / max(1e-9, elapsed), 2),
        "answer_chars": len(content),
        "answer_head": content[:160].replace("\n", " "),
    }


def main():
    ram_before = round(psutil.virtual_memory().available / 2**30, 2)
    vb = vram()
    base = "Explain Mixture of Experts caching in one paragraph. "
    arms = []
    for label, n in (("tiny", 1), ("128x", 128), ("1024x", 1024)):
        r = run(base * n, 256)
        r.update({
            "arm": label,
            "approx_prompt_chars": len(base) * n,
            "vram_before": vb, "vram_after": vram(),
            "ram_free_before_gb": ram_before,
            "ram_free_after_gb": round(psutil.virtual_memory().available / 2**30, 2),
            "context_cap": 131072,
            "sanity": {"nonempty": r["answer_chars"] > 0},
        })
        arms.append(r)
        print(json.dumps({k: r[k] for k in ("arm", "prompt_tokens", "completion_tokens",
                                            "decode_tok_s", "answer_chars", "sanity")}, indent=2), flush=True)
    Path(OUT).write_text(json.dumps({
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "MEASURED live llama-server b13002, real Qwen4 GGUF, ctx=131072, q4_0 KV",
        "arms": arms,
    }, indent=2), encoding="utf-8")
    print("Saved", OUT)


if __name__ == "__main__":
    main()
