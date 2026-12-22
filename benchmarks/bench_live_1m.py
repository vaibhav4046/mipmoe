"""Live 1,048,576-token context multi-needle recall test on real Qwen4 weights."""
from __future__ import annotations

import datetime
import json
import subprocess
import time
from pathlib import Path

import httpx
import psutil

URL = "http://127.0.0.1:8085"
OUT = Path("benchmarks/results/live_1m_verified.json")
MODEL = "D:\\project\\mipmoe\\tools\\models\\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
NEEDLES = ["ZEBRA-7391", "COBALT-5528", "MAPLE-4472", "ORBIT-9036"]


def vram():
    o = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=6).strip().splitlines()[0]
    u, t = [float(x.strip()) for x in o.split(",")[:2]]
    return {"used_mib": u, "total_mib": t, "free_mib": t - u}


def make_prompt(n_tokens: int) -> tuple[str, dict]:
    filler = "The quick brown fox jumps over the lazy dog near the riverbank. "
    per = len(filler) // 4 + 1
    n = max(1, n_tokens // per)
    parts = []
    placed = {}
    for i in range(n):
        if i in (n // 5, 2 * n // 5, 3 * n // 5, 4 * n // 5) and len(placed) < 4:
            needle = NEEDLES[len(placed)]
            parts.append(f"MEMORY FACT {len(placed)+1}: the special code is {needle}. ")
            placed[needle] = i
        else:
            parts.append(filler)
    prompt = "".join(parts)
    prompt += "\nQuestion: List all four special codes in order. Answer with only the codes separated by commas."
    return prompt, {"approx_tokens": len(prompt)//4, "needles": list(placed)}


def main():
    vb = vram()
    rb = round(psutil.virtual_memory().available / 2**30, 3)
    results = []
    for ctx in (8192, 131072, 1048576):
        prompt, meta = make_prompt(ctx - 512)
        t0 = time.perf_counter()
        with httpx.Client(timeout=1800) as c:
            r = c.post(URL + "/v1/chat/completions", json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 96, "temperature": 0.0,
            })
            r.raise_for_status()
            data = r.json()
        elapsed = time.perf_counter() - t0
        msg = data["choices"][0]["message"]
        text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
        found = [n for n in NEEDLES if n in text]
        u = data.get("usage") or {}
        rec = {
            "context_tokens": ctx, "approx_prompt_tokens": meta["approx_tokens"],
            "needles_found": len(found), "needles_total": 4,
            "recall_pct": round(100*len(found)/4, 1),
            "elapsed_s": round(elapsed, 2),
            "completion_tokens": int(u.get("completion_tokens", 0)),
            "tok_s": round(int(u.get("completion_tokens", 0))/max(1e-9, elapsed), 3),
            "vram": vram(), "vram_before": vb,
            "ram_free_before_gb": rb,
            "ram_free_after_gb": round(psutil.virtual_memory().available/2**30, 3),
            "answer_head": text[:160].replace("\n", " "),
        }
        results.append(rec)
        print(json.dumps({k: rec[k] for k in ("context_tokens","recall_pct","elapsed_s","tok_s","vram","answer_head")}, indent=2), flush=True)
    out = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "MEASURED live llama-server b13002, real Qwen4 GGUF, q4_0 KV, -b512 -ub256",
        "results": results,
        "pass_gate": all(r["recall_pct"] >= 90 for r in results)
                     and all(r["vram"]["used_mib"] < 6050 for r in results)
                     and all(r["ram_free_after_gb"] > 1.0 for r in results),
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("PASS_GATE", out["pass_gate"], "Saved", OUT)


if __name__ == "__main__":
    main()
