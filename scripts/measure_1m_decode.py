"""Measure decode tok/s at 1M context on the running server (short prompt)."""
from __future__ import annotations

import json
import sys

import httpx

URL = "http://127.0.0.1:8085/v1/chat/completions"
MODEL = "D:\\project\\mipmoe\\tools\\models\\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PROMPT = "Count from 1 to 40, one number per line, then stop."


def run(max_tokens: int = 128) -> dict:
    import time

    t0 = time.perf_counter()
    r = httpx.post(URL, json={
        "model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens, "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=1200)
    elapsed = time.perf_counter() - t0
    r.raise_for_status()
    d = r.json()
    u = d.get("usage", {})
    msg = d["choices"][0]["message"]
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    return {
        "elapsed_s": round(elapsed, 2),
        "completion_tokens": u.get("completion_tokens"),
        "tok_s": round(u.get("completion_tokens", 0) / elapsed, 3),
        "sanity": {"nonempty": bool(text.strip()), "chars": len(text)},
    }


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    print(json.dumps(run(n), indent=2))
