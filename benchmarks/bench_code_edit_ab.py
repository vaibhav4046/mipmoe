"""Short code-edit A/B for speculative decoding (ngram should help here)."""
from __future__ import annotations

import argparse
import json
import time

import httpx

URL = "http://127.0.0.1:8083/v1/chat/completions"
MODEL = "D:\\project\\mipmoe\\tools\\models\\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"

CODE = """def parse_gguf_header(path: str) -> dict:
    with open(path, "rb") as f:
        magic = f.read(4)
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
    return {"magic": magic, "version": version,
            "n_tensors": n_tensors, "n_kv": n_kv}
"""
PROMPT = ("Here is a Python file:\n```python\n" + CODE +
          "```\nRefactor it to add type hints, docstrings, and error handling for a "
          "truncated file. Return the full updated function only.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--max-tokens", type=int, default=256)
    a = ap.parse_args()
    t0 = time.perf_counter()
    r = httpx.post(URL, json={
        "model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": a.max_tokens, "temperature": 0.0,
    }, timeout=1200)
    elapsed = time.perf_counter() - t0
    r.raise_for_status()
    d = r.json()
    u = d.get("usage", {})
    msg = d["choices"][0]["message"]
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    out = {
        "tag": a.tag, "max_tokens": a.max_tokens,
        "completion_tokens": u.get("completion_tokens"),
        "elapsed_s": round(elapsed, 2),
        "tok_s": round(u.get("completion_tokens", 0) / elapsed, 3),
        "sanity": {"nonempty": bool(text.strip()), "chars": len(text)},
    }
    print(json.dumps(out, indent=2))
    p = __import__("pathlib").Path(f"benchmarks/results/code_edit_ab_{a.tag}.json")
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
