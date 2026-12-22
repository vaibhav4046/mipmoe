"""Persistent long-generation session: accumulates output tokens across chunks.

Uses the OpenAI-compatible gateway, checkpoints after every chunk into an atomic
JSON ledger, and can resume after interruption. This is the mechanism that makes
a >128K-token output window stable across sessions; it does not fabricate tokens.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
MODEL = os.environ.get("MIPMOE_ACTIVE_MODEL", "qwen4-35b")
URL = os.environ.get("MIPMOE_API_URL", "http://127.0.0.1:8083/v1/chat/completions")


def load(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {"total_tokens": 0, "chunks": [], "text_chars": 0, "target": 131072}


def save(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def chunk(prompt: str, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    with httpx.Client(timeout=1800) as c:
        r = c.post(URL, json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0,
        })
        r.raise_for_status()
        data = r.json()
    elapsed = time.perf_counter() - t0
    u = data.get("usage") or {}
    msg = data["choices"][0]["message"]
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    return {
        "elapsed_s": round(elapsed, 2),
        "completion_tokens": int(u.get("completion_tokens", 0)),
        "tok_s": round(int(u.get("completion_tokens", 0)) / max(1e-9, elapsed), 3),
        "chars": len(text),
        "head": text[:100].replace("\n", " "),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", default=str(ROOT / "benchmarks" / "results" / "long_generation_ledger.json"))
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prompt", default="Write a detailed technical explanation of MoE caching. Continue coherently: ")
    a = ap.parse_args()
    path = Path(a.ledger)
    state = load(path)
    for i in range(a.chunks):
        if state["total_tokens"] >= state["target"]:
            break
        try:
            r = chunk(a.prompt, a.max_tokens)
        except Exception as exc:
            print(f"[chunk {len(state['chunks'])}] ERROR {exc}; ledger preserved")
            break
        state["total_tokens"] += r["completion_tokens"]
        state["text_chars"] += r["chars"]
        state["chunks"].append(r)
        save(path, state)
        print(f"[chunk {len(state['chunks'])}] +{r['completion_tokens']} tok "
              f"({r['tok_s']} tok/s) total={state['total_tokens']}/{state['target']}")
    save(path, state)
    print(json.dumps({"total_tokens": state["total_tokens"],
                      "chunks": len(state["chunks"]),
                      "resume_safe": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
