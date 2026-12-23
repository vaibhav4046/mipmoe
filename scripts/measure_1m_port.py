"""Measure one generation at 1M context on a given port."""
from __future__ import annotations

import json
import os
import sys
import time

import httpx
import psutil

port = sys.argv[1] if len(sys.argv) > 1 else "8087"
tag = sys.argv[2] if len(sys.argv) > 2 else "run"
model = "D:\\project\\apex\\tools\\models\\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
prompt = "The special verification code is PLATINUM-8842. Remember it. What is the code?"

t0 = time.perf_counter()
r = httpx.post(f"http://127.0.0.1:{port}/v1/chat/completions", json={
    "model": model, "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 192, "temperature": 0.0}, timeout=1800, trust_env=False,
    headers=json.loads(os.environ.get("APEX_ENGINE_HEADERS", "{}")))     # `apex bench` passes the sign-in key
elapsed = time.perf_counter() - t0
d = r.json()
u = d.get("usage", {})
msg = d["choices"][0]["message"]
text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
out = {
    "tag": tag, "status": r.status_code, "elapsed_s": round(elapsed, 2),
    "completion_tokens": u.get("completion_tokens"),
    "tok_s": round(u.get("completion_tokens", 0) / elapsed, 3),
    "recalled": "PLATINUM-8842" in text,
    "ram_free_gb": round(psutil.virtual_memory().available / 2**30, 2),
}
print(json.dumps(out, indent=2))
from pathlib import Path
Path(f"benchmarks/results/measure_1m_{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
