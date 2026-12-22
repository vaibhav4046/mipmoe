"""Measure persistent-prefix checkpoint reuse and diff-only prefill.

A long synthetic 'repo' prefix is sent once, then again with a small diff.
llama-server's --slot-save-path prompt cache should report cached_tokens on
the second request, which is the mechanism required for usable 1M contexts.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SERVER = ROOT / "tools" / "llama" / "llama-server.exe"
MODEL = ROOT / "tools" / "models" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
SLOTS = ROOT / ".mipmoe_slots_prefix"
OUT = ROOT / "benchmarks" / "results" / "persistent_prefix_latest.json"
LOG = ROOT / "benchmarks" / "results" / "persistent_prefix.log"

PREFIX = "\n".join(
    f"def module_{i}(x):\n    # cached repository file {i}\n    return x + {i}\n"
    for i in range(180)
)
DIFF = "\n# staged diff: change module_179\ndef module_179(x):\n    return x * 2\n"

PROMPT_RE = re.compile(
    r"prompt eval time =\s*([\d.]+)\s*ms /\s*(\d+) tokens\s*\(\s*[\d.]+\s*ms per token,\s*([\d.]+) tokens per second"
)


def post(payload: dict) -> dict:
    response = httpx.post(
        "http://127.0.0.1:8088/v1/chat/completions", json=payload, timeout=900
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    env = os.environ.copy()
    env["PATH"] = str(SERVER.parent) + os.pathsep + env.get("PATH", "")
    SLOTS.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(SERVER), "-m", str(MODEL), "--host", "127.0.0.1", "--port", "8088",
        "-c", "16384", "-t", "8", "-lv", "4", "-fa", "on", "--jinja",
        "-b", "1024", "-ub", "512", "-ngl", "99", "-ncmoe", "40", "-fit", "off",
        "--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--moe-cache-mib", "1536", "--moe-cache-cpu-share", "0.85",
        "--slot-save-path", str(SLOTS),
    ]
    with LOG.open("wb") as log:
        creation = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                cwd=str(ROOT), env=env, creationflags=creation)
        try:
            ready = False
            for _ in range(240):
                try:
                    if httpx.get("http://127.0.0.1:8088/health", timeout=2).status_code == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError("server not healthy")
            first = post({"model": "local", "messages": [
                {"role": "system", "content": PREFIX},
                {"role": "user", "content": "Acknowledge with OK."}],
                "max_tokens": 2, "temperature": 0})
            second = post({"model": "local", "messages": [
                {"role": "system", "content": PREFIX + DIFF},
                {"role": "user", "content": "Acknowledge with OK."}],
                "max_tokens": 2, "temperature": 0})
        finally:
            if hasattr(signal, "CTRL_BREAK_EVENT") and creation:
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()

    prompts = PROMPT_RE.findall(LOG.read_text(encoding="utf-8", errors="replace"))
    u1, u2 = first.get("usage", {}), second.get("usage", {})
    result = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "live llama-server b13002 with --slot-save-path on this host",
        "prefix_chars": len(PREFIX),
        "diff_chars": len(DIFF),
        "first_request": {
            "prompt_tokens": u1.get("prompt_tokens"),
            "cached_tokens": (u1.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "prompt_eval_ms": float(prompts[0][0]) if len(prompts) > 0 else None,
            "prompt_eval_tok_s": float(prompts[0][2]) if len(prompts) > 0 else None,
        },
        "second_request": {
            "prompt_tokens": u2.get("prompt_tokens"),
            "cached_tokens": (u2.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "prompt_eval_ms": float(prompts[1][0]) if len(prompts) > 1 else None,
            "prompt_eval_tok_s": float(prompts[1][2]) if len(prompts) > 1 else None,
        },
        "log": str(LOG),
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
