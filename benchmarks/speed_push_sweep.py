"""Uncontended decode-speed push sweep on the local Qwen4 GGUF.

Tests n-gram speculative modes (no draft weights), VRAM cache sizes, context
sizes and thread counts. All numbers parsed from llama-server logs.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.diagnose_bottleneck import EVAL_TOK_s_RE, PROMPT_TOK_s_RE  # noqa: E402
from benchmarks.moe_cache_sweep import parse_llama_moe_cache_log  # noqa: E402

SERVER = ROOT / "tools" / "llama" / "llama-server.exe"
MODEL = ROOT / "tools" / "models" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
OUT = ROOT / "benchmarks" / "results" / "speed_push_latest.json"
PROMPT = (
    "Write a Python function that reads a dictionary, filters keys with a prefix, "
    "sorts the values and returns a list of tuples. " * 12
)

CONFIGS = [
    {"name": "best_no_spec", "extra": ["--spec-type", "none", "--moe-cache-mib", "1536"]},
    {"name": "ngram_map_k2", "extra": ["--spec-type", "ngram-map-k", "--spec-draft-n-max", "2", "--moe-cache-mib", "1536"]},
    {"name": "ngram_cache", "extra": ["--spec-type", "ngram-cache", "--spec-draft-n-max", "2", "--moe-cache-mib", "1536"]},
    {"name": "ngram_map_k4", "extra": ["--spec-type", "ngram-map-k4v", "--spec-draft-n-max", "2", "--moe-cache-mib", "1536"]},
    {"name": "cache2048", "extra": ["--spec-type", "none", "--moe-cache-mib", "2048"]},
    {"name": "cache3072", "extra": ["--spec-type", "none", "--moe-cache-mib", "3072"]},
    {"name": "ctx8192", "extra": ["--spec-type", "none", "--moe-cache-mib", "1536"], "ctx": 8192},
    {"name": "threads12", "extra": ["--spec-type", "none", "--moe-cache-mib", "1536", "-t", "12"]},
    {"name": "cache2048_threads12", "extra": ["--spec-type", "none", "--moe-cache-mib", "2048", "-t", "12"]},
    {"name": "cache2048_threads16", "extra": ["--spec-type", "none", "--moe-cache-mib", "2048", "-t", "16"]},
    {"name": "ctx8192_threads12", "extra": ["--spec-type", "none", "--moe-cache-mib", "2048", "-t", "12"], "ctx": 8192},
]


def run_one(index: int, config: dict) -> dict:
    port = 8110 + index
    log = ROOT / "benchmarks" / "results" / f"speed_push_{config['name']}.log"
    env = os.environ.copy()
    env["PATH"] = str(SERVER.parent) + os.pathsep + env.get("PATH", "")
    cmd = [
        str(SERVER), "-m", str(MODEL), "--host", "127.0.0.1", "--port", str(port),
        "-c", str(config.get("ctx", 16384)), "-lv", "4", "-fa", "on", "--jinja",
        "-b", "1024", "-ub", "512", "-t", "8",
        "-ngl", "99", "-ncmoe", "40", "-fit", "off",
        "--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--moe-cache-cpu-share", "0.85",
        "--spec-draft-n-max", "2",
    ] + config["extra"]
    print(f"\n$ {' '.join(cmd)}")
    with log.open("wb") as handle:
        creation = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT,
                                cwd=str(ROOT), env=env, creationflags=creation)
        try:
            ready = False
            for _ in range(240):
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError("server not healthy")
            payload = {"model": "local", "messages": [{"role": "user", "content": PROMPT}],
                       "max_tokens": 128, "temperature": 0}
            response = httpx.post(f"http://127.0.0.1:{port}/v1/chat/completions",
                                  json=payload, timeout=900)
            response.raise_for_status()
        finally:
            if hasattr(signal, "CTRL_BREAK_EVENT") and creation:
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
    text = log.read_text(encoding="utf-8", errors="replace")
    p = PROMPT_TOK_s_RE.search(text)
    d = EVAL_TOK_s_RE.search(text)
    draft = re.search(r"draft acceptance = ([\d.]+)", text)
    return {
        "name": config["name"],
        "extra": config["extra"],
        "ctx": config.get("ctx", 16384),
        "prompt_eval_tok_s": float(p.group(2)) if p else None,
        "decode_tok_s": float(d.group(2)) if d else None,
        "draft_acceptance": float(draft.group(1)) if draft else None,
        "moe_cache": parse_llama_moe_cache_log(text),
        "log": str(log),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=[c["name"] for c in CONFIGS])
    args = parser.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
               "source": "live llama-server b13002 on this host", "results": []}
    for index, config in enumerate(CONFIGS):
        if args.only and config["name"] not in args.only:
            continue
        try:
            row = run_one(index, config)
        except Exception as exc:
            row = {"name": config["name"], "error": str(exc)}
        payload["results"].append(row)
        OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[{row['name']}] prefill={row.get('prompt_eval_tok_s')} "
              f"decode={row.get('decode_tok_s')} draft={row.get('draft_acceptance')} "
              f"hit={(row.get('moe_cache') or {}).get('hit_rate_pct')}")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
