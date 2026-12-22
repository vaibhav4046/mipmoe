"""Measured decode ceiling sweep on the local GGUF (no downloads).

Tests combinations of KV precision, micro-batch size, thread count, prompt cache
and load mode, then writes the exact tok/s for each to
benchmarks/results/max_ceiling_latest.json. Incremental writes preserve evidence.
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
OUT = ROOT / "benchmarks" / "results" / "max_ceiling_latest.json"
PROMPT = "Explain cache-aware sparse MoE inference in one paragraph. " * 6

CONFIGS = [
    {"name": "current_best", "extra": ["-b", "2048", "-ub", "1024"]},
    {"name": "kv_q4", "extra": ["-b", "2048", "-ub", "1024", "-ctk", "q4_0", "-ctv", "q4_0"]},
    {"name": "ub4096", "extra": ["-b", "4096", "-ub", "2048"]},
    {"name": "ub8192", "extra": ["-b", "8192", "-ub", "4096"]},
    {"name": "threads4", "extra": ["-b", "2048", "-ub", "1024", "-t", "4"]},
    {"name": "threads6", "extra": ["-b", "2048", "-ub", "1024", "-t", "6"]},
    {"name": "threads12", "extra": ["-b", "2048", "-ub", "1024", "-t", "12"]},
    {"name": "no_prompt_cache", "extra": ["-b", "2048", "-ub", "1024", "-cram", "0"]},
    {"name": "load_mode_none", "extra": ["-b", "2048", "-ub", "1024", "-lm", "none"]},
    {"name": "partial_gpu_experts", "extra": ["-b", "2048", "-ub", "1024", "-ncmoe", "20"]},
]


def run_one(port: int, config: dict, log: Path) -> dict:
    env = os.environ.copy()
    env["PATH"] = str(SERVER.parent) + os.pathsep + env.get("PATH", "")
    # Build explicitly so a -t in extra overrides the default -t 8 (last wins).
    cmd = [
        str(SERVER), "-m", str(MODEL), "--host", "127.0.0.1", "--port", str(port),
        "-c", "4096", "-lv", "4", "-fa", "on", "-cmoe",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "-t", "8",
    ]
    cmd += config["extra"]
    print(f"\n$ {' '.join(cmd)}")

    with log.open("wb") as handle:
        creation = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        server = subprocess.Popen(
            cmd, stdout=handle, stderr=subprocess.STDOUT, cwd=str(ROOT),
            env=env, creationflags=creation,
        )
        ready = False
        try:
            for _ in range(240):
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError("server not healthy")
            payload = {
                "model": "local",
                "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": 96,
                "temperature": 0,
            }
            started = time.monotonic()
            response = httpx.post(
                f"http://127.0.0.1:{port}/v1/chat/completions", json=payload, timeout=600
            )
            response.raise_for_status()
            wall = round(time.monotonic() - started, 3)
        finally:
            if hasattr(signal, "CTRL_BREAK_EVENT") and creation:
                server.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()

    text = log.read_text(encoding="utf-8", errors="replace")
    prompt = PROMPT_TOK_s_RE.search(text)
    decode = EVAL_TOK_s_RE.search(text)
    return {
        "name": config["name"],
        "extra": config["extra"],
        "prompt_eval_tok_s": float(prompt.group(2)) if prompt else None,
        "decode_tok_s": float(decode.group(2)) if decode else None,
        "wall_seconds": wall,
        "moe_cache": parse_llama_moe_cache_log(text),
        "log": str(log),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=[c["name"] for c in CONFIGS])
    args = parser.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "live llama-server b13002 on this host; no downloads",
        "model": str(MODEL),
        "results": [],
    }
    for index, config in enumerate(CONFIGS):
        if args.only and config["name"] not in args.only:
            continue
        log = OUT.parent / f"ceiling_{config['name']}.log"
        try:
            row = run_one(8100 + CONFIGS.index(config), config, log)
        except Exception as exc:
            row = {"name": config["name"], "error": str(exc)}
        payload["results"].append(row)
        OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[{row['name']}] prefill={row.get('prompt_eval_tok_s')} decode={row.get('decode_tok_s')}")
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
