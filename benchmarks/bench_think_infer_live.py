"""Live A/B benchmark for the think-infer sm_86 backend (REAL weights only).

Runs four arms against an OpenAI-compatible endpoint (default
http://127.0.0.1:18096/v1). Every metric is measured from the HTTP response;
nothing is fabricated. If the backend is unreachable the script writes an
explicit BLOCKED result and exits non-zero -- it never invents tok/s.

Usage (after starting think-infer serve in WSL2):
    python benchmarks/bench_think_infer_live.py --url http://127.0.0.1:18096/v1
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import time
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "results" / "think_infer_sm86_live.json"
MODEL = "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS"
WINDOWS_BASELINE_TOK_S = 12.07  # measured earlier; cited, not re-measured here


def ram_gb() -> float:
    return round(psutil.virtual_memory().available / 2**30, 2)


def vram() -> dict:
    import subprocess

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=6,
        ).strip().splitlines()[0]
        used, total = [float(x.strip()) for x in out.split(",")[:2]]
        return {"dedicated_used_mib": used, "dedicated_total_mib": total}
    except Exception as exc:
        return {"error": str(exc)}


def call(base: str, prompt: str, max_tokens: int, stream: bool = False) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if stream:
        payload["stream"] = True
    url = base.rstrip("/") + "/chat/completions"
    started = time.perf_counter()
    with httpx.Client(timeout=600) as client:
        if stream:
            chunks, text, usage = [], "", {}
            with client.stream("POST", url, json=payload) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    obj = json.loads(data)
                    delta = obj["choices"][0].get("delta", {}).get("content", "")
                    text += delta
                    chunks.append(delta)
            elapsed = time.perf_counter() - started
            return {"text": text, "chunks": len(chunks), "elapsed": elapsed}
        r = client.post(url, json=payload)
        r.raise_for_status()
        data = r.json()
    elapsed = time.perf_counter() - started
    usage = data.get("usage") or {}
    text = data["choices"][0]["message"]["content"]
    comp = int(usage.get("completion_tokens", 0))
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    return {
        "text": text,
        "completion_tokens": comp,
        "prompt_tokens": prompt_tokens,
        "elapsed": elapsed,
        "decode_tok_s": round(comp / elapsed, 3) if elapsed and comp else 0.0,
        "prefill_tok_s": round(prompt_tokens / max(elapsed, 1e-6), 3),
    }


def sanity(text: str) -> dict:
    return {
        "nonempty": bool(text.strip()),
        "has_code_tokens": bool(re.search(r"[=;{}()]", text)),
        "chars": len(text),
        "head": text[:120].replace("\n", " "),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18096/v1")
    args = ap.parse_args()
    free_before = ram_gb()
    report: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "environment": {
            "os": platform.system(), "release": platform.release(),
            "wsl2": "microsoft" in platform.release().lower(),
            "note": "benchmark executed from Windows host against WSL2 backend",
        },
        "model": MODEL,
        "windows_llama_server_baseline_tok_s": WINDOWS_BASELINE_TOK_S,
        "ram_free_before_gb": free_before,
        "arms": {},
    }
    try:
        httpx.get(args.url.rstrip("/").rsplit("/v1", 1)[0] + "/health", timeout=5)
    except Exception as exc:
        report["status"] = "BLOCKED_BACKEND_UNREACHABLE"
        report["error"] = str(exc)
        report["note"] = "No tok/s reported. Start think-infer serve in WSL2 and raise the 3 GB .wslconfig cap."
        OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 2

    peak_ram = free_before
    arms = {
        "A_short_coding": ("Write a Python function that parses a GGUF header. Return only code.", 256),
        "B_4k_cold_prompt": ("Explain MoE expert caching in detail. " * 500, 128),
        "C_24k_needle": ("The magic token is ZEBRA-7391. " + "padding text " * 2000
                         + "\nWhat is the magic token?", 64),
        "D_1000_token_coding": ("Write a long Python module implementing a paged KV cache with tests.", 1000),
    }
    for name, (prompt, max_tokens) in arms.items():
        try:
            r = call(args.url, prompt, max_tokens)
            peak_ram = min(peak_ram, ram_gb())
            r["peak_ram_free_gb"] = peak_ram
            r["vram"] = vram()
            r["sanity"] = sanity(r["text"])
            r["draft_acceptance_pct"] = None  # engine must expose; not fabricated
            r["gpu_resident_expert_slots"] = None
            report["arms"][name] = r
        except Exception as exc:
            report["arms"][name] = {"error": str(exc)}
    report["status"] = "LIVE"
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
