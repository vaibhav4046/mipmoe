"""Instrumented root-cause experiment on the LOCAL llama-server b13002 + GGUF.

No downloads. Five controlled configs (plus an -ngl 99 vs -ngl 0 sanity pair)
with a 250 ms sampler for disk IO, RAM, and GPU util during a 256-token prefill
and 128-token decode. Writes results incrementally so a timeout keeps evidence.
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
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.moe_cache_sweep import parse_llama_moe_cache_log  # noqa: E402
from server.hardware_probe import probe_hardware  # noqa: E402

SERVER = ROOT / "tools" / "llama" / "llama-server.exe"
MODEL = ROOT / "tools" / "models" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
RESULTS = ROOT / "benchmarks" / "results"
OUT = RESULTS / "diagnose_bottleneck_latest.json"

PROMPT = (
    "Explain how a sparsely gated mixture of experts model routes tokens, "
    "why memory bandwidth dominates single-token decode, and how a hot-expert "
    "cache changes the bytes read per step. " * 14
)

CONFIGS = [
    {"name": "a_baseline_uncached", "extra": [], "env": {}},
    {
        "name": "b_cache1024_cpu95",
        "extra": ["--moe-cache-mib", "1024", "--moe-cache-cpu-share", "0.95"],
        "env": {},
    },
    {"name": "c_no_cuda_graphs", "extra": [], "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"}},
    {"name": "d_large_microbatch", "extra": ["-b", "2048", "-ub", "1024"], "env": {}},
    {"name": "e_ngl99", "extra": ["-ngl", "99"], "env": {}},
    {"name": "e_ngl0", "extra": ["-ngl", "0"], "env": {}},
]

PROMPT_TOK_s_RE = re.compile(
    r"prompt eval time =\s*[\d.]+\s*ms /\s*(\d+) tokens\s*\(\s*[\d.]+\s*ms per token,\s*([\d.]+) tokens per second"
)
EVAL_TOK_s_RE = re.compile(
    r"(?<!prompt )eval time =\s*[\d.]+\s*ms /\s*(\d+) tokens\s*\(\s*[\d.]+\s*ms per token,\s*([\d.]+) tokens per second"
)
OFFLOAD_RE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")


def nvidia_sample() -> tuple[float, int]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip().splitlines()[0]
        util, used = [float(x) for x in out.split(",")[:2]]
        return util, int(used)
    except Exception:
        return 0.0, 0


class Sampler:
    def __init__(self) -> None:
        self.stop = threading.Event()
        self.phase = "prefill"
        self.samples: list[dict] = []
        self._last_disk = psutil.disk_io_counters().read_bytes
        self._last_time = time.monotonic()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        while not self.stop.wait(0.25):
            now = time.monotonic()
            disk = psutil.disk_io_counters().read_bytes
            elapsed = max(now - self._last_time, 1e-3)
            read_mb_s = max(0.0, (disk - self._last_disk) / 1e6 / elapsed)
            util, vram = nvidia_sample()
            self.samples.append(
                {
                    "phase": self.phase,
                    "t": round(now, 3),
                    "disk_read_mb_s": round(read_mb_s, 2),
                    "ram_available_gb": round(
                        psutil.virtual_memory().available / 1024 ** 3, 2
                    ),
                    "gpu_util_pct": util,
                    "dedicated_vram_mb": vram,
                }
            )
            self._last_disk, self._last_time = disk, now

    def finish(self) -> dict:
        self.stop.set()
        self.thread.join(timeout=5)
        summary = {}
        for phase in ("prefill", "decode"):
            rows = [s for s in self.samples if s["phase"] == phase]
            if not rows:
                summary[phase] = {}
                continue
            summary[phase] = {
                "samples": len(rows),
                "peak_disk_read_mb_s": max(r["disk_read_mb_s"] for r in rows),
                "mean_disk_read_mb_s": round(
                    sum(r["disk_read_mb_s"] for r in rows) / len(rows), 2
                ),
                "min_ram_available_gb": min(r["ram_available_gb"] for r in rows),
                "peak_gpu_util_pct": max(r["gpu_util_pct"] for r in rows),
                "peak_dedicated_vram_mb": max(r["dedicated_vram_mb"] for r in rows),
            }
        return summary


def run_config(port: int, config: dict, log_path: Path) -> dict:
    env = os.environ.copy()
    env["PATH"] = str(SERVER.parent) + os.pathsep + env.get("PATH", "")
    env.update(config["env"])
    cmd = [
        str(SERVER), "-m", str(MODEL), "--host", "127.0.0.1", "--port", str(port),
        "-c", "4096", "-t", "8", "-lv", "4", "-fa", "on", "-cmoe",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
    ] + config["extra"]
    print(f"\n$ {' '.join(cmd)}  env={config['env']}")

    with log_path.open("wb") as log:
        creation = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        server = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env,
            creationflags=creation,
        )
        sampler = Sampler()
        first_token_s = None
        try:
            for _ in range(240):
                try:
                    with httpx.get(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status_code == 200:
                            break
                except Exception:
                    time.sleep(0.5)
            sampler.start()
            started = time.monotonic()
            payload = {
                "model": "local",
                "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": 128,
                "temperature": 0,
                "stream": True,
            }
            with httpx.stream(
                "POST", f"http://127.0.0.1:{port}/v1/chat/completions",
                json=payload, timeout=900,
            ) as response:
                for line in response.iter_lines():
                    if first_token_s is None and line.startswith("data: ") and "[DONE]" not in line:
                        first_token_s = round(time.monotonic() - started, 3)
                        sampler.phase = "decode"
            wall = round(time.monotonic() - started, 3)
            telemetry = sampler.finish()
        finally:
            sampler.finish()
            if hasattr(signal, "CTRL_BREAK_EVENT") and creation:
                server.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()

    text = log_path.read_text(encoding="utf-8", errors="replace")
    prompt_match = PROMPT_TOK_s_RE.search(text)
    eval_match = EVAL_TOK_s_RE.search(text)
    offload = OFFLOAD_RE.search(text)
    return {
        "name": config["name"],
        "extra_flags": config["extra"],
        "env": config["env"],
        "prompt_tokens": int(prompt_match.group(1)) if prompt_match else None,
        "prompt_eval_tok_s": float(prompt_match.group(2)) if prompt_match else None,
        "eval_tokens": int(eval_match.group(1)) if eval_match else None,
        "eval_tok_s": float(eval_match.group(2)) if eval_match else None,
        "time_to_first_token_s": first_token_s,
        "wall_seconds": wall,
        "offloaded_layers": f"{offload.group(1)}/{offload.group(2)}" if offload else None,
        "moe_cache": parse_llama_moe_cache_log(text),
        "telemetry": telemetry,
        "log_file": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live llama-server bottleneck diagnosis")
    parser.add_argument(
        "--only", nargs="*", choices=[c["name"] for c in CONFIGS],
        help="run only selected configurations",
    )
    parser.add_argument(
        "--port-base", type=int, default=8090, help="first HTTP port (one per config)"
    )
    args = parser.parse_args()

    if not SERVER.exists() or not MODEL.exists():
        print("[ERROR] local llama-server or GGUF missing; no downloads will be made.")
        sys.exit(1)

    RESULTS.mkdir(parents=True, exist_ok=True)
    vm = psutil.virtual_memory()
    print("=== Phase 8 live bottleneck diagnosis ===")
    print(f"GGUF file     : {MODEL.name}")
    print(f"GGUF size     : {MODEL.stat().st_size / 1024 ** 3:.2f} GiB")
    print(f"Quantization  : {MODEL.name.split('UD-')[-1].split('-')[0] if 'UD-' in MODEL.name else 'unknown'}")
    print(f"Free RAM      : {vm.available / 1024 ** 3:.2f} GiB / {vm.total / 1024 ** 3:.2f} GiB")
    print(f"llama-server  : {SERVER.name} (local, already installed)")

    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "live llama-server b13002 runs on this host; no model or toolkit downloads",
        "model": str(MODEL),
        "model_size_gib": round(MODEL.stat().st_size / 1024 ** 3, 2),
        "free_ram_gib_before": round(vm.available / 1024 ** 3, 2),
        "results": [],
    }

    selected = [c for c in CONFIGS if not args.only or c["name"] in args.only]
    for index, config in enumerate(selected):
        port = args.port_base if len(selected) == 1 else args.port_base + CONFIGS.index(config)
        log_path = RESULTS / f"diagnose_{config['name']}.log"
        try:
            row = run_config(port, config, log_path)
        except Exception as exc:
            row = {"name": config["name"], "error": str(exc), "extra_flags": config["extra"]}
        payload["results"].append(row)
        OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"[{row['name']}] prefill={row.get('prompt_eval_tok_s')} tok/s "
            f"decode={row.get('eval_tok_s')} tok/s "
            f"offload={row.get('offloaded_layers')} "
            f"cache_hit={(row.get('moe_cache') or {}).get('hit_rate_pct')}"
        )

    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
