"""VRAM-resident REAP model benchmark + telemetry harness (Wall 2).

Measures Dedicated VRAM (10 Hz nvidia-smi), Windows WDDM Shared GPU Memory
(Get-Counter), Host RAM (psutil), and real wall-clock decode tok/s across
contexts (4K, 32K, 128K, 1M) and speculative decoding modes for M=104 / M=96
REAP-sliced Qwen4 GGUFs.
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
from typing import Any

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
LLAMA_DIR = ROOT / "tools" / "llama"
LLAMA_BENCH = LLAMA_DIR / "llama-bench.exe"
LLAMA_SERVER = LLAMA_DIR / "llama-server.exe"
REAP_DIR = ROOT / "tools" / "models" / "reap"
RESULTS_DIR = ROOT / "benchmarks" / "results"

VRAM_SPILLOVER_CAP_MIB = 5734.4  # 5.6 GiB safety ceiling before WDDM spillover
SHARED_GROWTH_WARN_MIB = 64.0

PROMPT_EVAL_RE = re.compile(
    r"prompt eval time =\s*([\d.]+)\s*ms /\s*(\d+)\s*tokens\s*\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second"
)
DECODE_EVAL_RE = re.compile(
    r"(?<!prompt )eval time =\s*([\d.]+)\s*ms /\s*(\d+)\s*tokens\s*\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second"
)
OFFLOAD_RE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
DRAFT_ACC_RE = re.compile(r"draft acceptance\s*=\s*([\d.]+)")
CUDA_BUF_RE = re.compile(r"CUDA0\s+model buffer size\s*=\s*([\d.]+)\s*MiB")
CPU_BUF_RE = re.compile(r"CPU_Mapped\s+model buffer size\s*=\s*([\d.]+)\s*MiB")


def sample_nvidia_once() -> dict[str, float]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    ).strip().splitlines()[0]
    used, total, util = [float(x.strip()) for x in out.split(",")[:3]]
    return {"used_mib": used, "total_mib": total, "gpu_util_pct": util}


def sample_wddm_once() -> tuple[float, float]:
    if os.name != "nt":
        return 0.0, 0.0
    script = (
        "$p = Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage', "
        "'\\GPU Adapter Memory(*)\\Dedicated Usage'; "
        "$s = ($p.CounterSamples | Where-Object {$_.Path -like '*Shared Usage*'} | "
        "Measure-Object -Property CookedValue -Sum).Sum; "
        "$d = ($p.CounterSamples | Where-Object {$_.Path -like '*Dedicated Usage*'} | "
        "Measure-Object -Property CookedValue -Sum).Sum; "
        "Write-Output (\"{0:F2} {1:F2}\" -f ($s/1MB), ($d/1MB))"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", script], text=True, timeout=8
        ).strip().split()
        return float(out[0]), float(out[1])
    except Exception:
        return 0.0, 0.0


class TelemetryMonitor:
    """10 Hz nvidia-smi + psutil RAM + 1 Hz WDDM Shared GPU Memory monitor."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.vram_samples: list[dict[str, float]] = []
        self.wddm_samples: list[dict[str, float]] = []
        self.baseline_shared_mb, self.baseline_wddm_ded_mb = sample_wddm_once()
        self._nv_proc: subprocess.Popen[str] | None = None
        self._wddm_proc: subprocess.Popen[str] | None = None
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        self._nv_proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "100",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        t_nv = threading.Thread(target=self._read_nvidia, daemon=True)
        t_nv.start()
        self._threads.append(t_nv)

        if os.name == "nt":
            ps_script = (
                "while ($true) { "
                "$p = Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage', "
                "'\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue; "
                "if ($p) { "
                "$s = ($p.CounterSamples | Where-Object {$_.Path -like '*Shared Usage*'} | "
                "Measure-Object -Property CookedValue -Sum).Sum; "
                "$d = ($p.CounterSamples | Where-Object {$_.Path -like '*Dedicated Usage*'} | "
                "Measure-Object -Property CookedValue -Sum).Sum; "
                "Write-Output (\"{0:F2} {1:F2}\" -f ($s/1MB), ($d/1MB)) "
                "} }"
            )
            self._wddm_proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_script],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            t_w = threading.Thread(target=self._read_wddm, daemon=True)
            t_w.start()
            self._threads.append(t_w)

    def _read_nvidia(self) -> None:
        assert self._nv_proc and self._nv_proc.stdout
        for line in self._nv_proc.stdout:
            if self._stop.is_set():
                break
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) < 3:
                continue
            try:
                used, total, util = float(parts[0]), float(parts[1]), float(parts[2])
            except ValueError:
                continue
            vm = psutil.virtual_memory()
            with self._lock:
                self.vram_samples.append(
                    {
                        "t": round(time.perf_counter(), 3),
                        "used_mib": used,
                        "total_mib": total,
                        "gpu_util_pct": util,
                        "ram_used_gb": round((vm.total - vm.available) / (1024**3), 3),
                        "ram_avail_gb": round(vm.available / (1024**3), 3),
                    }
                )

    def _read_wddm(self) -> None:
        assert self._wddm_proc and self._wddm_proc.stdout
        for line in self._wddm_proc.stdout:
            if self._stop.is_set():
                break
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            try:
                shared_mb, ded_mb = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            with self._lock:
                self.wddm_samples.append(
                    {"shared_mb": shared_mb, "dedicated_mb": ded_mb}
                )

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        for proc in (self._nv_proc, self._wddm_proc):
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
        for t in self._threads:
            t.join(timeout=2)

        with self._lock:
            vs = list(self.vram_samples)
            ws = list(self.wddm_samples)

        if not vs:
            snap = sample_nvidia_once()
            vm = psutil.virtual_memory()
            vs = [
                {
                    "used_mib": snap["used_mib"],
                    "total_mib": snap["total_mib"],
                    "gpu_util_pct": snap["gpu_util_pct"],
                    "ram_used_gb": round((vm.total - vm.available) / (1024**3), 3),
                    "ram_avail_gb": round(vm.available / (1024**3), 3),
                }
            ]
        end_shared, end_ded = sample_wddm_once()
        ws.append({"shared_mb": end_shared, "dedicated_mb": end_ded})

        peak_vram_mib = max(s["used_mib"] for s in vs)
        peak_shared_mb = max((w["shared_mb"] for w in ws), default=self.baseline_shared_mb)
        shared_growth_mb = max(0.0, peak_shared_mb - self.baseline_shared_mb)
        peak_ram_used_gb = max(s["ram_used_gb"] for s in vs)
        min_ram_avail_gb = min(s["ram_avail_gb"] for s in vs)

        spillover_vram = peak_vram_mib > VRAM_SPILLOVER_CAP_MIB
        spillover_shared = shared_growth_mb > SHARED_GROWTH_WARN_MIB
        return {
            "sample_count_10hz": len(vs),
            "wddm_sample_count": len(ws),
            "peak_dedicated_vram_mib": round(peak_vram_mib, 1),
            "peak_dedicated_vram_gib": round(peak_vram_mib / 1024.0, 3),
            "total_vram_mib": vs[0]["total_mib"],
            "peak_gpu_util_pct": max(s["gpu_util_pct"] for s in vs),
            "baseline_shared_gpu_memory_mb": round(self.baseline_shared_mb, 2),
            "peak_shared_gpu_memory_mb": round(peak_shared_mb, 2),
            "shared_gpu_memory_growth_mb": round(shared_growth_mb, 2),
            "peak_ram_used_gb": round(peak_ram_used_gb, 3),
            "min_ram_avail_gb": round(min_ram_avail_gb, 3),
            "spillover_detected": bool(spillover_vram or spillover_shared),
            "spillover_reason": (
                f"Dedicated VRAM {peak_vram_mib:.1f} MiB > {VRAM_SPILLOVER_CAP_MIB:.1f} MiB"
                if spillover_vram
                else (
                    f"Shared GPU Memory grew by {shared_growth_mb:.1f} MiB"
                    if spillover_shared
                    else "none"
                )
            ),
        }


def find_reap_models() -> list[Path]:
    if not REAP_DIR.exists():
        return []
    files = sorted(REAP_DIR.glob("*.gguf"))
    # For sharded GGUFs keep only -00001-of-*, plus unsharded GGUFs
    out: list[Path] = []
    for f in files:
        if "-00002-of-" in f.name or re.search(r"-0000[2-9]-of-", f.name):
            continue
        out.append(f)
    return out


def make_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = str(LLAMA_DIR) + os.pathsep + env.get("PATH", "")
    return env


def run_llama_bench_arm(
    model: Path,
    depth: int,
    n_prompt: int,
    n_gen: int,
    kv_type: str,
    reps: int,
) -> dict[str, Any]:
    cmd = [
        str(LLAMA_BENCH),
        "-m",
        str(model),
        "-ngl",
        "99",
        "-ncmoe",
        "0",
        "-fa",
        "on",
        "-ot",
        "per_layer_token_embd=CPU;token_embd=CPU",
        "-lm",
        "mmap",
        "-lzm",
        "on",
        "-ctk",
        kv_type,
        "-ctv",
        kv_type,
        "-p",
        str(n_prompt),
        "-n",
        str(n_gen),
        "-d",
        str(depth),
        "-r",
        str(reps),
        "-o",
        "json",
    ]
    mon = TelemetryMonitor()
    mon.start()
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=make_env(),
        capture_output=True,
        text=True,
        timeout=1800,
    )
    elapsed = time.perf_counter() - t0
    telemetry = mon.stop()
    parsed = None
    if proc.returncode == 0:
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError:
            parsed = None
    return {
        "engine": "llama-bench",
        "model": str(model),
        "depth": depth,
        "n_prompt": n_prompt,
        "n_gen": n_gen,
        "kv_type": kv_type,
        "returncode": proc.returncode,
        "wall_s": round(elapsed, 3),
        "bench_records": parsed,
        "stderr_tail": proc.stderr[-1200:] if proc.returncode != 0 else "",
        "telemetry": telemetry,
    }


def make_nonrepeating_prompt(target_words: int) -> str:
    # Deterministic varied prose/code blocks to prevent KV/ngram trivial repetition
    chunks = []
    for i in range(max(1, target_words // 18)):
        chunks.append(
            f"Record {i}: module_{i % 37} processed {i * 13 + 7} frames with checksum 0x{(i * 2654435761) & 0xFFFF:04x}. "
        )
    return "".join(chunks)


def run_llama_server_arm(
    model: Path,
    ctx: int,
    max_tokens: int,
    kv_type: str,
    spec_type: str,
    spec_draft_n_max: int,
    draft_model: str | None,
    port: int,
    log_path: Path,
    prompt_words: int,
    no_kv_offload: bool = False,
    extra_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    cmd = [
        str(LLAMA_SERVER),
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(ctx),
        "-np",
        "1",
        "-t",
        "8",
        "-ngl",
        "99",
        "-ncmoe",
        "0",
        "-fit",
        "off",
        "-fa",
        "on",
        "--load-mode",
        "mmap",
        "--lazy-mode",
        "on",
        "-ot",
        "per_layer_token_embd=CPU,token_embd=CPU",
        "--cache-type-k",
        kv_type,
        "--cache-type-v",
        kv_type,
        "-b",
        "1024",
        "-ub",
        "512",
        "--jinja",
        "-lv",
        "4",
        "--spec-type",
        spec_type,
    ]
    if spec_type != "none":
        cmd.extend(["--spec-draft-n-max", str(spec_draft_n_max)])
    if draft_model:
        cmd.extend(["--spec-draft-model", draft_model])
    if no_kv_offload:
        cmd.append("-nkvo")
    if extra_args:
        cmd.extend(extra_args)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    mon = TelemetryMonitor()
    mon.start()
    creation = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    first_tok_s = None
    decode_wall_s = None
    total_wall_s = None
    usage: dict[str, Any] = {}
    text_out = ""
    error_msg = None

    env = make_env()
    if extra_env:
        env.update(extra_env)
    with log_path.open("wb") as log_f:
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            cwd=str(ROOT),
            env=env,
            creationflags=creation,
        )
        try:
            ready = False
            for _ in range(360):
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError("llama-server health timeout")

            prompt = (
                make_nonrepeating_prompt(prompt_words)
                + "\nSummarize the highest checksum record and write a short Python verification snippet."
            )
            payload = {
                "model": str(model),
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False},
            }
            t_req = time.perf_counter()
            t_first = None
            chunks: list[str] = []
            with httpx.stream(
                "POST",
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json=payload,
                timeout=1800,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if raw == "[DONE]":
                        break
                    evt = json.loads(raw)
                    if evt.get("usage"):
                        usage = evt["usage"]
                    choices = evt.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                        if piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                                first_tok_s = round(t_first - t_req, 3)
                            chunks.append(piece)
            t_end = time.perf_counter()
            total_wall_s = round(t_end - t_req, 3)
            if t_first is not None:
                decode_wall_s = round(max(1e-6, t_end - t_first), 4)
            text_out = "".join(chunks)
        except Exception as exc:
            error_msg = str(exc)
        finally:
            if proc.poll() is None:
                if hasattr(signal, "CTRL_BREAK_EVENT") and creation:
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()

    telemetry = mon.stop()
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    pm = PROMPT_EVAL_RE.findall(log_text)
    dm = DECODE_EVAL_RE.findall(log_text)
    off = OFFLOAD_RE.search(log_text)
    acc = DRAFT_ACC_RE.search(log_text)
    cuda_bufs = [float(x) for x in CUDA_BUF_RE.findall(log_text)]
    cpu_bufs = [float(x) for x in CPU_BUF_RE.findall(log_text)]

    comp_toks = int(usage.get("completion_tokens") or 0)
    wall_decode_tps = (
        round(comp_toks / decode_wall_s, 3)
        if (comp_toks > 1 and decode_wall_s)
        else None
    )

    return {
        "engine": "llama-server",
        "model": str(model),
        "ctx": ctx,
        "kv_type": kv_type,
        "spec_type": spec_type,
        "spec_draft_n_max": spec_draft_n_max,
        "error": error_msg,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": comp_toks,
        "ttft_s": first_tok_s,
        "decode_wall_s": decode_wall_s,
        "total_wall_s": total_wall_s,
        "wall_decode_tok_s": wall_decode_tps,
        "server_prompt_tok_s": float(pm[-1][3]) if pm else None,
        "server_decode_tok_s": float(dm[-1][3]) if dm else None,
        "draft_acceptance": float(acc.group(1)) if acc else None,
        "offloaded_layers": f"{off.group(1)}/{off.group(2)}" if off else None,
        "cuda_model_buf_mib": sum(cuda_bufs) if cuda_bufs else None,
        "cpu_mapped_bufs_mib": cpu_bufs,
        "output_chars": len(text_out),
        "output_head": text_out[:160].replace("\n", " "),
        "telemetry": telemetry,
        "log_file": str(log_path),
    }


def run_kernel_bench() -> dict[str, Any]:
    stream_exe = ROOT / "engine" / "build" / "stream_peak.exe"
    v2_exe = ROOT / "engine" / "build" / "lod_bitplane_gemv_opt_bench.exe"
    v3_exe = ROOT / "engine" / "kernels" / "lod_bitplane_gemv_v3_bench.exe"
    out: dict[str, Any] = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "measured on local RTX 3050 6GB Laptop (sm_86)",
        "runs": {},
    }
    for name, exe in (("stream_peak", stream_exe), ("v2_opt", v2_exe), ("v3_u4_fused_batched", v3_exe)):
        if not exe.exists():
            out["runs"][name] = {"missing": str(exe)}
            continue
        p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=180)
        out["runs"][name] = {
            "returncode": p.returncode,
            "stdout_lines": p.stdout.splitlines(),
            "stderr_tail": p.stderr[-500:] if p.stderr else "",
        }
    k_path = RESULTS_DIR / "cuda_kernel_v3_latest.json"
    k_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_colibri_arm(
    colibri_model_dir: Path,
    ctx: int,
    max_tokens: int,
    port: int,
    log_path: Path,
    prompt_words: int,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    coli_dir = ROOT / "tools" / "colibri" / "release" / "cuda"
    coli_script = coli_dir / "coli"
    cmd = [
        sys.executable,
        str(coli_script),
        "serve",
        "--model",
        str(colibri_model_dir),
        "--ctx",
        str(ctx),
        "--port",
        str(port),
        "--gpu",
        "auto",
    ]
    env = os.environ.copy()
    env["PATH"] = str(coli_dir) + os.pathsep + env.get("PATH", "")
    env.setdefault("Q38_KV_COMPACT", "1")
    if extra_env:
        env.update(extra_env)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    mon = TelemetryMonitor()
    mon.start()
    creation = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    first_tok_s = None
    decode_wall_s = None
    total_wall_s = None
    usage: dict[str, Any] = {}
    text_out = ""
    error_msg = None

    with log_path.open("wb") as log_f:
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            cwd=str(coli_dir),
            env=env,
            creationflags=creation,
        )
        try:
            ready = False
            for _ in range(360):
                if proc.poll() is not None:
                    raise RuntimeError(f"colibri exited early rc={proc.returncode}")
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                        ready = True
                        break
                except Exception:
                    try:
                        if httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=2).status_code == 200:
                            ready = True
                            break
                    except Exception:
                        pass
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError("colibri health timeout")

            prompt = (
                make_nonrepeating_prompt(prompt_words)
                + "\nSummarize the highest checksum record and write a short Python verification snippet."
            )
            payload = {
                "model": colibri_model_dir.name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
            }
            t_req = time.perf_counter()
            t_first = None
            chunks: list[str] = []
            with httpx.stream(
                "POST",
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json=payload,
                timeout=1800,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if raw == "[DONE]":
                        break
                    evt = json.loads(raw)
                    if evt.get("usage"):
                        usage = evt["usage"]
                    choices = evt.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                        if piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                                first_tok_s = round(t_first - t_req, 3)
                            chunks.append(piece)
            t_end = time.perf_counter()
            total_wall_s = round(t_end - t_req, 3)
            if t_first is not None:
                decode_wall_s = round(max(1e-6, t_end - t_first), 4)
            text_out = "".join(chunks)
        except Exception as exc:
            error_msg = str(exc)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()

    telemetry = mon.stop()
    comp_toks = int(usage.get("completion_tokens") or 0)
    wall_decode_tps = (
        round(comp_toks / decode_wall_s, 3)
        if (comp_toks > 1 and decode_wall_s)
        else None
    )
    return {
        "engine": "colibri",
        "model": str(colibri_model_dir),
        "ctx": ctx,
        "error": error_msg,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": comp_toks,
        "ttft_s": first_tok_s,
        "decode_wall_s": decode_wall_s,
        "total_wall_s": total_wall_s,
        "wall_decode_tok_s": wall_decode_tps,
        "output_chars": len(text_out),
        "output_head": text_out[:160].replace("\n", " "),
        "telemetry": telemetry,
        "log_file": str(log_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark REAP-sliced Qwen4 GGUFs in 100% VRAM")
    ap.add_argument("--model", type=Path, help="GGUF path (or use --auto to scan tools/models/reap/)")
    ap.add_argument("--colibri-model", type=Path, default=ROOT / "tools" / "models" / "qwen4-colibri")
    ap.add_argument("--auto", action="store_true", help="Auto-discover M=104/M=96 GGUFs under tools/models/reap/")
    ap.add_argument("--mode", choices=["server", "bench", "both", "kernel", "colibri"], default="server")
    ap.add_argument("--contexts", default="4096,32768,131072,1048576")
    ap.add_argument("--kv-type", default="q4_0")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--prompt-words", type=int, default=180)
    ap.add_argument("--spec-types", default="none")
    ap.add_argument("--spec-draft-n-max", default="3")
    ap.add_argument("--draft-model", default=None)
    ap.add_argument("--no-kv-offload", action="store_true")
    ap.add_argument("--extra-args", default="", help="Comma-separated extra flags for llama-server")
    ap.add_argument("--extra-env", default="", help="Comma-separated KEY=VAL env overrides")
    ap.add_argument("--port-base", type=int, default=8140)
    ap.add_argument("--tag", default="latest")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "kernel":
        res = run_kernel_bench()
        print("Saved", RESULTS_DIR / "cuda_kernel_v3_latest.json")
        return 0

    contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    extra_env: dict[str, str] = {}
    for kv in [x.strip() for x in args.extra_env.split(",") if "=" in x]:
        k, v = kv.split("=", 1)
        extra_env[k.strip()] = v.strip()
    extra_args = [x for x in args.extra_args.split() if x] if args.extra_args else []

    out_path = RESULTS_DIR / f"bench_reap_vram_{args.tag}.json"
    if args.mode == "colibri":
        report: dict[str, Any] = {
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "vram_spillover_cap_mib": VRAM_SPILLOVER_CAP_MIB,
            "models": [str(args.colibri_model)],
            "runs": [],
        }
        port = args.port_base
        for ctx in contexts:
            log_p = RESULTS_DIR / f"colibri_reap_c{ctx}_{args.tag}.log"
            res = run_colibri_arm(args.colibri_model, ctx, args.max_tokens, port, log_p, args.prompt_words, extra_env)
            port += 1
            report["runs"].append(res)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"[colibri] ctx={ctx} wall_tps={res['wall_decode_tok_s']} vram_peak={res['telemetry']['peak_dedicated_vram_mib']}", flush=True)
        print(f"Saved {out_path}")
        return 0

    models: list[Path] = []
    if args.model:
        models = [args.model]
    else:
        models = find_reap_models()

    if not models:
        print(f"[ERROR] No REAP models found in {REAP_DIR} and --model not given.", file=sys.stderr)
        return 2

    spec_types = [x.strip() for x in args.spec_types.split(",") if x.strip()]
    draft_ns = [int(x.strip()) for x in args.spec_draft_n_max.split(",") if x.strip()]

    report = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "vram_spillover_cap_mib": VRAM_SPILLOVER_CAP_MIB,
        "models": [str(m) for m in models],
        "runs": [],
    }

    port = args.port_base
    for model in models:
        m_tag = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model.stem)
        if args.mode in ("bench", "both"):
            for d in contexts:
                res = run_llama_bench_arm(model, d, 128, args.max_tokens, args.kv_type, 3)
                report["runs"].append(res)
                out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                tel = res["telemetry"]
                print(
                    f"[bench] {model.name} depth={d} rc={res['returncode']} "
                    f"vram_peak={tel['peak_dedicated_vram_mib']} MiB "
                    f"shared_growth={tel['shared_gpu_memory_growth_mb']} MiB "
                    f"spillover={tel['spillover_detected']}",
                    flush=True,
                )

        if args.mode in ("server", "both"):
            for ctx in contexts:
                for sp in spec_types:
                    ns = [3] if sp == "none" else draft_ns
                    for nmax in ns:
                        log_p = RESULTS_DIR / f"reap_{m_tag}_c{ctx}_{sp}_n{nmax}_{args.tag}.log"
                        res = run_llama_server_arm(
                            model=model,
                            ctx=ctx,
                            max_tokens=args.max_tokens,
                            kv_type=args.kv_type,
                            spec_type=sp,
                            spec_draft_n_max=nmax,
                            draft_model=args.draft_model,
                            port=port,
                            log_path=log_p,
                            prompt_words=args.prompt_words,
                            no_kv_offload=args.no_kv_offload,
                            extra_args=extra_args,
                            extra_env=extra_env,
                        )
                        port += 1
                        report["runs"].append(res)
                        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                        tel = res["telemetry"]
                        print(
                            f"[server] {model.name} ctx={ctx} spec={sp}(n={nmax}) "
                            f"wall_tps={res['wall_decode_tok_s']} srv_tps={res['server_decode_tok_s']} "
                            f"vram_peak={tel['peak_dedicated_vram_mib']} MiB "
                            f"shared_growth={tel['shared_gpu_memory_growth_mb']} MiB "
                            f"spillover={tel['spillover_detected']}",
                            flush=True,
                        )

    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
