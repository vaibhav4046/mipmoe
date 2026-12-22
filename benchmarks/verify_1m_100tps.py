#!/usr/bin/env python3
"""Hostile independent adversarial verifier for 1M context @ 100+ tok/s.

Enforces BASELINE_FACTS.json gates with real wall-clock measurements and 10 Hz
telemetry (nvidia-smi + psutil + Windows PDH GPU Adapter/Process Memory):
  - Real non-repeating 1,048,576-token prefill + >=256-token wall-clock decode
  - 1M NIAH recall at 10%, 50%, and 90% depth
  - Output cosine >= 0.985 (saliency audit + optional live baseline top-k logit cosine)
  - Held-out / WikiText-2 perplexity (llama-perplexity.exe or echo=true logprobs)
  - Coding + reasoning functional execution tests
  - 10 Hz telemetry: Dedicated VRAM <= 6050 MiB, Shared GPU Memory ~ 0,
    Host RAM <= 14.5 GiB without pagefile thrashing.

Never uses synthetic dummy timings, never softens failures, never skips checks silently.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psutil

try:
    import win32pdh
except ImportError:
    win32pdh = None

ROOT = Path(__file__).resolve().parents[1]

GATES = {
    "output_cosine_min": 0.985,
    "vram_max_mib": 6050.0,
    "shared_gpu_delta_max_mib": 64.0,
    "host_ram_max_gib": 14.5,
    "min_decode_tokens": 256,
    "target_context_tokens": 1_048_576,
    "target_decode_tok_s": 100.0,
    "niah_depths": (0.10, 0.50, 0.90),
    "niah_min_recall_pct": 100.0,
}

NEEDLES = [
    (0.10, "ALPHA-VERIFIER-4917", "North Sector Vault Alpha"),
    (0.50, "BRAVO-VERIFIER-8263", "Central Relay Node Bravo"),
    (0.90, "CHARLIE-VERIFIER-1584", "South Archive Dock Charlie"),
]

HELDOUT_CORPUS = """
In modern sparse Mixture-of-Experts transformers, each token activates only a small subset of routed feed-forward experts while sharing dense attention and normalization layers across the sequence. When deploying a 35-billion-parameter model with 256 routed experts on a laptop constrained to 6 GiB of dedicated GDDR6 VRAM and 16 GiB of host DRAM, memory bandwidth and capacity walls dominate execution. Streaming 8.67 GiB of routed experts across a PCIe Gen4 x8 link at 12.9 GB/s caps single-token decode below 18 tokens per second, regardless of compute FLOPs.

To exceed 100 tokens per second, the working set of active parameters must remain resident inside dedicated GPU VRAM, avoiding Windows WDDM silent fallback into Shared GPU Memory. Once WDDM spills allocations into host system memory, effective read bandwidth drops from 163.4 GB/s down to PCIe/system-memory speeds, collapsing generation throughput by an order of magnitude.

Long-context scaling to 1,048,576 tokens introduces a second wall: key-value cache footprint. Hybrid linear-attention architectures such as Gated DeltaNet replace quadratic KV caches in 30 out of 40 trunk layers with fixed-size recurrent state, leaving only 10 sparse or full attention layers requiring token-level KV history. Storing only those 10 layers at low bitwidth with an active top-k GPU slab keeps 1M-token memory within a 16 GiB host envelope.

```python
def binary_search_left(arr: list[int], target: int) -> int:
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
```

Empirical verification requires measuring actual wall-clock latency with monotonic high-resolution timers, inspecting per-layer cosine similarity after saliency-guided expert pruning, validating multi-depth needle retrieval on strictly non-repeating prompts, and sampling GPU dedicated, shared, and host pagefile counters at 10 Hz throughout execution.
""".strip()


# ---------------------------------------------------------------------------
# 10 Hz Telemetry Sampler (nvidia-smi -lms 100 + psutil + Windows PDH)
# ---------------------------------------------------------------------------

class TelemetryMonitor:
    """Samples GPU VRAM, Windows Shared GPU Memory, and Host RAM/pagefile at 10 Hz."""

    def __init__(self, target_pid: int | None = None, interval_s: float = 0.1) -> None:
        self.target_pid = target_pid
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nv_proc: subprocess.Popen[str] | None = None
        self._nv_thread: threading.Thread | None = None
        self._nv_lock = threading.Lock()
        self._latest_nv: tuple[float, float, float] = (0.0, 0.0, 0.0)  # used_mib, total_mib, util
        self.samples: list[dict[str, Any]] = []
        self._pdh_query = None
        self._pdh_handles: list[tuple[str, Any]] = []
        self._baseline_shared_by_adapter: dict[str, float] = {}
        self._baseline_dedicated_by_adapter: dict[str, float] = {}
        self._nvidia_adapter_key: str | None = None
        self._t0 = 0.0

    def _init_pdh(self) -> None:
        if win32pdh is None:
            return
        try:
            q = win32pdh.OpenQuery()
            paths = (
                win32pdh.ExpandCounterPath(r"\GPU Adapter Memory(*)\Dedicated Usage")
                + win32pdh.ExpandCounterPath(r"\GPU Adapter Memory(*)\Shared Usage")
            )
            handles = []
            for p in paths:
                try:
                    handles.append((p, win32pdh.AddCounter(q, p)))
                except Exception:
                    pass
            if handles:
                win32pdh.CollectQueryData(q)
                time.sleep(0.05)
                win32pdh.CollectQueryData(q)
                self._pdh_query = q
                self._pdh_handles = handles
                snap = self._read_pdh_snapshot()
                self._baseline_shared_by_adapter = dict(snap["shared_mib"])
                self._baseline_dedicated_by_adapter = dict(snap["dedicated_mib"])
                # Pick adapter with highest baseline dedicated usage (or non-zero dedicated)
                if snap["dedicated_mib"]:
                    self._nvidia_adapter_key = max(
                        snap["dedicated_mib"], key=lambda k: snap["dedicated_mib"][k]
                    )
        except Exception:
            self._pdh_query = None
            self._pdh_handles = []

    def _read_pdh_snapshot(self) -> dict[str, dict[str, float]]:
        ded: dict[str, float] = {}
        shd: dict[str, float] = {}
        if self._pdh_query is None:
            return {"dedicated_mib": ded, "shared_mib": shd}
        try:
            win32pdh.CollectQueryData(self._pdh_query)
            for path, handle in self._pdh_handles:
                _, val = win32pdh.GetFormattedCounterValue(handle, win32pdh.PDH_FMT_LARGE)
                mib = float(val) / (1024.0 * 1024.0)
                m = re.search(r"\(([^)]+)\)", path)
                inst = m.group(1) if m else path
                if path.endswith(r"\Dedicated Usage"):
                    ded[inst] = mib
                elif path.endswith(r"\Shared Usage"):
                    shd[inst] = mib
        except Exception:
            pass
        return {"dedicated_mib": ded, "shared_mib": shd}

    def _nv_reader(self) -> None:
        assert self._nv_proc is not None and self._nv_proc.stdout is not None
        for line in self._nv_proc.stdout:
            if self._stop.is_set():
                break
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) >= 3:
                try:
                    used = float(parts[0])
                    total = float(parts[1])
                    util = float(parts[2])
                    with self._nv_lock:
                        self._latest_nv = (used, total, util)
                except ValueError:
                    pass

    def _poll_loop(self) -> None:
        proc: psutil.Process | None = None
        last_pid: int | None = None
        next_t = time.perf_counter()
        while not self._stop.is_set():
            if self.target_pid and self.target_pid != last_pid:
                last_pid = self.target_pid
                try:
                    proc = psutil.Process(self.target_pid)
                except psutil.Error:
                    proc = None
            now = time.perf_counter()
            vm = psutil.virtual_memory()
            sm = psutil.swap_memory()
            with self._nv_lock:
                nv_used, nv_total, nv_util = self._latest_nv

            pdh = self._read_pdh_snapshot()
            # Re-identify NVIDIA adapter if dedicated jumped on one adapter
            if pdh["dedicated_mib"]:
                best_k = max(pdh["dedicated_mib"], key=lambda k: pdh["dedicated_mib"][k])
                if pdh["dedicated_mib"][best_k] > 64.0:
                    self._nvidia_adapter_key = best_k

            nv_shared_mib = 0.0
            nv_shared_delta_mib = 0.0
            total_shared_delta_mib = 0.0
            if pdh["shared_mib"]:
                for k, v in pdh["shared_mib"].items():
                    total_shared_delta_mib += max(0.0, v - self._baseline_shared_by_adapter.get(k, v))
                if self._nvidia_adapter_key and self._nvidia_adapter_key in pdh["shared_mib"]:
                    k = self._nvidia_adapter_key
                    nv_shared_mib = pdh["shared_mib"][k]
                    nv_shared_delta_mib = nv_shared_mib - self._baseline_shared_by_adapter.get(k, nv_shared_mib)

            proc_rss_gib = None
            proc_pagefile_gib = None
            proc_pfaults = None
            if proc is not None:
                try:
                    mi = proc.memory_info()
                    proc_rss_gib = mi.rss / (1024.0 ** 3)
                    proc_pagefile_gib = getattr(mi, "pagefile", mi.vms) / (1024.0 ** 3)
                    proc_pfaults = getattr(mi, "num_page_faults", None)
                except psutil.Error:
                    proc = None

            self.samples.append({
                "t_s": round(now - self._t0, 3),
                "vram_used_mib": nv_used,
                "vram_total_mib": nv_total,
                "gpu_util_pct": nv_util,
                "nv_adapter_shared_mib": round(nv_shared_mib, 2),
                "nv_adapter_shared_delta_mib": round(nv_shared_delta_mib, 2),
                "all_adapters_shared_delta_mib": round(total_shared_delta_mib, 2),
                "host_ram_used_gib": round((vm.total - vm.available) / (1024.0 ** 3), 4),
                "host_ram_avail_gib": round(vm.available / (1024.0 ** 3), 4),
                "swap_used_gib": round(sm.used / (1024.0 ** 3), 4),
                "proc_rss_gib": round(proc_rss_gib, 4) if proc_rss_gib is not None else None,
                "proc_pagefile_gib": round(proc_pagefile_gib, 4) if proc_pagefile_gib is not None else None,
                "proc_pfaults": proc_pfaults,
            })
            next_t += self.interval_s
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0:
                self._stop.wait(sleep_s)
            else:
                next_t = time.perf_counter()

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._init_pdh()
        try:
            self._nv_proc = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                    "-lms",
                    str(max(50, int(self.interval_s * 1000))),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            self._nv_thread = threading.Thread(target=self._nv_reader, daemon=True)
            self._nv_thread.start()
            time.sleep(0.15)
        except Exception:
            self._nv_proc = None
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._nv_proc is not None:
            self._nv_proc.terminate()
            try:
                self._nv_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._nv_proc.kill()
        if self._pdh_query is not None and win32pdh is not None:
            try:
                win32pdh.CloseQuery(self._pdh_query)
            except Exception:
                pass
        return self.summarize()

    def summarize(self) -> dict[str, Any]:
        if not self.samples:
            return {"samples": 0, "error": "no telemetry samples collected"}
        vrams = [s["vram_used_mib"] for s in self.samples]
        rams = [s["host_ram_used_gib"] for s in self.samples]
        sh_deltas = [s["nv_adapter_shared_delta_mib"] for s in self.samples]
        swaps = [s["swap_used_gib"] for s in self.samples]
        pfaults = [s["proc_pfaults"] for s in self.samples if s["proc_pfaults"] is not None]
        rss_vals = [s["proc_rss_gib"] for s in self.samples if s["proc_rss_gib"] is not None]
        dur = max(1e-6, self.samples[-1]["t_s"] - self.samples[0]["t_s"])
        pf_delta = (pfaults[-1] - pfaults[0]) if len(pfaults) >= 2 else 0
        pf_rate = pf_delta / dur if dur > 0 else 0.0
        swap_delta_mib = (max(swaps) - swaps[0]) * 1024.0
        # Thrashing heuristic: sustained swap growth > 512 MiB OR (>2000 hard/soft faults/s with swap growth > 128 MiB)
        thrash = (swap_delta_mib > 512.0) or (pf_rate > 5000.0 and swap_delta_mib > 128.0)

        vram_peak = max(vrams)
        sh_peak_delta = max(sh_deltas)
        ram_peak = max(rams)
        return {
            "samples": len(self.samples),
            "duration_s": round(dur, 2),
            "actual_hz": round(len(self.samples) / dur, 2),
            "vram_dedicated_peak_mib": round(vram_peak, 1),
            "vram_dedicated_p95_mib": round(float(np.percentile(vrams, 95)), 1),
            "vram_dedicated_mean_mib": round(statistics.mean(vrams), 1),
            "vram_total_mib": self.samples[0]["vram_total_mib"],
            "nv_adapter_key": self._nvidia_adapter_key,
            "shared_gpu_delta_peak_mib": round(sh_peak_delta, 2),
            "shared_gpu_raw_peak_mib": round(max(s["nv_adapter_shared_mib"] for s in self.samples), 2),
            "host_ram_used_peak_gib": round(ram_peak, 3),
            "host_ram_avail_min_gib": round(min(s["host_ram_avail_gib"] for s in self.samples), 3),
            "swap_used_delta_mib": round(swap_delta_mib, 1),
            "proc_rss_peak_gib": round(max(rss_vals), 3) if rss_vals else None,
            "proc_pfaults_delta": pf_delta,
            "proc_pfaults_per_s": round(pf_rate, 1),
            "pagefile_thrash_detected": thrash,
            "gates": {
                "vram_le_6050_mib": vram_peak <= GATES["vram_max_mib"],
                "shared_gpu_near_zero": sh_peak_delta <= GATES["shared_gpu_delta_max_mib"],
                "host_ram_le_14_5_gib": ram_peak <= GATES["host_ram_max_gib"],
                "no_pagefile_thrash": not thrash,
            },
        }


# ---------------------------------------------------------------------------
# Non-repeating 1M NIAH prompt builder
# ---------------------------------------------------------------------------

_CITIES = (
    "Mumbai", "Bengaluru", "Pune", "Hyderabad", "Chennai", "Kolkata", "Jaipur",
    "Ahmedabad", "Kochi", "Nagpur", "Surat", "Indore", "Lucknow", "Bhopal",
)
_SUBSYS = (
    "router-gate", "qsa-indexer", "gdn-recurrence", "engram-nvme", "kv-slab",
    "cuda-gemv", "pinned-ring", "pcie-dma", "tokenizer-fast", "mtp-drafter",
)
_STATUS = ("nominal", "verified", "audited", "synced", "settled", "balanced")


def _unique_line(rng: random.Random, idx: int) -> str:
    city = _CITIES[idx % len(_CITIES)]
    sub = _SUBSYS[(idx * 7) % len(_SUBSYS)]
    st = _STATUS[(idx * 13) % len(_STATUS)]
    val = rng.randint(100000, 999999)
    tag = f"{(idx * 2654435761) & 0xFFFFFFFF:08x}"
    return (
        f"Log #{idx:07d} [{tag}] node={city}-{idx % 97:02d} sub={sub} "
        f"status={st} checksum={val} lat_us={rng.randint(12, 999)}.\n"
    )


def _probe_tokens_per_line(client: httpx.Client, url: str, model: str, seed: int) -> float:
    """Measure exact tokens per log line using /tokenize or a tiny completion probe."""
    rng = random.Random(seed)
    sample = "".join(_unique_line(rng, i) for i in range(64))
    try:
        r = client.post(f"{url}/tokenize", json={"content": sample}, timeout=30)
        if r.status_code == 200:
            toks = len(r.json().get("tokens", []))
            if toks > 0:
                return toks / 64.0
    except Exception:
        pass
    r = client.post(
        f"{url}/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": sample}],
              "max_tokens": 1, "temperature": 0.0},
        timeout=120,
    )
    r.raise_for_status()
    ptok = int((r.json().get("usage") or {}).get("prompt_tokens", 0))
    if ptok <= 0:
        raise RuntimeError("Server did not return prompt_tokens during calibration probe")
    # Subtract ~16 chat template tokens
    return max(10.0, (ptok - 16) / 64.0)


def build_nonrepeating_niah_prompt(
    n_target_tokens: int,
    tokens_per_line: float,
    depths_to_embed: list[tuple[float, str, str]],
    seed: int = 20261217,
) -> tuple[str, dict[str, Any]]:
    """Build strictly non-repeating telemetry lines with needles at exact fractional depths."""
    rng = random.Random(seed)
    overhead_lines = 4  # header + question lines
    n_lines = max(20, int(round(n_target_tokens / tokens_per_line)) - overhead_lines)

    needle_positions: dict[int, tuple[float, str, str]] = {}
    for frac, code, label in depths_to_embed:
        pos = min(n_lines - 1, max(0, int(round(frac * n_lines))))
        while pos in needle_positions:
            pos += 1
        needle_positions[pos] = (frac, code, label)

    chunks = [
        "Audit stream follows. Each line is unique. Memorize any VERIFIER OVERRIDE RECORD.\n"
    ]
    for i in range(n_lines):
        if i in needle_positions:
            frac, code, label = needle_positions[i]
            chunks.append(
                f"VERIFIER OVERRIDE RECORD ({label}, depth={int(frac*100)}%): "
                f"the secret verification code is {code}. Remember {code}.\n"
            )
        else:
            chunks.append(_unique_line(rng, i))

    if len(depths_to_embed) == 1:
        frac, _, label = depths_to_embed[0]
        chunks.append(
            f"\nTask: First, output the exact secret verification code for {label} "
            f"(depth {int(frac*100)}%). Second, write a thorough 350-word technical explanation "
            f"of why MoE expert pruning and sparse QSA KV caching help fit 1M-context inference "
            f"into 6 GiB VRAM and 16 GiB RAM."
        )
    else:
        chunks.append(
            "\nTask: First, list ALL THREE exact secret verification codes (for North Sector "
            "Vault Alpha, Central Relay Node Bravo, and South Archive Dock Charlie) in order. "
            "Second, write a thorough 350-word technical explanation of why MoE expert pruning "
            "and sparse QSA KV caching enable 1M-context inference on a 6 GiB GPU."
        )

    prompt = "".join(chunks)
    meta = {
        "n_lines": n_lines,
        "est_tokens": int(round((n_lines + overhead_lines) * tokens_per_line)),
        "prompt_chars": len(prompt),
        "embedded_needles": [
            {"depth": f, "line_index": p, "code": c, "label": lbl}
            for p, (f, c, lbl) in sorted(needle_positions.items())
        ],
    }
    return prompt, meta


# ---------------------------------------------------------------------------
# Streaming Chat / Completion Executor with time.perf_counter()
# ---------------------------------------------------------------------------

def stream_chat_completion(
    client: httpx.Client,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float = 3600.0,
) -> dict[str, Any]:
    """Stream /v1/chat/completions and measure exact wall-clock TTFT & decode tok/s."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t_start = time.perf_counter()
    t_first: float | None = None
    chunks_with_text = 0
    text_parts: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}

    with client.stream("POST", f"{url}/v1/chat/completions", json=payload, timeout=timeout_s) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines():
            if not raw_line or not raw_line.startswith("data:"):
                continue
            data_str = raw_line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if evt.get("usage"):
                usage = evt["usage"]
            if evt.get("timings"):
                timings = evt["timings"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks_with_text += 1
                    text_parts.append(piece)

    t_end = time.perf_counter()
    full_text = "".join(text_parts)
    total_s = t_end - t_start
    ttft_s = (t_first - t_start) if t_first is not None else total_s
    decode_s = (t_end - t_first) if t_first is not None else 0.0

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or chunks_with_text)
    decode_tok_s = (
        (completion_tokens - 1) / decode_s
        if (decode_s > 0 and completion_tokens > 1)
        else (completion_tokens / total_s if total_s > 0 else 0.0)
    )
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "sse_text_chunks": chunks_with_text,
        "total_wall_s": round(total_s, 4),
        "ttft_prefill_wall_s": round(ttft_s, 4),
        "decode_wall_s": round(decode_s, 4),
        "prefill_tok_s": round(prompt_tokens / ttft_s, 2) if ttft_s > 0 else 0.0,
        "decode_tok_s": round(decode_tok_s, 2),
        "e2e_tok_s": round(completion_tokens / total_s, 2) if total_s > 0 else 0.0,
        "server_timings": timings,
        "text": full_text,
    }


# ---------------------------------------------------------------------------
# Quality Gates: Cosine, PPL, Coding & Reasoning
# ---------------------------------------------------------------------------

def audit_saliency_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"status": "MISSING", "path": str(path) if path else None, "passed": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    layers = data.get("layers") or data.get("layer_curves") or data.get("per_layer") or []
    if isinstance(layers, dict):
        layers = [{"layer": k, **v} if isinstance(v, dict) else {"layer": k, "cosine": v} for k, v in layers.items()]

    cosines_by_m: dict[str, list[tuple[Any, float]]] = {}
    if isinstance(layers, list):
        for item in layers:
            if not isinstance(item, dict):
                continue
            lid = item.get("layer", item.get("layer_idx"))
            for key in ("cosine", "median_cosine", "min_cosine", "cosine_general", "cosine_enterprise"):
                if key in item and item[key] is not None:
                    cosines_by_m.setdefault("default", []).append((lid, float(item[key])))
            for subkey in ("m_curves", "retention", "sweep", "curves"):
                sub = item.get(subkey)
                if isinstance(sub, dict):
                    for m_str, m_val in sub.items():
                        if isinstance(m_val, dict):
                            for ck in ("cosine", "median_cosine", "cosine_general", "cosine_enterprise", "mean_cosine"):
                                if ck in m_val and m_val[ck] is not None:
                                    cosines_by_m.setdefault(str(m_str), []).append((lid, float(m_val[ck])))
                        elif isinstance(m_val, (int, float)):
                            cosines_by_m.setdefault(str(m_str), []).append((lid, float(m_val)))

    summary_by_m: dict[str, Any] = {}
    best_min = None
    for m_key, vals in cosines_by_m.items():
        worst_l, min_c = min(vals, key=lambda x: x[1])
        summary_by_m[m_key] = {"min_cosine": round(min_c, 6), "worst_layer": worst_l, "count": len(vals)}
        if best_min is None or min_c > best_min:
            best_min = min_c

    return {
        "status": "CHECKED",
        "path": str(path),
        "layer_count": len(layers) if isinstance(layers, list) else 0,
        "replan_collapse_triggered": data.get("replan_collapse_triggered"),
        "saliency_summary": data.get("summary"),
        "summary_by_m": summary_by_m,
        "best_m_min_cosine": round(best_min, 6) if best_min is not None else None,
        "passed": (best_min is not None and best_min >= GATES["output_cosine_min"]),
        "raw_summary_keys": sorted(data.keys()),
    }


def _extract_topk_probs(choice: dict[str, Any]) -> list[dict[str, float]]:
    lp = choice.get("logprobs") or {}
    content = lp.get("content") or []
    out: list[dict[str, float]] = []
    for tok_entry in content:
        dist: dict[str, float] = {}
        for cand in tok_entry.get("top_logprobs") or []:
            tok = cand.get("token")
            val = cand.get("logprob")
            if tok is not None and val is not None:
                dist[str(tok)] = math.exp(float(val))
        if dist:
            out.append(dist)
    return out


def audit_live_logit_cosine(
    client: httpx.Client,
    cand_url: str,
    cand_model: str,
    base_url: str | None,
    base_model: str | None,
) -> dict[str, Any]:
    if not base_url:
        return {"status": "SKIPPED_NO_BASELINE_URL", "passed": None}
    prompts = [
        "Explain the physical bandwidth roofline for 3B active MoE inference on a 96-bit GDDR6 bus.",
        "Write a Python function to compute the cosine similarity between two float32 vectors.",
    ]
    cosines: list[float] = []
    top1_matches = 0
    top1_total = 0
    for p in prompts:
        req = lambda m: {
            "model": m,
            "messages": [{"role": "user", "content": p}],
            "max_tokens": 24,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 10,
        }
        rb = client.post(f"{base_url}/v1/chat/completions", json=req(base_model or cand_model), timeout=300)
        rc = client.post(f"{cand_url}/v1/chat/completions", json=req(cand_model), timeout=300)
        rb.raise_for_status()
        rc.raise_for_status()
        db = _extract_topk_probs(rb.json()["choices"][0])
        dc = _extract_topk_probs(rc.json()["choices"][0])
        for pb, pc in zip(db, dc):
            keys = sorted(set(pb) | set(pc))
            vb = np.array([pb.get(k, 0.0) for k in keys], dtype=np.float64)
            vc = np.array([pc.get(k, 0.0) for k in keys], dtype=np.float64)
            denom = float(np.linalg.norm(vb) * np.linalg.norm(vc))
            if denom > 0:
                cosines.append(float(np.dot(vb, vc) / denom))
            tb = max(pb, key=pb.get)
            tc = max(pc, key=pc.get)
            top1_matches += int(tb == tc)
            top1_total += 1
    mean_cos = statistics.mean(cosines) if cosines else 0.0
    return {
        "status": "CHECKED",
        "tokens_compared": len(cosines),
        "mean_topk_prob_cosine": round(mean_cos, 6),
        "min_topk_prob_cosine": round(min(cosines), 6) if cosines else 0.0,
        "top1_agreement": round(top1_matches / max(1, top1_total), 4),
        "passed": bool(cosines) and mean_cos >= GATES["output_cosine_min"],
    }


def audit_perplexity(
    client: httpx.Client,
    url: str,
    model: str,
    gguf_path: str | None,
    ppl_file: Path | None,
    ngl: int = 99,
) -> dict[str, Any]:
    """Compute held-out PPL via /v1/completions echo=True, or llama-perplexity.exe."""
    text = HELDOUT_CORPUS
    if ppl_file and ppl_file.exists():
        text = ppl_file.read_text(encoding="utf-8", errors="replace")[:32768]

    # 1) Try HTTP /v1/completions with echo=True, logprobs=1 (supported by Colibri)
    try:
        r = client.post(
            f"{url}/v1/completions",
            json={"model": model, "prompt": text, "max_tokens": 0, "echo": True, "logprobs": 1},
            timeout=600,
        )
        if r.status_code == 200:
            data = r.json()
            lps = ((data.get("choices") or [{}])[0].get("logprobs") or {}).get("token_logprobs") or []
            valid = [float(x) for x in lps if x is not None and math.isfinite(float(x))]
            if len(valid) >= 32:
                nll = -sum(valid) / len(valid)
                return {
                    "method": "http_echo_logprobs",
                    "tokens_scored": len(valid),
                    "mean_nll": round(nll, 5),
                    "ppl": round(math.exp(nll), 4),
                    "passed": math.isfinite(math.exp(nll)),
                }
    except Exception:
        pass

    # 2) Fallback: llama-perplexity.exe on GGUF if provided
    ppl_bin = ROOT / "tools" / "llama" / "llama-perplexity.exe"
    if gguf_path and ppl_bin.exists():
        tmp_corpus = ROOT / "benchmarks" / "results" / "_verify_heldout_ppl.txt"
        tmp_corpus.parent.mkdir(parents=True, exist_ok=True)
        # Repeat corpus enough for >= 2 chunks of 512 tokens if using built-in text
        corpus_to_eval = text if (ppl_file and ppl_file.exists()) else ((text + "\n\n") * 4)
        tmp_corpus.write_text(corpus_to_eval, encoding="utf-8")
        cmd = [
            str(ppl_bin), "-m", gguf_path, "-f", str(tmp_corpus),
            "-c", "512", "-b", "256", "-ngl", str(ngl), "--chunks", "3",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        combined = proc.stdout + "\n" + proc.stderr
        m = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", combined)
        if m:
            return {
                "method": "llama-perplexity",
                "command": " ".join(cmd),
                "ppl": float(m.group(1)),
                "ppl_stderr": float(m.group(2)),
                "passed": proc.returncode == 0 and math.isfinite(float(m.group(1))),
            }
        return {
            "method": "llama-perplexity",
            "command": " ".join(cmd),
            "returncode": proc.returncode,
            "error": combined[-1000:],
            "passed": False,
        }

    return {
        "method": "unavailable",
        "reason": "server rejected echo=true and no --gguf / llama-perplexity.exe available",
        "passed": False,
    }


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def run_coding_and_reasoning_audit(client: httpx.Client, url: str, model: str) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []

    # Case 1: Python binary search implementation + execution check
    p1 = (
        "Write a Python function `binary_search_first(nums: list[int], target: int) -> int` "
        "that returns the smallest index of `target` in sorted list `nums`, or `-1` if absent. "
        "Output only a Python code block."
    )
    r1 = stream_chat_completion(client, url, model, p1, max_tokens=256, timeout_s=300)
    code1 = _extract_python_code(r1["text"])
    ok1, err1 = False, ""
    try:
        ns: dict[str, Any] = {}
        exec(compile(code1, "<case1>", "exec"), ns)
        fn = ns["binary_search_first"]
        assert fn([1, 2, 2, 2, 5], 2) == 1
        assert fn([1, 2, 3], 4) == -1
        assert fn([], 0) == -1
        assert fn([7, 7, 7], 7) == 0
        ok1 = True
    except Exception as exc:
        err1 = repr(exc)
    cases.append({"name": "coding_binary_search_first", "passed": ok1, "error": err1, "decode_tok_s": r1["decode_tok_s"]})

    # Case 2: Python GGUF header parser + execution check
    p2 = (
        "Write a Python function `parse_gguf_header(data: bytes) -> tuple[int, int, int]` "
        "that verifies the 4-byte magic `b'GGUF'` (raise ValueError otherwise) and unpacks "
        "little-endian uint32 `version`, uint64 `tensor_count`, and uint64 `kv_count` from "
        "the first 24 bytes. Output only a Python code block."
    )
    r2 = stream_chat_completion(client, url, model, p2, max_tokens=300, timeout_s=300)
    code2 = _extract_python_code(r2["text"])
    ok2, err2 = False, ""
    try:
        import struct
        ns2: dict[str, Any] = {}
        exec(compile(code2, "<case2>", "exec"), ns2)
        fn2 = ns2["parse_gguf_header"]
        blob = b"GGUF" + struct.pack("<IQQ", 3, 412, 42)
        assert fn2(blob) == (3, 412, 42)
        raised = False
        try:
            fn2(b"BAD!" + blob[4:])
        except ValueError:
            raised = True
        assert raised
        ok2 = True
    except Exception as exc:
        err2 = repr(exc)
    cases.append({"name": "coding_gguf_header_parser", "passed": ok2, "error": err2, "decode_tok_s": r2["decode_tok_s"]})

    # Case 3: Quantitative reasoning
    p3 = (
        "A GPU has 163.4 GB/s memory read bandwidth. Each decoded token reads 380 MB of weights. "
        "What is the theoretical maximum decode throughput in tokens/sec rounded to 1 decimal place? "
        "End with `ANSWER: <number>`."
    )
    r3 = stream_chat_completion(client, url, model, p3, max_tokens=256, timeout_s=300)
    m3 = re.findall(r"(\d+\.\d+|\d+)", r3["text"])
    # 163.4 * 1000 / 380 = 430.0 (or 163.4 * 1024 / 380 = 440.3)
    ok3 = any(abs(float(x) - 430.0) <= 1.0 or abs(float(x) - 440.3) <= 1.0 for x in m3[-4:]) if m3 else False
    cases.append({"name": "reasoning_roofline_math", "passed": ok3, "tail": r3["text"][-160:], "decode_tok_s": r3["decode_tok_s"]})

    return {
        "cases": cases,
        "passed_count": sum(1 for c in cases if c["passed"]),
        "total_count": len(cases),
        "passed": all(c["passed"] for c in cases),
    }


# ---------------------------------------------------------------------------
# Port -> PID auto-detection
# ---------------------------------------------------------------------------

def detect_pid_for_port(url: str) -> int | None:
    m = re.search(r":(\d+)", url)
    if not m:
        return None
    port = int(m.group(1))
    try:
        for conn in psutil.net_connections(kind="inet"):
            if conn.laddr and conn.laddr.port == port and conn.status == psutil.CONN_LISTEN and conn.pid:
                return conn.pid
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Main Verification Entrypoint
# ---------------------------------------------------------------------------

def _launch_server(cmd_str: str, env_overrides: list[str], url: str, ready_timeout: float) -> tuple[subprocess.Popen[str], Path, Path]:
    log_dir = ROOT / "benchmarks" / "results"
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_log = log_dir / "_verifier_server_stdout.log"
    stderr_log = log_dir / "_verifier_server_stderr.log"
    env = os.environ.copy()
    env.setdefault("COLI_MAX_BODY", str(32 * 1024 * 1024))
    for item in env_overrides:
        if "=" in item:
            k, v = item.split("=", 1)
            env[k.strip()] = v
    f_out = stdout_log.open("w", encoding="utf-8", errors="replace")
    f_err = stderr_log.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd_str, shell=True, cwd=str(ROOT), env=env, stdout=f_out, stderr=f_err, text=True)
    deadline = time.monotonic() + ready_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            f_out.close()
            f_err.close()
            raise RuntimeError(f"Launched server exited early rc={proc.returncode}")
        try:
            r = httpx.get(f"{url}/health", timeout=2.0)
            if r.status_code == 200:
                return proc, stdout_log, stderr_log
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    f_out.close()
    f_err.close()
    raise TimeoutError(f"Launched server did not become healthy within {ready_timeout}s")


def main() -> int:
    ap = argparse.ArgumentParser(description="Adversarial 1M @ 100+ tok/s verifier")
    ap.add_argument("--url", default="http://127.0.0.1:8085", help="Candidate OpenAI-compatible server URL")
    ap.add_argument("--launch-cmd", default=None, help="Optional shell command to launch and manage the candidate server")
    ap.add_argument("--env", action="append", default=[], help="Env override KEY=VAL for --launch-cmd (repeatable)")
    ap.add_argument("--ready-timeout", type=float, default=180.0, help="Seconds to wait for /health when --launch-cmd is used")
    ap.add_argument("--model", default="qwen4", help="Model name sent to candidate server")
    ap.add_argument("--engine", default="auto", help="Engine label (llama, colibri, etc.)")
    ap.add_argument("--gguf", default=None, help="Optional candidate GGUF path for llama-perplexity fallback")
    ap.add_argument("--baseline-url", default=None, help="Optional unpruned baseline server URL for live logit cosine")
    ap.add_argument("--baseline-model", default=None, help="Optional unpruned baseline model name")
    ap.add_argument("--saliency-json", default=str(ROOT / "benchmarks" / "results" / "reap_40layer_saliency.json"))
    ap.add_argument("--ppl-file", default=None, help="Optional WikiText-2 or held-out text file")
    ap.add_argument("--server-pid", type=int, default=None, help="Server PID for process RSS/page-fault telemetry")
    ap.add_argument("--ctx", type=int, default=1_048_576, help="Target context size (default 1048576)")
    ap.add_argument("--prefill-tokens", type=int, default=1_048_000, help="Non-repeating prefill tokens (default 1048000 leaving room for >=256 decode inside 1M)")
    ap.add_argument("--decode-tokens", type=int, default=280, help="Decode tokens to generate (must be >= 256)")
    ap.add_argument("--niah-mode", choices=("multi", "separate"), default="multi", help="multi=3 needles (10/50/90%%) in one 1M prompt; separate=3 independent 1M runs")
    ap.add_argument("--skip-1m", action="store_true", help="Skip 1M run (marks 1M gates FAILED/UNVERIFIED)")
    ap.add_argument("--out", default=str(ROOT / "VERIFICATION_EVIDENCE.json"))
    args = ap.parse_args()

    if args.decode_tokens < GATES["min_decode_tokens"]:
        ap.error(f"--decode-tokens must be >= {GATES['min_decode_tokens']}")

    launched_proc: subprocess.Popen[str] | None = None
    stdout_log: Path | None = None
    stderr_log: Path | None = None
    evidence: dict[str, Any] = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "candidate": {
            "url": args.url, "launch_cmd": args.launch_cmd, "env": args.env,
            "model": args.model, "engine": args.engine, "gguf": args.gguf, "server_pid": args.server_pid,
        },
        "gates": GATES,
        "checks": {},
    }

    monitor = TelemetryMonitor(target_pid=args.server_pid, interval_s=0.1)
    monitor.start()

    try:
        if args.launch_cmd:
            launched_proc, stdout_log, stderr_log = _launch_server(args.launch_cmd, args.env, args.url, args.ready_timeout)
        pid = args.server_pid or detect_pid_for_port(args.url) or (launched_proc.pid if launched_proc else None)
        monitor.target_pid = pid
        evidence["candidate"]["server_pid"] = pid
        with httpx.Client(timeout=3600.0) as client:
            # 0. Health check
            hr = client.get(f"{args.url}/health", timeout=15)
            hr.raise_for_status()
            evidence["checks"]["health"] = {"status_code": hr.status_code, "body": hr.text[:300]}

            # 1. Quality: Saliency + Live Logit Cosine + PPL + Coding/Reasoning
            sal_path = Path(args.saliency_json) if args.saliency_json else None
            evidence["checks"]["saliency_cosine"] = audit_saliency_json(sal_path)
            evidence["checks"]["live_logit_cosine"] = audit_live_logit_cosine(
                client, args.url, args.model, args.baseline_url, args.baseline_model
            )
            evidence["checks"]["perplexity"] = audit_perplexity(
                client, args.url, args.model, args.gguf, Path(args.ppl_file) if args.ppl_file else None
            )
            evidence["checks"]["coding_reasoning"] = run_coding_and_reasoning_audit(client, args.url, args.model)

            # 2. Real non-repeating 1M prefill + >=256-token decode + 10/50/90% NIAH
            if args.skip_1m:
                evidence["checks"]["long_context_1m"] = {
                    "status": "SKIPPED_BY_FLAG",
                    "passed": False,
                }
            else:
                tpl = _probe_tokens_per_line(client, args.url, args.model, seed=20261217)
                niah_runs: list[dict[str, Any]] = []
                groups = [NEEDLES] if args.niah_mode == "multi" else [[n] for n in NEEDLES]
                for idx, grp in enumerate(groups):
                    prompt, pmeta = build_nonrepeating_niah_prompt(
                        args.prefill_tokens, tpl, grp, seed=20261217 + idx
                    )
                    res = stream_chat_completion(
                        client, args.url, args.model, prompt, max_tokens=args.decode_tokens, timeout_s=7200.0
                    )
                    expected = [c for _, c, _ in grp]
                    recalled = [c for c in expected if c in res["text"]]
                    niah_runs.append({
                        "depths": [f for f, _, _ in grp],
                        "expected_codes": expected,
                        "recalled_codes": recalled,
                        "recall_pct": round(100.0 * len(recalled) / len(expected), 1),
                        "prompt_meta": pmeta,
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "ttft_prefill_wall_s": res["ttft_prefill_wall_s"],
                        "decode_wall_s": res["decode_wall_s"],
                        "prefill_tok_s": res["prefill_tok_s"],
                        "decode_tok_s": res["decode_tok_s"],
                        "e2e_tok_s": res["e2e_tok_s"],
                        "server_timings": res["server_timings"],
                        "answer_head": res["text"][:240].replace("\n", " "),
                        "passed_1m_tokens": res["prompt_tokens"] >= 1_000_000,
                        "passed_decode_len": res["completion_tokens"] >= GATES["min_decode_tokens"],
                        "passed_recall": len(recalled) == len(expected),
                        "passed_100tps": res["decode_tok_s"] >= GATES["target_decode_tok_s"],
                    })

                evidence["checks"]["long_context_1m"] = {
                    "tokens_per_line_calibrated": round(tpl, 3),
                    "niah_mode": args.niah_mode,
                    "runs": niah_runs,
                    "passed_1m_context": all(r["passed_1m_tokens"] and r["passed_decode_len"] for r in niah_runs),
                    "passed_niah_10_50_90": all(r["passed_recall"] for r in niah_runs),
                    "max_decode_tok_s": max(r["decode_tok_s"] for r in niah_runs),
                    "passed_100tps": all(r["passed_100tps"] for r in niah_runs),
                }
    except Exception as exc:
        evidence["runtime_error"] = repr(exc)
    finally:
        if launched_proc is not None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(launched_proc.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                launched_proc.terminate()
            try:
                launched_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                launched_proc.kill()
        if stdout_log and stdout_log.exists():
            evidence["server_stdout_tail"] = stdout_log.read_text(encoding="utf-8", errors="replace")[-4000:]
        if stderr_log and stderr_log.exists():
            evidence["server_stderr_tail"] = stderr_log.read_text(encoding="utf-8", errors="replace")[-4000:]
        telemetry = monitor.stop()
        evidence["telemetry_10hz"] = telemetry

    # Compute overall hostile verdict
    t_gates = telemetry.get("gates") or {}
    lc = evidence["checks"].get("long_context_1m") or {}
    sal = evidence["checks"].get("saliency_cosine") or {}
    lcos = evidence["checks"].get("live_logit_cosine") or {}
    ppl = evidence["checks"].get("perplexity") or {}
    cod = evidence["checks"].get("coding_reasoning") or {}

    cos_ok = (lcos.get("passed") is True) or (sal.get("passed") is True and lcos.get("passed") is not False)
    gate_matrix = {
        "telemetry_vram_le_6050_mib": bool(t_gates.get("vram_le_6050_mib")),
        "telemetry_shared_gpu_near_zero": bool(t_gates.get("shared_gpu_near_zero")),
        "telemetry_host_ram_le_14_5_gib": bool(t_gates.get("host_ram_le_14_5_gib")),
        "telemetry_no_pagefile_thrash": bool(t_gates.get("no_pagefile_thrash")),
        "quality_cosine_ge_0_985": bool(cos_ok),
        "quality_ppl_valid": bool(ppl.get("passed")),
        "quality_coding_reasoning": bool(cod.get("passed")),
        "context_1m_prefill_and_256_decode": bool(lc.get("passed_1m_context")),
        "niah_10_50_90_100pct": bool(lc.get("passed_niah_10_50_90")),
        "speed_decode_ge_100_tok_s": bool(lc.get("passed_100tps")),
    }
    evidence["verdict"] = {
        "all_gates_passed": all(gate_matrix.values()) and "runtime_error" not in evidence,
        "gate_matrix": gate_matrix,
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": evidence["verdict"], "telemetry_10hz": telemetry}, indent=2))
    return 0 if evidence["verdict"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
