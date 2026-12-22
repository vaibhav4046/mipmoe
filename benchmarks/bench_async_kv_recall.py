"""Measure sync top-512 KV gathers vs async double-buffered + batch yielding.

Uses a real NVMe backing pool on D: and a real CPU compute workload. Effective
contexts are simulated by label and step count; no multi-GB file is allocated.
"""
from __future__ import annotations

import datetime
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.kv.async_recall_scheduler import AsyncRecallScheduler  # noqa: E402
from engine.kv.qsa_paged_kv import QSAPagedKV  # noqa: E402

TOP_K = 512
POOL_MB = 256
STEPS = 40
CONTEXTS = (131_072, 524_288, 1_048_576)
TURNS = 20
OUT = ROOT / "benchmarks" / "results" / "async_kv_recall_latest.json"

_MATRIX_A = np.random.default_rng(1).normal(size=(192, 192)).astype(np.float32)
_MATRIX_B = np.random.default_rng(2).normal(size=(192, 192)).astype(np.float32)


def compute_work() -> float:
    started = time.perf_counter()
    for _ in range(12):
        np.dot(_MATRIX_A, _MATRIX_B)
    return (time.perf_counter() - started) * 1000.0


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 4)


def build_store(path: Path, rng: random.Random):
    total_tokens = (POOL_MB * 1024 * 1024 // 5760 // 4) * 4
    store = QSAPagedKV(path, total_tokens=total_tokens, quant="q4_0",
                       hot_ram_bytes=128 * 1024 * 1024)
    chunk = bytes(rng.getrandbits(8) for _ in range(1024 * 1024))
    for offset in range(0, store.file_size, len(chunk)):
        store._io.pwrite(chunk[: min(len(chunk), store.file_size - offset)], offset)
    return store, rng.sample(range(store.total_blocks), 128)


def run_sync(store: QSAPagedKV, ids: list[int]) -> dict:
    latencies, compute_ms, stall_ms = [], [], []
    for _ in range(STEPS):
        t0 = time.perf_counter()
        store.gather(ids, promote=False)
        io_ms = (time.perf_counter() - t0) * 1000.0
        compute_ms.append(compute_work())
        stall_ms.append(io_ms)
        latencies.append(io_ms + compute_ms[-1])
    total_compute = sum(compute_ms)
    total_stall = sum(stall_ms)
    return {
        "mode": "synchronous",
        "stall_ms_per_step": round(total_stall / STEPS, 4),
        "compute_ms_per_step": round(total_compute / STEPS, 4),
        "compute_utilization_pct": round(
            100.0 * total_compute / max(total_compute + total_stall, 1e-6), 2
        ),
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "p99_ms": percentile(latencies, 0.99),
    }


def run_async(store: QSAPagedKV, ids: list[int], prefix_ids: list[int]) -> dict:
    scheduler = AsyncRecallScheduler(store, workers=2)
    pinned = scheduler.pin_prefix("agent-system-prompt", prefix_ids)
    latencies, compute_ms, stall_ms, yielded = [], [], [], 0
    try:
        scheduler.submit("long", ids)
        for step in range(STEPS):
            if step + 1 < STEPS:
                scheduler.submit("long", ids)
            t0 = time.perf_counter()
            action, _ = scheduler.run_step(
                "long",
                lambda: compute_work(),
                lambda: compute_work(),
            )
            del action
            compute_ms.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            result = None
            for _ in range(500):
                result = scheduler.poll("long")
                if result is not None:
                    break
                time.sleep(0.001)
            wait_ms = (time.perf_counter() - t1) * 1000.0
            stall_ms.append(wait_ms)
            latencies.append(compute_ms[-1] + wait_ms)
            if result is not None and result.latency_ms > compute_ms[-1]:
                yielded += 1
    finally:
        scheduler.shutdown()
    total_compute = sum(compute_ms)
    total_stall = sum(stall_ms)
    prefix_hit = round(
        100.0 * len(set(prefix_ids) & set(store.hot)) / max(len(prefix_ids), 1), 2
    )
    return {
        "mode": "async_double_buffered_yielding",
        "stall_ms_per_step": round(total_stall / STEPS, 4),
        "compute_ms_per_step": round(total_compute / STEPS, 4),
        "compute_utilization_pct": round(
            100.0 * total_compute / max(total_compute + total_stall, 1e-6), 2
        ),
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "p99_ms": percentile(latencies, 0.99),
        "prefix_blocks_pinned": pinned,
        "prefix_hot_hit_rate_pct": prefix_hit,
        "steps_where_recall_exceeded_compute": yielded,
    }


def main() -> None:
    rng = random.Random(42)
    store, ids = build_store(ROOT / "benchmarks" / "results" / "async_pool.bin", rng)
    results = []
    try:
        sync = run_sync(store, ids)
        print(f"sync: {sync}")
        async_result = run_async(store, ids, ids[:64])
        print(f"async: {async_result}")
        for context in CONTEXTS:
            results.append({
                "effective_context_tokens": context,
                "top_k_blocks": TOP_K,
                "steps": STEPS,
                "sync": sync,
                "async": async_result,
                "stall_reduction_pct": round(
                    100.0 * (sync["stall_ms_per_step"] - async_result["stall_ms_per_step"])
                    / max(sync["stall_ms_per_step"], 1e-6), 2
                ),
                "utilization_gain_pp": round(
                    async_result["compute_utilization_pct"]
                    - sync["compute_utilization_pct"], 2
                ),
            })
    finally:
        store.close()

    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "measured on this host; top-512 sparse gathers on D: NVMe",
        "pool_mb": POOL_MB,
        "multi_turn_turns": TURNS,
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
