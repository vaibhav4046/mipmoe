"""Real NVMe + RAM benchmark of QSA sparse block gathers, plus 1M fit math.

No multi-GB file is required: a ~768 MiB representative cold-block pool is
written to D: and measured with real os.pread calls. All 1M figures are exact
geometry formulas, labeled as calculations (not measurements).
"""
from __future__ import annotations

import datetime
import json
import os
import re
import statistics
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.kv.qsa_paged_kv import (  # noqa: E402
    BLOCK_TOKENS,
    INDEXER_BYTES_PER_TOKEN,
    Q4_0_BYTES_PER_TOKEN,
    QSAPagedKV,
    bytes_for_tokens,
    estimate_context_budget,
)
from server.hardware_probe import probe_hardware  # noqa: E402

TOP_K_BLOCKS = 512
CONTEXTS = (16_384, 131_072, 262_144, 1_048_576)
QUANTS = ("bf16", "q8_0", "q4_0")
POOL_MB = 768
HIT_RATES = (0.50, 0.75, 0.90)
TRIALS = 12


def build_pool(path: Path) -> QSAPagedKV:
    total_tokens = (POOL_MB * 1024 * 1024 // Q4_0_BYTES_PER_TOKEN // BLOCK_TOKENS) * BLOCK_TOKENS
    store = QSAPagedKV(path, total_tokens=total_tokens, quant="q4_0",
                       hot_ram_bytes=512 * 1024 * 1024, policy="lru")
    block_bytes = store.bytes_per_block
    chunk = os.urandom(1024 * 1024)
    for offset in range(0, store.file_size, len(chunk)):
        store._io.pwrite(chunk[: min(len(chunk), store.file_size - offset)], offset)
    return store


def measured_prefill_tok_s() -> float | None:
    """Use real prompt-eval speed captured in live llama-server sweep logs."""
    pattern = re.compile(r"prompt eval time =\s*[\d.]+\s*ms /\s*\d+ tokens\s*\(\s*[\d.]+\s*ms per token,\s*([\d.]+) tokens per second")
    values = []
    for path in (ROOT / "benchmarks" / "results").glob("sweep_*.log"):
        match = pattern.search(path.read_text(encoding="utf-8", errors="replace"))
        if match:
            values.append(float(match.group(1)))
    return round(statistics.median(values), 2) if values else None


def measure_gather(store: QSAPagedKV, hit_rate: float) -> dict:
    block_ids = [i % store.total_blocks for i in range(TOP_K_BLOCKS)]
    hot_count = int(TOP_K_BLOCKS * hit_rate)
    for block_id in block_ids[:hot_count]:
        payload = store._io.pread(store.bytes_per_block,
                                  block_id * store.bytes_per_block)
        store.promote(block_id, payload)
    # warm up, then measure
    store.gather(block_ids, promote=False)
    samples = []
    for _ in range(TRIALS):
        before = store.stats.nvme_bytes_read
        started = time.perf_counter()
        store.gather(block_ids, promote=False)
        samples.append((time.perf_counter() - started) * 1000.0)
        delta = store.stats.nvme_bytes_read - before
    median_ms = round(statistics.median(samples), 4)
    return {
        "requested_hit_rate": hit_rate,
        "measured_hit_rate": round(
            sum(1 for b in block_ids if b in store.hot) / len(block_ids), 4
        ),
        "median_gather_ms": median_ms,
        "nvme_bytes_read_per_step": delta,
        "effective_mb_per_s": round(
            (delta / 1e6) / (median_ms / 1000.0), 2
        ) if median_ms > 0 else 0.0,
        "tokens_per_step": TOP_K_BLOCKS * BLOCK_TOKENS,
    }


def main() -> None:
    hw = probe_hardware()
    results_dir = ROOT / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    backing = results_dir / "kv_pool_q4_0.bin"

    print("=== MipMoE 1M QSA-Paged KV benchmark ===")
    print(f"Host: {hw.os_name} | RAM {hw.ram_total_gb} GB | GPU {hw.gpu_name}")
    print("Formulas are exact geometry calculations; gather latencies are measured on this D: drive.")

    breakdown = []
    for context in CONTEXTS:
        for quant in QUANTS:
            kv = bytes_for_tokens(context, quant)
            breakdown.append({
                "context_tokens": context,
                "quant": quant,
                "kv_gib": round(kv / 1024 ** 3, 3),
                "indexer_mib": round(context * INDEXER_BYTES_PER_TOKEN / 1024 ** 2, 2),
                "fits_host_ram_raw_kv": kv <= hw.ram_total_gb * 1024 ** 3,
            })
    print("\n| Context | Quant | KV GiB | Indexer MiB | raw KV <= RAM |")
    print("|---:|---|---:|---:|---|")
    for row in breakdown:
        print(f"| {row['context_tokens']} | {row['quant']} | {row['kv_gib']} | "
              f"{row['indexer_mib']} | {row['fits_host_ram_raw_kv']} |")

    store = build_pool(backing)
    try:
        print(f"\nRepresentative pool: {store.total_tokens} tokens / "
              f"{store.total_blocks} blocks / {store.file_size / 1024**2:.1f} MiB")
        gathers = [measure_gather(store, rate) for rate in HIT_RATES]
        print("\n| Hot hit rate | measured | median ms | NVMe MB/step | MB/s |")
        print("|---:|---:|---:|---:|---:|")
        for row in gathers:
            print(f"| {row['requested_hit_rate']:.0%} | {row['measured_hit_rate']:.0%} | "
                  f"{row['median_gather_ms']} | {row['nvme_bytes_read_per_step']/1e6:.2f} | "
                  f"{row['effective_mb_per_s']} |")
        accounting = store.accounting()
    finally:
        store.close()

    prefill = measured_prefill_tok_s()
    one_m = 1_048_576
    if prefill:
        local_hours = one_m / prefill / 3600.0
        claim_minutes = (one_m / 300 / 60.0, one_m / 500 / 60.0)
        prefill_note = (
            f"measured {prefill} tok/s prompt-eval on this host -> {local_hours:.1f} h cold 1M prefill; "
            f"an unverified 300-500 tok/s external claim would imply {claim_minutes[1]:.0f}-{claim_minutes[0]:.0f} min"
        )
    else:
        prefill_note = "no live prompt-eval log available; no estimate claimed"

    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "byte formulas + real os.pread gathers on this host",
        "geometry": {
            "block_tokens": BLOCK_TOKENS,
            "qsa_layers": 10,
            "kv_heads": 2,
            "head_dim": 256,
            "top_k_blocks": TOP_K_BLOCKS,
            "indexer_bytes_per_token": INDEXER_BYTES_PER_TOKEN,
        },
        "memory_breakdown": breakdown,
        "pool_accounting": accounting,
        "gathers": gathers,
        "prefill_wall_clock_note": prefill_note,
        "budget_examples": {
            str(context): estimate_context_budget(
                context, hw.ram_total_gb, hw.vram_total_mb, "q4_0"
            )
            for context in CONTEXTS
        },
    }
    out_path = results_dir / "kv_1m_latest.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")
    print(prefill_note)


if __name__ == "__main__":
    main()
