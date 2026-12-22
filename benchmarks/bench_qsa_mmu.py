"""Measure real QSA-MMU pager latency on a memmap'd 1M-block arena.

The temporal-overlap rate is an INPUT ASSUMPTION (the spec claims 85-90%
reuse across consecutive decode tokens); the bytes moved and wall-clock
latency are MEASURED on this host, never asserted.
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

from engine.kv.qsa_mmu import QSAMMU, QSAGeometry  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "qsa_mmu_latest.json"
ARENA = ROOT / "benchmarks" / "results" / "qsa_mmu_arena.bin"
STEPS = 40
TOP_K = 512


def build_trace(rng: random.Random, overlap: float) -> list[list[int]]:
    """Top-512 block trace with a stated fraction reused from the prior step."""
    current = rng.sample(range(QSAGeometry().total_blocks), TOP_K)
    trace = []
    for _ in range(STEPS):
        keep = int(TOP_K * overlap)
        current = current[:keep] + rng.sample(range(QSAGeometry().total_blocks), TOP_K - keep)
        trace.append(current)
    return trace


def main() -> None:
    results = {}
    for overlap in (0.0, 0.5, 0.85, 0.90, 0.95):
        rng = random.Random(2026)
        trace = build_trace(rng, overlap)
        pager = QSAMMU(arena_path=ARENA, l1_cache_mib=256, fill=True)
        per_step = []
        for ids in trace:
            t0 = time.perf_counter()
            fetched = pager.fetch_blocks(ids[:], promote=False)
            per_step.append((time.perf_counter() - t0) * 1000.0)
        stats = pager.stats.as_dict()
        stats.update({
            "assumed_temporal_overlap": overlap,
            "median_step_ms": round(statistics.median(per_step), 4),
            "p95_step_ms": round(sorted(per_step)[int(0.95 * len(per_step))], 4),
            "measured_bytes_per_step_mib": round(stats["bytes_from_l2_mib"] / STEPS, 4),
        })
        results[str(overlap)] = stats
        del pager
    g = QSAGeometry()
    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "measured on this host; memmap'd 1M-block arena, L1=256 MiB",
        "note": "overlap is an input assumption; latency/bytes are measured",
        "pinned_vram_mib": g.accounting()["total_pinned_vram_mib"],
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
