"""Dynamic LOD refinement-ratio Pareto benchmark.

Couples the bit-plane repacker with the gate-score LOD policy. The native
VPMADDUBSW GEMV numbers are reported separately in cpu_vpmaddubsw_latest.json;
this script measures routing-level bytes, latency and fidelity with the NumPy
reference implementation (clearly labeled, not a native-kernel speed claim).
"""
from __future__ import annotations

import datetime
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.repacker.bitplane_repacker import (  # noqa: E402
    dequantize_bitplanes,
    quantize_to_bitplanes,
)
from engine.scheduler.lod_allocator import DynamicLODAllocator  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "dynamic_lod_pareto_latest.json"
ROWS, K = 8, 4096
ACTIVE_PARAMS = 3_000_000_000
REPEATS = 60
RATIOS = (0.0, 0.25, 0.5, 0.75, 1.0)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def mixed_gemv(shard, x: np.ndarray, use_lod1_rows: list[bool]) -> np.ndarray:
    out = np.empty((shard.rows,), dtype=np.float32)
    for row, use_lod1 in enumerate(use_lod1_rows):
        single = dequantize_bitplanes(shard, use_lod1=use_lod1)[row]
        out[row] = single @ x
    return out


def main() -> None:
    rng = np.random.default_rng(17)
    w = rng.normal(0, 0.05, size=(ROWS, K)).astype(np.float32)
    x = rng.uniform(-0.1, 0.1, size=(K,)).astype(np.float32)
    y_ref = w @ x
    shard = quantize_to_bitplanes(w, group_size=128)
    allocator = DynamicLODAllocator(expert_params=ACTIVE_PARAMS // ROWS,
                                    risk_budget=0.0025, vram_cache_slots=8)
    lut = {i: (shard.residual_err_2bit, shard.residual_err_4bit) for i in range(ROWS)}
    gates = [(i, float(g)) for i, g in enumerate([0.31, 0.22, 0.14, 0.10, 0.08, 0.06, 0.05, 0.04])]

    results = []
    for ratio in RATIOS:
        upgraded = set(i for i, _ in gates[: int(round(ROWS * ratio))])
        use_rows = [i in upgraded for i in range(ROWS)]
        decisions = allocator.allocate_layer(gates, lut)
        bits_each = [4 if use_rows[i] else 2 for i in range(ROWS)]
        effective_bits = float(np.mean(bits_each))
        bytes_per_token = ACTIVE_PARAMS * effective_bits / 8

        # warm-up then timed loop
        mixed_gemv(shard, x, use_rows)
        t0 = time.perf_counter()
        for _ in range(REPEATS):
            y = mixed_gemv(shard, x, use_rows)
        ms_per_token = (time.perf_counter() - t0) * 1000.0 / REPEATS
        results.append({
            "lod1_refinement_ratio": ratio,
            "upgraded_experts": len(upgraded),
            "effective_bits_per_param": round(effective_bits, 4),
            "bytes_moved_per_token_gb": round(bytes_per_token / 1e9, 4),
            "latency_ms_per_token": round(ms_per_token, 6),
            "effective_tok_s_from_latency": round(1000.0 / ms_per_token, 2),
            "cosine_similarity_vs_full_precision": round(cosine(y_ref, y), 6),
            "allocator_tier_counts": {
                "vram_gpu": sum(1 for d in decisions if d.execution_tier == "vram_gpu"),
                "ram_cpu": sum(1 for d in decisions if d.execution_tier == "ram_cpu"),
            },
        })
        print(json.dumps(results[-1]))

    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "measured NumPy reference routing sweep; native kernel in cpu_vpmaddubsw_latest.json",
        "geometry": {"rows": ROWS, "K": K, "group_size": 128, "active_params": ACTIVE_PARAMS},
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
