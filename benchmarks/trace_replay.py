"""Deterministic MoE routing trace replay: LRU vs MRS vs TinyLFU-sketch.

Geometry mirrors Qwen4-35B-A3B: 40 layers, 256 experts/layer, top-8 active,
~3B active parameters per token. The trace is synthetic (seeded Zipfian with
periodic prose->code phase shifts); all reported numbers come from actually
replaying that trace through our allocator, not from published papers.
"""
from __future__ import annotations

import argparse
import datetime
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.scheduler.lod_allocator import DynamicLODAllocator  # noqa: E402

LAYERS = 40
EXPERTS = 256
TOP_K = 8
STEPS = 2000
EXPERT_PARAMS = 12_000_000
ACTIVE_PARAMS = 3_000_000_000
CAPACITIES = (32, 64, 96, 128)
POLICIES = ("lru", "mrs", "tinylfu_sketch")
DEFAULT_SEED = 42
SCENARIOS = ("baseline", "heavy")


def generate_trace(
    steps: int = STEPS,
    layers: int = LAYERS,
    experts: int = EXPERTS,
    top_k: int = TOP_K,
    seed: int = DEFAULT_SEED,
    scenario: str = "baseline",
) -> list[list[list[tuple[int, float]]]]:
    """Return trace[step][layer] = [(expert_id, normalized_gate), ...].

    baseline: gentle prose/code alternation every 200 steps.
    heavy: sharp 80-step phase shifts plus a 64-expert bursty working set,
           designed to expose recency-vs-frequency cache trade-offs.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    rng = random.Random(seed)
    lut_ranks = list(range(experts))
    trace = []
    for step in range(steps):
        if scenario == "baseline":
            phase = step // 200
            alpha = 0.9 if phase % 2 == 0 else 1.4
            offset = (phase * 32) % experts
            weights = [1.0 / ((rank + 1) ** alpha) for rank in lut_ranks]
        else:
            phase = step // 80
            alpha = 0.55 if phase % 2 == 0 else 2.2
            offset = (phase * 37) % experts
            burst = {(offset + i * 3) % experts for i in range(64)}
            weights = [
                (1.0 / ((rank + 1) ** alpha)) * (12.0 if rank in burst else 1.0)
                for rank in lut_ranks
            ]
        step_trace = []
        for _ in range(layers):
            chosen: list[int] = []
            raw_gates: list[float] = []
            while len(chosen) < top_k:
                eid = rng.choices(lut_ranks, weights=weights, k=1)[0]
                if eid in chosen:
                    continue
                chosen.append(eid)
                raw_gates.append(weights[eid] * rng.uniform(0.5, 1.5))
            total = sum(raw_gates)
            gates = [g / total for g in raw_gates]
            step_trace.append(list(zip(chosen, gates)))
        trace.append(step_trace)
    return trace


def make_residual_lut(experts: int = EXPERTS, seed: int = DEFAULT_SEED) -> dict:
    rng = random.Random(seed ^ 0x5EED)
    return {
        eid: (rng.uniform(0.02, 0.06), rng.uniform(0.0005, 0.002))
        for eid in range(experts)
    }


def replay(policy: str, capacity: int, trace, residual_lut: dict) -> dict:
    allocators = [
        DynamicLODAllocator(
            expert_params=EXPERT_PARAMS,
            risk_budget=0.0025,
            vram_cache_slots=capacity,
            policy=policy,
        )
        for _ in range(LAYERS)
    ]
    total_bits = 0
    total_decisions = 0
    pcie_avoided = 0

    for step_trace in trace:
        for layer_index, routed in enumerate(step_trace):
            for decision in allocators[layer_index].allocate_layer(routed, residual_lut):
                total_bits += decision.bits
                total_decisions += 1
                if decision.execution_tier == "ram_cpu":
                    # Weight that would have crossed PCIe if this miss had been
                    # fetched into VRAM instead of computed on the CPU.
                    pcie_avoided += EXPERT_PARAMS * decision.bits // 8

    hits = misses = evictions = 0
    for allocator in allocators:
        stats = allocator.cache_stats()
        hits += int(stats["hits"])
        misses += int(stats["misses"])
        evictions += int(stats["evictions"])

    total = hits + misses
    avg_bits = total_bits / max(1, total_decisions)
    active_bytes = (avg_bits / 8.0) * ACTIVE_PARAMS
    uniform_4_bytes = (4.0 / 8.0) * ACTIVE_PARAMS

    return {
        "policy": policy,
        "capacity_slots_per_layer": capacity,
        "hit_rate_pct": round(100.0 * hits / total, 2) if total else 0.0,
        "hits": hits,
        "misses": misses,
        "evictions": evictions,
        "avg_effective_bits_per_param": round(avg_bits, 4),
        "active_bytes_per_token_gb": round(active_bytes / 1e9, 3),
        "active_bytes_saved_vs_uniform_4bit_pct": round(
            100.0 * (uniform_4_bytes - active_bytes) / uniform_4_bytes, 2
        ),
        "pcie_bytes_avoided_gb": round(pcie_avoided / 1e9, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MoE expert-cache trace replay")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    print("=== MipMoE expert-cache trace replay (synthetic Zipf trace) ===")
    print(
        f"Geometry: {LAYERS} layers x {EXPERTS} experts, top-{TOP_K}, "
        f"{args.steps} decode steps, seed={args.seed}"
    )
    residual_lut = make_residual_lut(seed=args.seed)
    results: list[dict] = []
    for scenario in SCENARIOS:
        trace = generate_trace(steps=args.steps, seed=args.seed, scenario=scenario)
        print(f"\n--- scenario: {scenario} ---")
        print("| Policy | Slots/layer | Hit rate % | Avg bits | Active bytes saved % | PCIe avoided GB |")
        print("|---|---:|---:|---:|---:|---:|")
        for policy in POLICIES:
            for capacity in CAPACITIES:
                row = replay(policy, capacity, trace, residual_lut)
                row["scenario"] = scenario
                results.append(row)
                print(
                    f"| {policy} | {capacity} | {row['hit_rate_pct']:.2f} | "
                    f"{row['avg_effective_bits_per_param']:.3f} | "
                    f"{row['active_bytes_saved_vs_uniform_4bit_pct']:.2f} | "
                    f"{row['pcie_bytes_avoided_gb']:.2f} |"
                )

    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "synthetic seeded trace replay -- NOT llama-server output",
        "geometry": {
            "layers": LAYERS,
            "experts_per_layer": EXPERTS,
            "top_k": TOP_K,
            "active_params": ACTIVE_PARAMS,
            "expert_params": EXPERT_PARAMS,
            "steps": args.steps,
            "seed": args.seed,
            "scenarios": list(SCENARIOS),
        },
        "results": results,
    }
    results_dir = ROOT / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "trace_replay_latest.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
