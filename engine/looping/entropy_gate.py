"""Entropy-gated selective layer looping (selective recurrence, not blanket loops).

Computes Shannon entropy of mid-layer (e.g. layer 24) early-exit logits and
combines it with draft-rejection signals. Low-entropy boilerplate takes one
pass; high-entropy decision/debugging tokens take 2-3 middle-layer loops.

The benchmark reports MEASURED overhead of the gating arithmetic plus the
ARITHMETIC compute overhead of the chosen loop policy on a synthetic mixed-
entropy trace. The 22.8 MB Loop4-HC adapter is a reference pattern, not loaded.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def logit_entropy(logits: np.ndarray) -> np.ndarray:
    """Shannon entropy in nats of a softmax distribution, per row."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    exp = np.exp(z)
    p = exp / exp.sum(axis=-1, keepdims=True)
    return -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=-1)


@dataclass(frozen=True)
class LoopDecision:
    loops: int
    entropy: float
    rejected: bool
    reason: str


class EntropyGate:
    def __init__(self, tau_low: float = 1.8, tau_high: float = 3.0,
                 max_loops: int = 2) -> None:
        self.tau_low = tau_low
        self.tau_high = tau_high
        self.max_loops = max_loops

    def decide(self, logits: np.ndarray, draft_rejected: bool = False) -> LoopDecision:
        h = float(logit_entropy(np.asarray(logits).reshape(-1)))
        if h < self.tau_low and not draft_rejected:
            return LoopDecision(1, h, draft_rejected, "low_entropy_boilerplate")
        if draft_rejected or h >= self.tau_high:
            loops = min(3, self.max_loops + 1) if draft_rejected else self.max_loops
            return LoopDecision(loops, h, draft_rejected, "high_entropy_or_rejected")
        return LoopDecision(self.max_loops, h, draft_rejected, "mid_entropy")


def benchmark(n: int = 2000, high_fraction: float = 0.22, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    gate = EntropyGate()
    # Synthetic mixed-entropy code trace: sharp logits (boilerplate) vs flat (logic).
    logits = []
    for i in range(n):
        sharp = rng.random() >= high_fraction
        scale = 6.0 if sharp else 0.3
        logits.append(rng.normal(0, scale, 64))
    logits = np.asarray(logits)
    rejected = [rng.random() < 0.08 for _ in range(n)]

    t0 = time.perf_counter()
    decisions = [gate.decide(logits[i], rejected[i]) for i in range(n)]
    gate_sec = time.perf_counter() - t0

    loop_total = sum(d.loops for d in decisions)
    blanket_total = 3 * n
    overhead_pct = 100 * (loop_total - n) / n
    return {
        "mode": "synthetic_mixed_entropy_trace",
        "tokens": n,
        "high_entropy_fraction": high_fraction,
        "mean_loops": round(loop_total / n, 4),
        "blanket_3x_loops": 3,
        "compute_overhead_pct_vs_1pass": round(overhead_pct, 2),
        "savings_vs_blanket_3x_pct": round(100 * (1 - loop_total / blanket_total), 2),
        "gate_microseconds_per_token": round(gate_sec / n * 1e6, 3),
        "note": "overhead is arithmetic loop policy on synthetic trace; "
                "no 22.8 MB adapter or model weights loaded",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()
    result = benchmark()
    print(json.dumps(result, indent=2))
    out = ROOT / "benchmarks" / "results" / "entropy_loop_latest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
