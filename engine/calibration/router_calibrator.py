"""Offline router-only calibration (experimental R&D).

All 40 Qwen4 routers total 40 x 2048 x 256 ~= 21M params (~42 MB FP16).
This module calibrates ONLY the router weights to minimise KL divergence
between quantized-expert routed outputs and BF16 reference logits. It never
touches expert weights. The unit demonstration uses SYNTHETIC MoE layers and
reports measured KL before/after; no API calls or weight downloads occur.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAYERS, IN_DIM, EXPERTS = 40, 2048, 256
ROUTER_PARAMS = LAYERS * IN_DIM * EXPERTS


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / p.sum(axis=-1, keepdims=True)
    q = q / q.sum(axis=-1, keepdims=True)
    return float(np.mean(np.sum(p * np.log(np.clip(p, 1e-12, 1) /
                                          np.clip(q, 1e-12, 1)), axis=-1)))


class RouterCalibrator:
    def __init__(self, in_dim: int = 16, experts: int = 8, seed: int = 3) -> None:
        rng = np.random.default_rng(seed)
        self.true_w = rng.normal(0, 0.5, (in_dim, experts))
        self.quant_w = self.true_w + rng.normal(0, 0.35, self.true_w.shape)

    def routed_distribution(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        logits = x @ w
        logits -= logits.max(axis=-1, keepdims=True)
        return np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)

    def calibrate(self, x: np.ndarray, reference: np.ndarray,
                  steps: int = 80, lr: float = 0.05) -> dict:
        before = kl_divergence(reference, self.routed_distribution(x, self.quant_w))
        w = self.quant_w.copy()
        for _ in range(steps):
            p = self.routed_distribution(x, w)
            # Cross-entropy gradient wrt router logits; expert weights frozen.
            dlogits = (p - reference) / len(x)
            w -= lr * (x.T @ dlogits)
        self.quant_w = w
        after = kl_divergence(reference, self.routed_distribution(x, w))
        return {
            "mode": "synthetic_moe_router_calibration",
            "kl_before": round(before, 6),
            "kl_after": round(after, 6),
            "kl_reduced": bool(after < before),
            "router_params_full_model": ROUTER_PARAMS,
            "router_mib_fp16_full_model": round(ROUTER_PARAMS * 2 / 2**20, 2),
            "steps": steps,
            "note": "synthetic MoE; experimental hypothesis, not a real Qwen4 measurement",
        }


def demo() -> dict:
    rng = np.random.default_rng(19)
    x = rng.normal(0, 1, (512, 16))
    cal = RouterCalibrator()
    reference = cal.routed_distribution(x, cal.true_w)
    return cal.calibrate(x, reference)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    result = demo()
    print(json.dumps(result, indent=2))
    out = ROOT / "benchmarks" / "results" / "router_calibration_latest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if result["kl_reduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
