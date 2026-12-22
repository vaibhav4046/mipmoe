"""Experiment 1: SLBF cross-expert redundancy on REAL Qwen4 layer-0 weights.

No synthetic weights. Measures the true shared low-rank structure across all
256 real experts via PCA in expert-space, then measures SwiGLU output cosine
similarity after rank-k reconstruction on real routing decisions.

Memory discipline: only ONE projection's [256, D] matrix and ONE budget's
three [k, D] bases are resident at a time, so the 6 GB host does not swap.
"""
from __future__ import annotations

import datetime
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "benchmarks" / "results" / "experts_layer0.npz"
OUT = ROOT / "benchmarks" / "results" / "exp_slbf_real_qwen4.json"

BUDGETS = (0.75, 0.60, 0.50, 0.40)
N_SCHEMA = 8
N_PROMPTS = 8
SEED = 2026


def load_experts(z, name: str) -> np.ndarray:
    arr = z[name]
    d0, d1, n_experts = arr.shape
    out = np.empty((n_experts, d0 * d1), dtype=np.float32)
    for e in range(n_experts):
        out[e] = np.asarray(arr[:, :, e], dtype=np.float32).reshape(-1)
    return out


def build_v(A: np.ndarray, k: int):
    """Top-k PCA directions in expert space from the tiny 256x256 Gram matrix."""
    G = (A @ A.T) / A.shape[1]
    vals, vecs = np.linalg.eigh(G)
    order = np.argsort(-vals)
    return vals[order], vecs[:, order][:, :k].astype(np.float32)


def swiglu_exact(z, sel, x):
    out = np.zeros(z["down"].shape[1], dtype=np.float32)
    for e in sel:
        gw = np.asarray(z["gate"][:, :, e], dtype=np.float32)
        uw = np.asarray(z["up"][:, :, e], dtype=np.float32)
        dw = np.asarray(z["down"][:, :, e], dtype=np.float32)
        g = gw.T @ x
        u = uw.T @ x
        h = (g / (1.0 + np.exp(-g))) * u
        out += dw.T @ h
    return out


def swiglu_basis(U: dict, sel, x, shapes: dict):
    out = np.zeros(shapes["down"][1], dtype=np.float32)
    for e in sel:
        # U[name] = (V, Umat): V[e] @ Umat reconstructs the expert matrix.
        V, Umat = U["gate"]
        gw = (V[e] @ Umat).reshape(shapes["gate"])
        V, Umat = U["up"]
        uw = (V[e] @ Umat).reshape(shapes["up"])
        V, Umat = U["down"]
        dw = (V[e] @ Umat).reshape(shapes["down"])
        g = gw.T @ x
        u = uw.T @ x
        h = (g / (1.0 + np.exp(-g))) * u
        out += dw.T @ h
    return out


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def relerr(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))


def main() -> int:
    rng = np.random.default_rng(SEED)
    # A compressed .npz cannot be memmapped efficiently: every slice re-decompresses
    # the archive. Load ONCE into RAM (~3.1 GiB) and reuse for all experts.
    with np.load(W) as z:
        z = {k: np.asarray(z[k], dtype=np.float32) for k in ("gate", "up", "down", "router")}
        router = z["router"]
        prompts = rng.normal(0, 0.5, (N_PROMPTS, router.shape[0])).astype(np.float32)
        sels = [np.argsort(-(x @ router))[:N_SCHEMA] for x in prompts]
        shapes = {
            "gate": (z["gate"].shape[0], z["gate"].shape[1]),
            "up": (z["up"].shape[0], z["up"].shape[1]),
            "down": (z["down"].shape[0], z["down"].shape[1]),
        }

        # Spectrum once per projection; release each matrix immediately.
        spectra = {}
        for name in ("gate", "up", "down"):
            t0 = time.perf_counter()
            A = load_experts(z, name)
            vals, _ = build_v(A, 8)
            frac = vals / vals.sum()
            spectra[name] = {
                "top1": round(float(frac[0]), 6),
                "top8": round(float(frac[:8].sum()), 6),
                "top32": round(float(frac[:32].sum()), 6),
                "top64": round(float(frac[:64].sum()), 6),
                "spectrum_seconds": round(time.perf_counter() - t0, 2),
            }
            del A, vals, frac

        results = []
        for budget in BUDGETS:
            k = int(budget * 256 * (2048 * 512) / (2048 * 512 + 256))
            k = max(1, min(256, k))
            bases = {}
            for name in ("gate", "up", "down"):
                A = load_experts(z, name)
                _, V = build_v(A, k)
                Umat = V.T @ A
                bases[name] = (V, Umat)
                del A
            cosims, errs = [], []
            for x, sel in zip(prompts, sels):
                exact = swiglu_exact(z, sel, x)
                approx = swiglu_basis(bases, sel, x, shapes)
                cosims.append(cos(exact, approx))
                errs.append(relerr(exact, approx))

            x, sel = prompts[0], sels[0]
            t0 = time.perf_counter()
            for _ in range(8):
                swiglu_exact(z, sel, x)
            dense_ms = (time.perf_counter() - t0) / 8 * 1000
            t0 = time.perf_counter()
            for _ in range(8):
                swiglu_basis(bases, sel, x, shapes)
            basis_ms = (time.perf_counter() - t0) / 8 * 1000

            expert_params = 41 * 256 * (2048 * 512 * 2 + 512 * 2048)
            original_gib = 11.06
            expert_gib = expert_params * 2.0625 / 8 / 2**30
            projected_gib = original_gib - expert_gib + expert_gib * budget

            results.append({
                "budget": budget,
                "rank_k": k,
                "actual_param_ratio": round(
                    k * (2048 * 512 + 256) / (256 * 2048 * 512), 4),
                "output_cosine_median": round(float(np.median(cosims)), 5),
                "output_cosine_min": round(float(np.min(cosims)), 5),
                "relative_l2_median": round(float(np.median(errs)), 5),
                "projected_full_model_gib": round(projected_gib, 2),
                "fits_4_5_gib_vram": bool(projected_gib <= 4.5),
                "dense_ms_per_step": round(dense_ms, 2),
                "basis_once_ms_per_step": round(basis_ms, 2),
                "wall_speedup_x": round(dense_ms / basis_ms, 2),
            })
            print(f"budget={budget} k={k} cos={np.median(cosims):.4f} "
                  f"proj={projected_gib:.2f}GiB speed={dense_ms/max(basis_ms,1e-6):.2f}x",
                  flush=True)
            del bases

    report = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "MEASURED on real Qwen4-35B-A3B layer-0 expert weights (no synthetic data)",
        "expert_count": 256,
        "prompts": N_PROMPTS,
        "top_k_experts": N_SCHEMA,
        "spectra": spectra,
        "results": results,
        "note": "Footprint projection assumes SLBF applies uniformly across 41 layers; "
                "cosine measured on layer 0 only. No full-model quality claim.",
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
