"""Probe A: MoBE-Delta-1Bit feasibility on REAL Qwen4 experts.

For a set of real experts: cluster by output similarity, permutation-align
neurons within each cluster, store 4-bit centroids + 1-bit FWHT residuals,
then measure the SwiGLU output cosine vs exact and the effective bpw.

This is the riskiest assumption of the HYPER-VRAM plan, so it runs first on
one layer of real weights before any pipeline is written.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
OUT = RES / "probe_a_mobe_delta.json"
N_EXPERTS = 32
N_PROMPTS = 16
CLUSTERS = 2
SEED = 5


def fwht(x: np.ndarray) -> np.ndarray:
    y = np.array(x, dtype=np.float32, copy=True)
    n = y.shape[-1]
    h = 1
    while h < n:
        y = y.reshape(*y.shape[:-1], n // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = np.stack((a + b, a - b), axis=-2).reshape(*x.shape[:-1], n)
        h *= 2
    return y / np.sqrt(n)


def cos(a, b):
    return float(np.dot(a.ravel(), b.ravel()) /
                 (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def q4_block(w: np.ndarray) -> np.ndarray:
    """Symmetric 4-bit quant/dequant with per-row scale."""
    scale = np.abs(w).max(axis=-1, keepdims=True) / 7.0 + 1e-12
    return np.clip(np.round(w / scale), -7, 7) * scale


def main() -> int:
    t0 = time.perf_counter()
    wg = np.load(RES / "experts_layer0_gate.npy", mmap_mode="r")[:N_EXPERTS]
    wu = np.load(RES / "experts_layer0_up.npy", mmap_mode="r")[:N_EXPERTS]
    wd = np.load(RES / "experts_layer0_down.npy", mmap_mode="r")[:N_EXPERTS]
    H, F = wg.shape[1], wg.shape[2]
    rng = np.random.default_rng(SEED)
    X = rng.normal(0, 0.5, (N_PROMPTS, H)).astype(np.float32)

    def ffn(gw, uw, dw):
        g = X @ gw
        u = X @ uw
        h = (g / (1 + np.exp(-g))) * u
        return h @ dw

    exact = [ffn(np.asarray(wg[e]), np.asarray(wu[e]), np.asarray(wd[e])) for e in range(N_EXPERTS)]

    # Cluster by output-signature cosine (greedy k-centroids on real outputs).
    sig = np.array([y.ravel() for y in exact])
    sig /= np.linalg.norm(sig, axis=1, keepdims=True) + 1e-12
    centers = sig[:: max(1, N_EXPERTS // CLUSTERS)][:CLUSTERS].copy()
    for _ in range(6):
        assign = np.argmax(sig @ centers.T, axis=1)
        for c in range(CLUSTERS):
            members = sig[assign == c]
            if len(members):
                centers[c] = members.mean(axis=0)
                centers[c] /= np.linalg.norm(centers[c]) + 1e-12

    def neuron_importance(gw, uw, dw):
        return (np.linalg.norm(gw, axis=0) * np.linalg.norm(uw, axis=0)
                * np.linalg.norm(dw, axis=1))

    cos_centroid_only, cos_full = [], []
    for c in range(CLUSTERS):
        members = [e for e in range(N_EXPERTS) if assign[e] == c]
        if not members:
            continue
        # Template ordering: descending importance of the first member.
        template = np.asarray(wg[members[0]])
        t_imp = neuron_importance(template, np.asarray(wu[members[0]]), np.asarray(wd[members[0]]))
        t_order = np.argsort(-t_imp)
        aligned = {"gate": [], "up": [], "down": []}
        for e in members:
            gw, uw, dw = np.asarray(wg[e]), np.asarray(wu[e]), np.asarray(wd[e])
            imp = neuron_importance(gw, uw, dw)
            e_order = np.argsort(-imp)
            # Greedy rank matching (Hungarian surrogate): map neuron ranks.
            perm = np.empty(F, dtype=np.int64)
            perm[e_order] = t_order
            aligned["gate"].append(gw[:, perm])
            aligned["up"].append(uw[:, perm])
            aligned["down"].append(dw[perm, :])
        cent = {k: q4_block(np.mean(v, axis=0)) for k, v in aligned.items()}
        for i, e in enumerate(members):
            # Centroid-only reconstruction (draft mode).
            y_c = ffn(cent["gate"], cent["up"], cent["down"])
            cos_centroid_only.append(cos(exact[e], y_c))
            # + 1-bit FWHT residual per matrix.
            reco = {}
            for k, arr in (("gate", aligned["gate"][i]), ("up", aligned["up"][i]),
                           ("down", aligned["down"][i])):
                r = arr - cent[k]
                if k == "down":
                    r_t = r.T                       # FWHT along hidden axis
                    tr = fwht(r_t)
                    alpha = np.abs(tr).mean(axis=-1, keepdims=True)
                    rec = (np.sign(tr) * alpha).T
                    reco[k] = fwht(rec.T).T + cent[k]
                else:
                    tr = fwht(r)
                    alpha = np.abs(tr).mean(axis=-1, keepdims=True)
                    reco[k] = fwht(np.sign(tr) * alpha) + cent[k]
            y_f = ffn(reco["gate"], reco["up"], reco["down"])
            cos_full.append(cos(exact[e], y_f))

    n_params = N_EXPERTS * (H * F * 3)
    centroid_bytes = CLUSTERS * (H * F * 3) * 0.5      # 4-bit
    residual_bytes = N_EXPERTS * (H * F * 3) / 8        # 1 bit
    scale_bytes = N_EXPERTS * (H + F) * 2               # fp16 row scales
    total_bytes = centroid_bytes + residual_bytes + scale_bytes
    bpw = total_bytes * 8 / n_params

    report = {
        "probe": "A_mobe_delta_1bit",
        "layer": 0,
        "experts": N_EXPERTS,
        "clusters": CLUSTERS,
        "centroid_only_cosine_median": round(float(np.median(cos_centroid_only)), 5),
        "centroid_plus_1bit_cosine_median": round(float(np.median(cos_full)), 5),
        "centroid_plus_1bit_cosine_min": round(float(np.min(cos_full)), 5),
        "effective_bpw": round(bpw, 4),
        "passes_0985": bool(np.median(cos_full) >= 0.985),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "note": "greedy rank permutation (Hungarian surrogate); layer-0 real experts",
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
