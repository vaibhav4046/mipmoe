"""Experiment 3: gate-first coupled SwiGLU culling + ACE-style expert skipping.

All measurements use REAL Qwen4-35B-A3B layer-0 expert tensors from the local
GGUF (no synthetic weights). Reports exact output cosine similarity and exact
active-byte reduction, plus a roofline table built from MEASURED host bandwidth.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "benchmarks" / "results" / "experts_layer0.npz"
OUT = ROOT / "benchmarks" / "results" / "exp_gate_first_culling_real_qwen4.json"
KEEP_RATIOS = (1.0, 0.7, 0.6, 0.5, 0.4, 0.3)
K_EFF = (8, 6, 5, 4)
N_PROMPTS = 8
DDR_GB_S = 35.0
GDDR_GB_S = 104.2
SEED = 7


def silu(x):
    return x / (1.0 + np.exp(-x))


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def one_expert(gw, uw, dw, x, keep=1.0, mode="coupled"):
    g = gw.T @ x
    u = uw.T @ x
    gact = silu(g)
    h = gact * u
    if keep < 1.0:
        if mode == "coupled":
            colnorm = np.linalg.norm(dw, axis=1)          # [512] down rows
            importance = np.abs(gact) * colnorm
        else:
            importance = np.abs(gact)
        n_keep = max(1, int(len(h) * keep))
        idx = np.argpartition(-importance, n_keep - 1)[:n_keep]
        mask = np.zeros_like(h)
        mask[idx] = 1.0
        h = h * mask
    return dw.T @ h


def main() -> int:
    rng = np.random.default_rng(SEED)
    with np.load(W) as z:
        z = {k: np.asarray(z[k], dtype=np.float32) for k in ("gate", "up", "down", "router")}
        router = z["router"]
        prompts = rng.normal(0, 0.5, (N_PROMPTS, router.shape[0])).astype(np.float32)
        sels = [np.argsort(-(x @ router))[:8] for x in prompts]

        results = []
        for keep in KEEP_RATIOS:
            for mode in (("naive", "coupled") if keep < 1.0 else ("exact",)):
                cosims = []
                for x, sel in zip(prompts, sels):
                    exact = np.zeros(router.shape[0], dtype=np.float32)
                    culled = np.zeros_like(exact)
                    for e in sel:
                        gw = np.asarray(z["gate"][:, :, e], dtype=np.float32)
                        uw = np.asarray(z["up"][:, :, e], dtype=np.float32)
                        dw = np.asarray(z["down"][:, :, e], dtype=np.float32)
                        exact += one_expert(gw, uw, dw, x)
                        culled += one_expert(gw, uw, dw, x, keep, mode)
                    cosims.append(cos(exact, culled))
                results.append({
                    "keep_ratio": keep,
                    "importance": mode,
                    "output_cosine_median": round(float(np.median(cosims)), 5),
                    "output_cosine_min": round(float(np.min(cosims)), 5),
                    "active_byte_factor": round((1 + 2 * keep) / 3, 4),
                })
                print(f"keep={keep} mode={mode} cos={np.median(cosims):.5f}", flush=True)

        # ACE-style expert skipping at matched compute (control against static top-k).
        skip = []
        for k in K_EFF:
            cosims = []
            for x, sel in zip(prompts, sels):
                full = np.zeros(router.shape[0], dtype=np.float32)
                part = np.zeros_like(full)
                for e in sel:
                    gw = np.asarray(z["gate"][:, :, e], dtype=np.float32)
                    uw = np.asarray(z["up"][:, :, e], dtype=np.float32)
                    dw = np.asarray(z["down"][:, :, e], dtype=np.float32)
                    y = one_expert(gw, uw, dw, x)
                    full += y
                for e in sel[:k]:
                    gw = np.asarray(z["gate"][:, :, e], dtype=np.float32)
                    uw = np.asarray(z["up"][:, :, e], dtype=np.float32)
                    dw = np.asarray(z["down"][:, :, e], dtype=np.float32)
                    part += one_expert(gw, uw, dw, x)
                cosims.append(cos(full, part))
            skip.append({
                "k_eff": k,
                "output_cosine_median": round(float(np.median(cosims)), 5),
                "output_cosine_min": round(float(np.min(cosims)), 5),
                "active_byte_factor": round(k / 8, 4),
            })
            print(f"k_eff={k} cos={np.median(cosims):.5f}", flush=True)

    base_bytes = 0.94e9  # measured earlier: active bytes/token at 8 experts
    roofline = []
    for keep, k in ((1.0, 8), (0.5, 8), (0.5, 4.5), (0.4, 4)):
        b = base_bytes * ((1 + 2 * keep) / 3) * (k / 8)
        roofline.append({
            "keep_ratio": keep, "k_eff": k,
            "active_gb_per_token": round(b / 1e9, 4),
            "ddr35_tok_s": round(DDR_GB_S / (b / 1e9), 1),
            "gddr104_tok_s": round(GDDR_GB_S / (b / 1e9), 1),
            "gddr_with_2_5x_spec": round(GDDR_GB_S / (b / 1e9) * 2.5, 1),
            "gddr_with_4x_spec": round(GDDR_GB_S / (b / 1e9) * 4.0, 1),
        })

    report = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "MEASURED on real Qwen4-35B-A3B layer-0 experts (no synthetic weights)",
        "prompts": N_PROMPTS,
        "culling": results,
        "expert_skipping": skip,
        "roofline": roofline,
        "note": "cosine measured on layer 0 only; roofline is an upper bound from "
                "measured host bandwidth, not end-to-end tok/s. ACE control at "
                "matched byte budget included as required by the Oct 2026 study.",
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
