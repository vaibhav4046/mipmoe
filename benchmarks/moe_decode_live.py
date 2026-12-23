"""Live MoE decode stage on REAL Qwen4-35B-A3B expert weights.

Loads the dequantized layer-0 expert tensors extracted from the local GGUF
(``experts_layer0.npz``), performs the genuine top-8 routing + gate/up/SiLU/down
expert math for one token, and MEASURES wall-clock ms/step and bytes read/step.
This is the MoE FFN stage only - attention, sampler and tokenizer are excluded,
so no end-to-end tok/s is claimed here.
"""
from __future__ import annotations

import datetime
import json
import statistics
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "benchmarks" / "results" / "experts_layer0.npz"
OUT = ROOT / "benchmarks" / "results" / "moe_decode_live_latest.json"


def load():
    with np.load(WEIGHTS, mmap_mode="r") as z:
        return {k: np.asarray(z[k]) for k in ("gate", "up", "down", "router")}


def silu(x):
    return x / (1.0 + np.exp(-x))


def moe_step(w, x: np.ndarray, top_k: int = 8):
    """Real top-8 routed experts for one token. Returns output and bytes read."""
    scores = x @ w["router"]                       # [256]
    sel = np.argpartition(-scores, top_k - 1)[:top_k]
    sel = sel[np.argsort(-scores[sel])]
    weights = silu(scores[sel])                    # gate values on selected experts
    out = np.zeros(w["down"].shape[1], dtype=np.float32)
    for eid, gate in zip(sel, weights):
        g = x @ w["gate"][:, :, eid]               # [512]
        u = x @ w["up"][:, :, eid]                 # [512]
        h = silu(g) * u
        out += (h @ w["down"][:, :, eid]) * float(gate)
    bytes_read = (top_k * (w["gate"].shape[0] * w["gate"].shape[1]
                           + w["up"].shape[0] * w["up"].shape[1]
                           + w["down"].shape[0] * w["down"].shape[1]) * 4)
    return out, bytes_read, sel.tolist()


def moe_step_packed(w, x: np.ndarray, top_k: int = 8):
    """Same math, experts stored contiguously as [expert, ...]."""
    scores = x @ w["router"]
    sel = np.argpartition(-scores, top_k - 1)[:top_k]
    sel = sel[np.argsort(-scores[sel])]
    weights = silu(scores[sel])
    out = np.zeros(w["down"].shape[2], dtype=np.float32)
    for eid, gate in zip(sel, weights):
        g = x @ w["gate"][eid]
        u = x @ w["up"][eid]
        h = silu(g) * u
        out += (h @ w["down"][eid]) * float(gate)
    return out, 0, sel.tolist()


def main() -> int:
    if not WEIGHTS.exists():
        raise SystemExit(f"missing {WEIGHTS}; run scripts/extract_expert.py first")
    w = load()
    rng = np.random.default_rng(42)
    x = rng.normal(0, 0.5, w["router"].shape[0]).astype(np.float32)

    ref, _, sel = moe_step(w, x)
    got, _, sel2 = moe_step(w, x)
    deterministic = bool(np.array_equal(ref, got)) and sel == sel2
    cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))

    samples, bytes_read = [], 0
    for _ in range(8):
        t0 = time.perf_counter()
        _, bytes_read, _ = moe_step(w, x)
        samples.append((time.perf_counter() - t0) * 1000.0)
    median_ms = statistics.median(samples)

    # Control: the same experts copied to an explicit [expert, hidden, ffn] array. GGUF already stores each expert in
    # one block, so this must not be faster.
    packed = {
        "gate": np.ascontiguousarray(np.transpose(w["gate"], (2, 0, 1))),
        "up": np.ascontiguousarray(np.transpose(w["up"], (2, 0, 1))),
        "down": np.ascontiguousarray(np.transpose(w["down"], (2, 0, 1))),
        "router": w["router"],
    }
    packed_out, _, packed_sel = moe_step_packed(packed, x)
    packed_ok = bool(np.allclose(ref, packed_out, rtol=1e-4, atol=1e-2)) and sel == packed_sel
    p_samples = []
    for _ in range(8):
        t0 = time.perf_counter()
        moe_step_packed(packed, x)
        p_samples.append((time.perf_counter() - t0) * 1000.0)
    packed_ms = statistics.median(p_samples)
    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "MEASURED on this host; real layer-0 expert tensors from local GGUF",
        "weights": {k: list(v.shape) for k, v in w.items()},
        "selected_experts": sel,
        "deterministic": deterministic,
        "cosine_self": round(cos, 6),
        "median_ms_per_step_gguf_layout": round(median_ms, 3),
        "median_ms_per_step_repacked_contiguous": round(packed_ms, 3),
        "repack_speedup_x": round(median_ms / packed_ms, 2),
        "repack_numerically_equivalent": packed_ok,
        "bytes_read_per_step_mib": round(bytes_read / 2**20, 1),
        "effective_bandwidth_gb_s": round(bytes_read / 1e9 / (median_ms / 1000.0), 2),
        "note": "MoE FFN stage only (one layer, one token, FP32 reference math). "
                "No attention/sampler; NOT an end-to-end tok/s measurement.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if deterministic else 1


if __name__ == "__main__":
    raise SystemExit(main())
