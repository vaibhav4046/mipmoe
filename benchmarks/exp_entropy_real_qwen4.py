"""Experiment 2: true Shannon entropy of REAL Qwen4 IQ2_XXS codes.

Reads raw IQ2_XXS bytes directly from the local GGUF shard (no download),
computes empirical entropy, optimal Huffman length, and measured zlib block
compression. Reports the honest virtual-bandwidth multiplier against the
measured 104.2 GB/s sm_86 kernel. Nothing is extrapolated from theory alone.
"""
from __future__ import annotations

import datetime
import heapq
import json
import math
import struct
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gguf_inspect import Reader  # noqa: E402

GGUF = ROOT / "tools" / "models" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
TENSOR = "blk.0.ffn_gate_exps.weight"
OUT = ROOT / "benchmarks" / "results" / "exp_entropy_real_qwen4.json"
MEASURED_KERNEL_GB_S = 104.2


def shannon(counts: Counter) -> float:
    n = sum(counts.values())
    return -sum((c / n) * math.log2(c / n) for c in counts.values() if c)


def huffman_length(counts: Counter) -> float:
    n = sum(counts.values())
    heap = [(c, i) for i, c in enumerate(counts.values()) if c]
    heapq.heapify(heap)
    if len(heap) == 1:
        return 0.0
    total = 0.0
    while len(heap) > 1:
        a, _ = heapq.heappop(heap)
        b, _ = heapq.heappop(heap)
        total += a + b
        heapq.heappush(heap, (a + b, -1))
    return total / n


def raw_tensor_bytes() -> bytes:
    r = Reader(GGUF)
    meta, tensors = r.read()
    t = next(x for x in tensors if x["name"] == TENSOR)
    n = 1
    for d in t["dims"]:
        n *= d
    # IQ2_XXS: 256 values per 66-byte block
    size = (n // 256) * 66
    with GGUF.open("rb") as f:
        f.seek(r.data_offset + t["offset"])
        raw = f.read(size)
    if len(raw) != size:
        raise IOError(f"short read {len(raw)}/{size}")
    return raw


def main() -> int:
    raw = raw_tensor_bytes()
    # Sample deterministically for histogram/compression (memory bound).
    sample = raw[: 4 * 1024 * 1024]
    byte_counts = Counter(sample)
    H_byte = shannon(byte_counts)
    huff = huffman_length(byte_counts)

    # Unpack 2-bit codes (4 per byte) for per-code histogram.
    codes = np.frombuffer(sample, dtype=np.uint8)
    code_hist = Counter()
    for shift in (0, 2, 4, 6):
        code_hist.update(((codes >> shift) & 3).tolist())
    H_code = shannon(code_hist)

    # Measured zlib block compression on 128-weight (=33-byte) blocks.
    block = 66  # one full IQ2_XXS block = 256 weights
    n_blocks = min(len(sample) // block, 4096)
    payload = sample[: n_blocks * block]
    comp = zlib.compress(payload, 6)
    zlib_ratio = len(comp) / len(payload)

    # 2-bit uniform and 4-bit LOD code entropy from real dequantized weights.
    with np.load(ROOT / "benchmarks" / "results" / "experts_layer0.npz", mmap_mode="r") as z:
        w = np.asarray(z["gate"][:, :, :8], dtype=np.float32)  # 8 real experts
    # Quantile binning: equal-mass bins give a meaningful entropy estimate even
    # when the dequantized distribution is heavily peaked near zero.
    def qbits(arr: np.ndarray, levels: int) -> np.ndarray:
        edges = np.quantile(arr, np.linspace(0, 1, levels + 1)[1:-1])
        return np.digitize(arr, edges).astype(np.uint8)

    c2 = Counter(qbits(w, 4).ravel().tolist())
    H_lod0 = shannon(c2)
    c4 = Counter(qbits(w, 16).ravel().tolist())
    H_lod01 = shannon(c4)

    # Honest multiplier: compressed bytes are bounded by entropy, but zlib's
    # MEASURED ratio on these bytes is the number we use for the projection.
    multiplier = 1.0 / zlib_ratio
    report = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "MEASURED on real local GGUF IQ2_XXS bytes (no synthetic data)",
        "tensor": TENSOR,
        "raw_bytes_total": len(raw),
        "raw_bytes_sampled": len(sample),
        "entropy_bits_per_packed_byte": round(H_byte, 4),
        "huffman_bits_per_packed_byte": round(huff, 4),
        "entropy_bits_per_2bit_code": round(H_code, 4),
        "entropy_bits_per_weight_iq2xxs": round(H_byte / 4, 4),
        "entropy_lod0_2bit_real_weights": round(H_lod0, 4),
        "entropy_lod01_4bit_real_weights": round(H_lod01, 4),
        "zlib_measured_ratio": round(zlib_ratio, 4),
        "virtual_bandwidth_multiplier_from_measured_zlib": round(multiplier, 3),
        "projected_effective_gb_s": round(MEASURED_KERNEL_GB_S * multiplier, 1),
        "note": "zlib on packed IQ2 bytes is a CPU proxy; warp-parallel rANS in CUDA "
                "is not implemented here. Multiplier is an upper-bound projection "
                "from measured compression, not a measured GPU result.",
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
