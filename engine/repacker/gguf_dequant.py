"""Exact dequantization of the GGUF quant types in Qwen4-35B-A3B.

Algorithms copied verbatim from the vendored ggml at
tools/strata/engine/third_party/strata-ggml/ggml/src/ggml-quants.c:
  - dequantize_row_iq2_xxs  (line 2488)
  - dequantize_row_iq2_xs   (line 2516)
Lookup tables come from ggml-common.h, parsed by scripts/gen_iq2_tables.py.

IMPORTANT: the GGUF type enum is the ggml enum, where
  8 = Q8_0, 12 = Q4_K, 16 = IQ2_XXS, 17 = IQ2_XS, 30 = BF16.
The file name "UD-IQ2_XXS" matches: the MoE expert tensors are type 16/17.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

QK_K = 256
IQ2XXS_BLOCK = 2 + 2 * (QK_K // 8)   # 66 bytes -> 2.0625 bpw
IQ2XS_BLOCK = IQ2XXS_BLOCK + QK_K // 32  # 74 bytes -> 2.3125 bpw

GGUF_TYPE_F32 = 0
GGUF_TYPE_Q6_K = 14
GGUF_TYPE_IQ2_XXS = 16
GGUF_TYPE_IQ2_XS = 17

Q6K_BLOCK = 210  # 2 (d) + 128 (ql) + 64 (qh) + 16 (scales)

_T = {name: np.array(table["values"], dtype=table["dtype"])
      for name, table in json.loads(Path(__file__).with_name("iq2_tables.json").read_text("utf-8")).items()}
IQ2XXS_GRID = _T["iq2xxs_grid"]   # uint64[256], 8 packed signed bytes each
IQ2XS_GRID = _T["iq2xs_grid"]     # uint64[512]
KSIGNS = _T["ksigns_iq2xs"]       # uint8[128]
KMASK = _T["kmask_iq2xs"]         # uint8[8] = 1,2,4,8,16,32,64,128

_J = np.arange(8, dtype=np.uint64)


def _grid_bytes(grid: np.ndarray) -> np.ndarray:
    """Unpack uint64 grid entries into (N,8) signed-byte magnitude values."""
    return ((grid[:, None] >> (_J[None, :] * np.uint64(8))) & np.uint64(0xFF)).astype(np.int16)


_GRID_XXS = _grid_bytes(IQ2XXS_GRID)
_GRID_XS = _grid_bytes(IQ2XS_GRID)


def _signs(idx: np.ndarray) -> np.ndarray:
    """(N,8) sign multipliers from ksigns_iq2xs index."""
    s = KSIGNS[idx].astype(np.uint16)
    return np.where((s[:, None] & KMASK[None, :].astype(np.uint16)) != 0, -1.0, 1.0)


def dequant_iq2_xxs(raw: bytes, n: int) -> np.ndarray:
    nb = n // QK_K
    if len(raw) != nb * IQ2XXS_BLOCK:
        raise ValueError(f"IQ2_XXS: expected {nb * IQ2XXS_BLOCK} bytes, got {len(raw)}")
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, IQ2XXS_BLOCK)
    d = np.frombuffer(b[:, 0:2].copy(), dtype="<f2").astype(np.float32)
    q = np.frombuffer(b[:, 2:].copy(), dtype="<u2").reshape(nb, 32).astype(np.uint32)
    out = np.empty((nb, QK_K), dtype=np.float32)
    for ib32 in range(QK_K // 32):
        a0 = q[:, 4 * ib32] | (q[:, 4 * ib32 + 1] << 16)
        a1 = q[:, 4 * ib32 + 2] | (q[:, 4 * ib32 + 3] << 16)
        db = (d * (0.5 + (a1 >> 28).astype(np.float32)) * 0.25).astype(np.float32)
        for l in range(4):
            aux = (a0 >> (8 * l)) & 0xFF  # all four grid indices are in the first word; the second holds signs and scale
            grid = _GRID_XXS[aux]
            sg = _signs((a1 >> (7 * l)) & 127)
            out[:, ib32 * 32 + l * 8 : ib32 * 32 + l * 8 + 8] = db[:, None] * grid * sg
    return out.reshape(n)


def dequant_iq2_xs(raw: bytes, n: int) -> np.ndarray:
    nb = n // QK_K
    if len(raw) != nb * IQ2XS_BLOCK:
        raise ValueError(f"IQ2_XS: expected {nb * IQ2XS_BLOCK} bytes, got {len(raw)}")
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, IQ2XS_BLOCK)
    d = np.frombuffer(b[:, 0:2].copy(), dtype="<f2").astype(np.float32)
    q = np.frombuffer(b[:, 2 : 2 + 64].copy(), dtype="<u2").reshape(nb, 32).astype(np.uint32)
    scales = b[:, 2 + 64 :]
    out = np.empty((nb, QK_K), dtype=np.float32)
    for ib32 in range(QK_K // 32):
        db0 = d * (0.5 + (scales[:, ib32] & 0xF).astype(np.float32)) * 0.25
        db1 = d * (0.5 + (scales[:, ib32] >> 4).astype(np.float32)) * 0.25
        for l in range(4):
            qi = q[:, 4 * ib32 + l]
            grid = _GRID_XS[qi & 511]
            sg = _signs(qi >> 9)
            db = db0 if l < 2 else db1
            out[:, ib32 * 32 + l * 8 : ib32 * 32 + l * 8 + 8] = db[:, None] * grid * sg
    return out.reshape(n)


def dequant_q6_k(raw: bytes, n: int) -> np.ndarray:
    """Dequantize Q6_K (GGUF type 14) - exact port of ggml's dequantize_row_q6_K."""
    nb = n // QK_K
    if len(raw) != nb * Q6K_BLOCK:
        raise ValueError(f"Q6_K: expected {nb * Q6K_BLOCK} bytes, got {len(raw)}")
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, Q6K_BLOCK)
    # ggml-common.h block_q6_K: ql[128], qh[64], scales[16], d (LAST).
    d = np.frombuffer(b[:, 208:210].copy(), dtype="<f2").astype(np.float32).reshape(nb, 1)
    ql = b[:, 0:128].astype(np.int32)
    qh = b[:, 128:192].astype(np.int32)
    sc = b[:, 192:208].astype(np.int8).astype(np.float32)
    out = np.empty((nb, QK_K), dtype=np.float32)
    for half in range(2):                       # n = 0, 128
        o = half * 128
        for l in range(32):
            is_ = l // 16
            q1 = (ql[:, o // 128 * 64 + l] & 0xF) | (((qh[:, half * 32 + l] >> 0) & 3) << 4)
            q2 = (ql[:, o // 128 * 64 + 32 + l] & 0xF) | (((qh[:, half * 32 + l] >> 2) & 3) << 4)
            q3 = (ql[:, o // 128 * 64 + l] >> 4) | (((qh[:, half * 32 + l] >> 4) & 3) << 4)
            q4 = (ql[:, o // 128 * 64 + 32 + l] >> 4) | (((qh[:, half * 32 + l] >> 6) & 3) << 4)
            s = sc[:, half * 8:]
            out[:, o + l] = d[:, 0] * s[:, is_ + 0] * (q1 - 32)
            out[:, o + 32 + l] = d[:, 0] * s[:, is_ + 2] * (q2 - 32)
            out[:, o + 64 + l] = d[:, 0] * s[:, is_ + 4] * (q3 - 32)
            out[:, o + 96 + l] = d[:, 0] * s[:, is_ + 6] * (q4 - 32)
    return out.reshape(n)


def dequant_tensor(raw: bytes, gguf_type: int, shape: list[int]) -> np.ndarray:
    """Index the result as [ne0, ne1, ne2]. GGUF stores ne0 fastest, NumPy stores the last axis fastest."""
    n = 1
    for dim in shape:
        n *= dim
    if gguf_type == GGUF_TYPE_F32:
        return np.frombuffer(raw, dtype="<f4").copy().reshape(shape[::-1]).T
    if gguf_type == GGUF_TYPE_Q6_K:
        arr = dequant_q6_k(raw, n)
    elif gguf_type == GGUF_TYPE_IQ2_XXS:
        arr = dequant_iq2_xxs(raw, n)
    elif gguf_type == GGUF_TYPE_IQ2_XS:
        arr = dequant_iq2_xs(raw, n)
    else:
        raise ValueError(
            f"unsupported GGUF type {gguf_type} (expected 0/16/17)")
    return arr.reshape(shape[::-1]).T


def byte_size(gguf_type: int, n: int) -> int:
    if gguf_type == GGUF_TYPE_F32:
        return n * 4
    block = {
        GGUF_TYPE_Q6_K: Q6K_BLOCK,
        GGUF_TYPE_IQ2_XXS: IQ2XXS_BLOCK,
        GGUF_TYPE_IQ2_XS: IQ2XS_BLOCK,
    }[gguf_type]
    return (n // QK_K) * block
