"""Group-wise, decoupled bit-plane repacker for MoE expert tensors.

Inspired by Any-Precision LLM / DPA-MoE / PagedMoE. A 4-bit unsigned code in
[0..15] is split into two independently streamable 2-bit planes:

    q4 = (lod0_msb << 2) | lod1_lsb

LOD-0 (top 2 bits) is the always-hot base; LOD-1 (bottom 2 residual bits) is
loaded only when the router says the expert matters. Scales and zero points are
computed per group of K elements (default 128), not per row, which materially
reduces reconstruction error on non-uniform weight distributions.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FIXTURE_MAGIC = b"MIPMOE1\0"


@dataclass
class BitPlaneShard:
    rows: int
    cols: int
    group_size: int
    scales: np.ndarray       # float32 [M, num_groups]
    zero_points: np.ndarray  # float32 [M, num_groups]
    lod0_2bit: np.ndarray    # uint8 [M, K // 4]  (4 codes per byte, MSBs)
    lod1_2bit: np.ndarray    # uint8 [M, K // 4]  (4 codes per byte, LSBs)
    residual_err_2bit: float  # offline MSE with LOD-0 only
    residual_err_4bit: float  # offline MSE with both planes


def _pack_2bit(values: np.ndarray) -> np.ndarray:
    """Pack 4 two-bit codes (uint8) per byte, little-endian code order."""
    v = np.asarray(values, dtype=np.uint8)
    if v.shape[1] % 4:
        raise ValueError("inner dimension K must be divisible by 4")
    groups = v.reshape(v.shape[0], -1, 4)
    return (
        groups[:, :, 0]
        | (groups[:, :, 1] << 2)
        | (groups[:, :, 2] << 4)
        | (groups[:, :, 3] << 6)
    ).astype(np.uint8)


def _unpack_2bit(packed: np.ndarray) -> np.ndarray:
    """Inverse of _pack_2bit -> uint8 [M, K]."""
    p = np.asarray(packed, dtype=np.uint8)
    parts = (p & 0x03, (p >> 2) & 0x03, (p >> 4) & 0x03, (p >> 6) & 0x03)
    return np.stack(parts, axis=-1).reshape(p.shape[0], -1).astype(np.uint8)


def quantize_to_bitplanes(
    weight_fp32: np.ndarray, group_size: int = 128
) -> BitPlaneShard:
    """Quantize [M, K] float32 into group-wise LOD-0 + LOD-1 planes."""
    w = np.asarray(weight_fp32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError("expected a 2-D weight matrix [M, K]")
    rows, cols = w.shape
    if cols == 0 or rows == 0:
        raise ValueError("empty weight matrix")
    if cols % 4:
        raise ValueError("inner dimension K must be divisible by 4")
    if group_size <= 0 or group_size % 4:
        raise ValueError("group_size must be a positive multiple of 4")
    if cols < group_size:
        group_size = cols
    if cols % group_size:
        raise ValueError("K must be divisible by group_size")

    groups = cols // group_size
    w_g = w.reshape(rows, groups, group_size)

    w_min = w_g.min(axis=2)
    w_max = w_g.max(axis=2)
    scales = np.maximum((w_max - w_min) / 15.0, 1e-8).astype(np.float32)
    zero_points = w_min.astype(np.float32)

    q4 = np.clip(
        np.round((w_g - zero_points[:, :, None]) / scales[:, :, None]), 0, 15
    ).astype(np.uint8)
    q4_flat = q4.reshape(rows, cols)

    msb = (q4_flat >> 2) & 0x03
    lsb = q4_flat & 0x03
    lod0 = _pack_2bit(msb)
    lod1 = _pack_2bit(lsb)

    # Midpoint of the discarded LSB bucket is 1.5 (mean of codes 0..3).
    w_rec_4 = zero_points[:, :, None] + scales[:, :, None] * q4.astype(np.float32)
    w_rec_2 = zero_points[:, :, None] + scales[:, :, None] * (
        msb.reshape(rows, groups, group_size).astype(np.float32) * 4.0 + 1.5
    )

    return BitPlaneShard(
        rows=rows,
        cols=cols,
        group_size=group_size,
        scales=scales,
        zero_points=zero_points,
        lod0_2bit=lod0,
        lod1_2bit=lod1,
        residual_err_2bit=float(np.mean((w_g - w_rec_2) ** 2)),
        residual_err_4bit=float(np.mean((w_g - w_rec_4) ** 2)),
    )


def decode_4bit_codes(shard: BitPlaneShard) -> np.ndarray:
    """Bit-exact 4-bit integer codes [M, K] from both planes."""
    return (_unpack_2bit(shard.lod0_2bit).astype(np.uint8) << 2) | _unpack_2bit(
        shard.lod1_2bit
    ).astype(np.uint8)


def _expand_group_metadata(values: np.ndarray, shard: BitPlaneShard) -> np.ndarray:
    return np.repeat(values, shard.group_size, axis=1)


def dequantize_bitplanes(shard: BitPlaneShard, use_lod1: bool = True) -> np.ndarray:
    """Dequantize to float32 [M, K]; LOD-0 alone uses the bucket midpoint."""
    msb = _unpack_2bit(shard.lod0_2bit).astype(np.float32)
    if use_lod1:
        lsb = _unpack_2bit(shard.lod1_2bit).astype(np.float32)
        q = msb * 4.0 + lsb
    else:
        q = msb * 4.0 + 1.5
    scales = _expand_group_metadata(shard.scales, shard)
    zero_points = _expand_group_metadata(shard.zero_points, shard)
    return zero_points + scales * q


def bitplane_gemv(
    shard: BitPlaneShard, x: np.ndarray, use_lod1: bool = True
) -> np.ndarray:
    """Reference GEMV. Accumulates in float64 to be a stable cross-language oracle."""
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (shard.cols,):
        raise ValueError(f"x must have shape ({shard.cols},), got {x.shape}")
    weights = dequantize_bitplanes(shard, use_lod1=use_lod1).astype(np.float64)
    result = weights @ x.astype(np.float64)
    return result.astype(np.float32)


def estimate_residual_lut(
    shards: dict[int, BitPlaneShard],
) -> dict[int, tuple[float, float]]:
    """expert_id -> (mse_2bit, mse_4bit) for the dynamic LOD allocator."""
    return {
        eid: (shard.residual_err_2bit, shard.residual_err_4bit)
        for eid, shard in shards.items()
    }


def shard_bytes(shard: BitPlaneShard) -> int:
    return int(
        shard.lod0_2bit.nbytes
        + shard.lod1_2bit.nbytes
        + shard.scales.nbytes
        + shard.zero_points.nbytes
    )


def save_shard(shard: BitPlaneShard, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        rows=np.array(shard.rows),
        cols=np.array(shard.cols),
        group_size=np.array(shard.group_size),
        scales=shard.scales,
        zero_points=shard.zero_points,
        lod0_2bit=shard.lod0_2bit,
        lod1_2bit=shard.lod1_2bit,
        residual_err_2bit=np.array(shard.residual_err_2bit),
        residual_err_4bit=np.array(shard.residual_err_4bit),
    )
    return path


def load_shard(path: str | Path) -> BitPlaneShard:
    with np.load(Path(path), allow_pickle=False) as data:
        rows, cols = int(data["rows"]), int(data["cols"])
        # Backward compatibility: legacy shards had one scale per row (no groups).
        group_size = int(data["group_size"]) if "group_size" in data else cols
        return BitPlaneShard(
            rows=rows,
            cols=cols,
            group_size=group_size,
            scales=data["scales"],
            zero_points=data["zero_points"],
            lod0_2bit=data["lod0_2bit"],
            lod1_2bit=data["lod1_2bit"],
            residual_err_2bit=float(data["residual_err_2bit"]),
            residual_err_4bit=float(data["residual_err_4bit"]),
        )


def export_parity_fixture(
    shard: BitPlaneShard,
    x: np.ndarray,
    y_2bit: np.ndarray,
    y_4bit: np.ndarray,
    path: str | Path,
) -> Path:
    """Write a compact little-endian binary fixture for the C++ kernel.

    Layout (all little-endian):
      bytes  0..7   : b"MIPMOE1\\0"
      bytes  8..23  : uint32 M, K, num_groups, group_size
      then           : float32 scales[M*G], zero_points[M*G]
      then           : uint8 lod0[M*K/4], lod1[M*K/4]
      then           : float32 x[K], y_2bit[M], y_4bit[M]
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.ascontiguousarray(x, dtype="<f4")
    y2 = np.ascontiguousarray(y_2bit, dtype="<f4")
    y4 = np.ascontiguousarray(y_4bit, dtype="<f4")
    if x.shape != (shard.cols,) or y2.shape != (shard.rows,) or y4.shape != (shard.rows,):
        raise ValueError("fixture vector shapes do not match the shard")

    with path.open("wb") as handle:
        handle.write(
            struct.pack(
                "<8sIIII",
                FIXTURE_MAGIC,
                shard.rows,
                shard.cols,
                int(shard.scales.shape[1]),
                shard.group_size,
            )
        )
        for array in (
            shard.scales,
            shard.zero_points,
            shard.lod0_2bit,
            shard.lod1_2bit,
            x,
            y2,
            y4,
        ):
            handle.write(np.ascontiguousarray(array).tobytes())
    return path


def load_parity_fixture(
    path: str | Path,
) -> tuple[BitPlaneShard, np.ndarray, np.ndarray, np.ndarray]:
    """Python-side reader for the same fixture (round-trip test helper)."""
    raw = Path(path).read_bytes()
    magic, rows, cols, groups, group_size = struct.unpack("<8sIIII", raw[:24])
    if magic != FIXTURE_MAGIC:
        raise ValueError("bad MipMoE fixture magic")
    offset = 24

    def take(count: int, dtype: str) -> np.ndarray:
        nonlocal offset
        size = count * np.dtype(dtype).itemsize
        array = np.frombuffer(raw[offset : offset + size], dtype=dtype).copy()
        offset += size
        return array

    scales = take(rows * groups, "<f4").reshape(rows, groups)
    zero_points = take(rows * groups, "<f4").reshape(rows, groups)
    packed = cols // 4
    lod0 = take(rows * packed, "u1").reshape(rows, packed)
    lod1 = take(rows * packed, "u1").reshape(rows, packed)
    x = take(cols, "<f4")
    y2 = take(rows, "<f4")
    y4 = take(rows, "<f4")

    shard = BitPlaneShard(
        rows=rows,
        cols=cols,
        group_size=group_size,
        scales=scales,
        zero_points=zero_points,
        lod0_2bit=lod0,
        lod1_2bit=lod1,
        residual_err_2bit=0.0,
        residual_err_4bit=0.0,
    )
    return shard, x, y2, y4
