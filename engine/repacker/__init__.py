"""Offline bit-plane repacker for MoE expert tensors."""
from .bitplane_repacker import (
    BitPlaneShard,
    bitplane_gemv,
    decode_4bit_codes,
    dequantize_bitplanes,
    estimate_residual_lut,
    export_parity_fixture,
    load_parity_fixture,
    load_shard,
    quantize_to_bitplanes,
    save_shard,
    shard_bytes,
)

__all__ = [
    "BitPlaneShard",
    "bitplane_gemv",
    "decode_4bit_codes",
    "dequantize_bitplanes",
    "estimate_residual_lut",
    "export_parity_fixture",
    "load_parity_fixture",
    "load_shard",
    "quantize_to_bitplanes",
    "save_shard",
    "shard_bytes",
]
