#!/usr/bin/env python3
"""Repack Qwen4-35B-A3B-UD-IQ2_XXS shards into REAP-pruned GGUFs.

Preserves all original GGUF v3 KV metadata verbatim (except updating
`qwen4exp.expert_count` to M), slices blk.{0..39}.ffn_{gate,up,down}_exps.weight
and blk.{0..39}.ffn_gate_inp.weight to the top-M surviving experts from
reap_40layer_saliency.json in raw quantized bytes (zero re-quantization loss),
keeps all dense/GDN/QSA/MTP/PLE-engram tensors intact, and links/copies shard 2.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import gguf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gguf_inspect import Reader  # noqa: E402

DEFAULT_SHARD1 = ROOT / "tools" / "models" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
DEFAULT_SHARD2 = ROOT / "tools" / "models" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
DEFAULT_SALIENCY = ROOT / "benchmarks" / "results" / "reap_40layer_saliency.json"
DEFAULT_OUT_DIR = ROOT / "tools" / "models" / "reap"

UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
SCALAR_FMT = {
    UINT8: "<B",
    INT8: "<b",
    UINT16: "<H",
    INT16: "<h",
    UINT32: "<I",
    INT32: "<i",
    FLOAT32: "<f",
    BOOL: "<B",
    UINT64: "<Q",
    INT64: "<q",
    FLOAT64: "<d",
}

SLICE_TENSOR_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_exps|ffn_up_exps|ffn_down_exps|ffn_gate_inp)\.weight$")


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f) -> str:
    return f.read(_read_u64(f)).decode("utf-8", errors="replace")


def _skip_val_payload(f, vtype: int) -> Any:
    if vtype in SCALAR_FMT:
        fmt = SCALAR_FMT[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == STRING:
        return _read_str(f)
    if vtype == ARRAY:
        etype = _read_u32(f)
        count = _read_u64(f)
        first = None
        for i in range(count):
            v = _skip_val_payload(f, etype)
            if i == 0:
                first = v
        return (etype, count, first)
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def quant_geom(tid: int) -> tuple[int, int]:
    qt = gguf.GGMLQuantizationType(tid)
    return gguf.GGML_QUANT_SIZES[qt]


def tensor_nbytes(dims: list[int], tid: int) -> int:
    qk, bsz = quant_geom(tid)
    if dims[0] % qk != 0:
        raise ValueError(f"ne0={dims[0]} not divisible by qk={qk} for type {tid}")
    rows = 1
    for d in dims[1:]:
        rows *= d
    return rows * (dims[0] // qk) * bsz


def parse_gguf_layout(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path} is not GGUF: {magic!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        if version != 3:
            raise ValueError(f"Expected GGUF v3, got v{version}")

        kvs: list[tuple[str, bytes, Any]] = []
        align = 32
        for _ in range(kv_count):
            key = _read_str(f)
            val_start = f.tell()
            vtype = _read_u32(f)
            parsed = _skip_val_payload(f, vtype)
            val_end = f.tell()
            f.seek(val_start)
            raw_val = f.read(val_end - val_start)
            kvs.append((key, raw_val, parsed))
            if key == "general.alignment":
                align = int(parsed)

        tensors: list[dict[str, Any]] = []
        for _ in range(tensor_count):
            name = _read_str(f)
            ndims = _read_u32(f)
            dims = list(struct.unpack(f"<{ndims}Q", f.read(8 * ndims)))
            ttype = _read_u32(f)
            offset = _read_u64(f)
            nbytes = tensor_nbytes(dims, ttype)
            tensors.append({
                "name": name,
                "dims": dims,
                "type": ttype,
                "offset": offset,
                "nbytes": nbytes,
            })

        pos = f.tell()
        data_offset = ((pos + align - 1) // align) * align

    file_size = path.stat().st_size
    by_off = sorted(tensors, key=lambda t: t["offset"])
    for i, t in enumerate(by_off):
        nxt = by_off[i + 1]["offset"] if i + 1 < len(by_off) else (file_size - data_offset)
        if t["nbytes"] > nxt - t["offset"]:
            raise ValueError(
                f"Size mismatch for {t['name']}: computed {t['nbytes']} > gap {nxt - t['offset']}"
            )

    return {
        "version": version,
        "align": align,
        "kvs": kvs,
        "tensors": tensors,
        "data_offset": data_offset,
    }


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def copy_range(src, dst, offset: int, nbytes: int, buf_size: int = 8 * 1024 * 1024) -> None:
    src.seek(offset)
    rem = nbytes
    while rem > 0:
        chunk = src.read(min(buf_size, rem))
        if not chunk:
            raise EOFError(f"Unexpected EOF copying {nbytes} bytes at {offset} (rem={rem})")
        dst.write(chunk)
        rem -= len(chunk)


def slice_model(
    src_shard1: Path,
    src_shard2: Path,
    saliency: dict[str, Any],
    m_keep: int,
    out_dir: Path,
    copy_shard2: bool = False,
    slice_mtp: bool = True,
) -> tuple[Path, Path]:
    t0 = time.perf_counter()
    layout = parse_gguf_layout(src_shard1)
    align = layout["align"]
    layers_meta = {int(item["layer"]): item for item in saliency["layers"]}
    if len(layers_meta) < 40:
        raise ValueError(f"Expected 40 layers in saliency JSON, got {len(layers_meta)}")

    # Sort surviving expert indices ascending to preserve monotonic reads and relative ordering.
    keep_by_layer: dict[int, list[int]] = {}
    for l in range(40):
        rank_order = layers_meta[l]["rank_order"]
        keep_by_layer[l] = sorted(int(x) for x in rank_order[:m_keep])
    if slice_mtp:
        keep_by_layer[40] = list(keep_by_layer[39])

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"Qwen4-35B-A3B-REAP{m_keep}-UD-IQ2_XXS"
    dst1 = out_dir / f"{stem}-00001-of-00002.gguf"
    dst2 = out_dir / f"{stem}-00002-of-00002.gguf"

    # Update qwen4exp.expert_count -> M
    new_kvs: list[tuple[str, bytes]] = []
    updated_expert_count = False
    for key, raw_val, _ in layout["kvs"]:
        if key == "qwen4exp.expert_count":
            new_kvs.append((key, struct.pack("<II", UINT32, m_keep)))
            updated_expert_count = True
        else:
            new_kvs.append((key, raw_val))
    if not updated_expert_count:
        raise KeyError("qwen4exp.expert_count not found in GGUF metadata")

    # Plan output tensor geometry and offsets
    new_tensors: list[dict[str, Any]] = []
    cur_off = 0
    for t in layout["tensors"]:
        cur_off = ((cur_off + align - 1) // align) * align
        m = SLICE_TENSOR_RE.match(t["name"])
        layer_idx = int(m.group(1)) if m else -1
        kind = m.group(2) if m else ""
        if m and layer_idx in keep_by_layer:
            dims = list(t["dims"])
            if kind == "ffn_gate_inp":
                if len(dims) != 2 or dims[1] != 256:
                    raise ValueError(f"Unexpected dims for {t['name']}: {dims}")
                new_dims = [dims[0], m_keep]
                slice_bytes = t["nbytes"] // 256
            else:
                if len(dims) != 3 or dims[2] != 256:
                    raise ValueError(f"Unexpected dims for {t['name']}: {dims}")
                new_dims = [dims[0], dims[1], m_keep]
                slice_bytes = t["nbytes"] // 256
            new_nbytes = slice_bytes * m_keep
            new_tensors.append({
                **t,
                "new_dims": new_dims,
                "new_offset": cur_off,
                "new_nbytes": new_nbytes,
                "slice_layer": layer_idx,
                "slice_bytes": slice_bytes,
            })
        else:
            new_tensors.append({
                **t,
                "new_dims": list(t["dims"]),
                "new_offset": cur_off,
                "new_nbytes": t["nbytes"],
                "slice_layer": None,
                "slice_bytes": 0,
            })
        cur_off += new_tensors[-1]["new_nbytes"]

    # Build header + KV + tensor info directory
    hdr = bytearray()
    hdr += struct.pack("<4sIQQ", b"GGUF", layout["version"], len(new_tensors), len(new_kvs))
    for key, raw_val in new_kvs:
        hdr += _pack_str(key)
        hdr += raw_val
    for nt in new_tensors:
        hdr += _pack_str(nt["name"])
        dims = nt["new_dims"]
        hdr += struct.pack("<I", len(dims))
        hdr += struct.pack(f"<{len(dims)}Q", *dims)
        hdr += struct.pack("<IQ", nt["type"], nt["new_offset"])

    pad = ((len(hdr) + align - 1) // align) * align - len(hdr)
    if pad:
        hdr += b"\x00" * pad

    src_data_off = layout["data_offset"]
    with src_shard1.open("rb") as src, dst1.open("wb") as dst:
        dst.write(hdr)
        for nt in new_tensors:
            # Pad to aligned tensor offset
            cur_rel = dst.tell() - len(hdr)
            if cur_rel < nt["new_offset"]:
                dst.write(b"\x00" * (nt["new_offset"] - cur_rel))
            elif cur_rel != nt["new_offset"]:
                raise AssertionError(f"Offset desync on {nt['name']}: {cur_rel} != {nt['new_offset']}")

            if nt["slice_layer"] is None:
                copy_range(src, dst, src_data_off + nt["offset"], nt["nbytes"])
            else:
                sb = nt["slice_bytes"]
                src.seek(src_data_off + nt["offset"])
                tensor_buf = memoryview(src.read(nt["nbytes"]))
                if len(tensor_buf) != nt["nbytes"]:
                    raise EOFError(f"Short read on {nt['name']}: {len(tensor_buf)}/{nt['nbytes']}")
                for e in keep_by_layer[nt["slice_layer"]]:
                    dst.write(tensor_buf[e * sb : (e + 1) * sb])

    # Link or copy shard 2 (per_layer_token_embd.weight, intact)
    if dst2.exists():
        dst2.unlink()
    if not copy_shard2:
        try:
            os.link(src_shard2, dst2)
            shard2_mode = "hardlink"
        except OSError:
            shutil.copy2(src_shard2, dst2)
            shard2_mode = "copy"
    else:
        shutil.copy2(src_shard2, dst2)
        shard2_mode = "copy"

    # Quick structural check via gguf_inspect.Reader
    r_chk = Reader(dst1)
    m_chk, t_chk = r_chk.read()
    assert m_chk["qwen4exp.expert_count"] == m_keep
    assert len(t_chk) == len(layout["tensors"])

    dt = time.perf_counter() - t0
    print(
        f"[slice M={m_keep}] wrote {dst1.name} ({dst1.stat().st_size / 2**30:.2f} GiB) + "
        f"{dst2.name} ({shard2_mode}) in {dt:.1f}s",
        flush=True,
    )
    return dst1, dst2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-shard1", type=Path, default=DEFAULT_SHARD1)
    ap.add_argument("--src-shard2", type=Path, default=DEFAULT_SHARD2)
    ap.add_argument("--saliency", type=Path, default=DEFAULT_SALIENCY)
    ap.add_argument("--keep-m", default="128,104")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--copy-shard2", action="store_true")
    ap.add_argument("--no-slice-mtp", action="store_true", help="Keep blk.40 MTP experts at 256 (note: llama.cpp check_tensor_dims requires blk.40 == expert_count)")
    args = ap.parse_args()

    saliency = json.loads(args.saliency.read_text(encoding="utf-8"))
    for ms in args.keep_m.split(","):
        m_keep = int(ms.strip())
        slice_model(
            args.src_shard1,
            args.src_shard2,
            saliency,
            m_keep,
            args.out_dir,
            copy_shard2=args.copy_shard2,
            slice_mtp=not args.no_slice_mtp,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
