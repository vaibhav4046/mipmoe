"""Extract one layer's real MoE expert tensors from the local GGUF shards.

Reads raw quantized bytes (no weight download, no llama.cpp dependency),
dequantizes with ggml-exact routines, and saves a compact .npz for the
live MoE GEMV harness.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from engine.repacker.gguf_dequant import byte_size, dequant_tensor  # noqa: E402
from gguf_inspect import Reader  # noqa: E402

MODEL_DIR = ROOT / "tools" / "models"
PATTERN = "Qwen4-35B-A3B-UD-IQ2_XXS-*.gguf"


def load_shards() -> list[dict]:
    shards = []
    for path in sorted(MODEL_DIR.glob(PATTERN)):
        r = Reader(path)
        meta, tensors = r.read()
        shards.append({"path": path, "meta": meta, "tensors": tensors,
                       "data_offset": r.data_offset, "size": path.stat().st_size})
    return shards


def find_tensor(shards: list[dict], name: str) -> dict:
    for shard in shards:
        for t in shard["tensors"]:
            if t["name"] == name:
                n = 1
                for d in t["dims"]:
                    n *= d
                size = byte_size(t["type"], n) if t["type"] in (16, 17) else n * 4
                if shard["data_offset"] + t["offset"] + size <= shard["size"]:
                    return {**t, "shard": shard, "byte_size": size}
    raise KeyError(f"tensor {name} not found with sufficient bytes in any shard")


def read_tensor(entry: dict) -> np.ndarray:
    shard = entry["shard"]
    start = shard["data_offset"] + entry["offset"]
    with shard["path"].open("rb") as f:
        f.seek(start)
        raw = f.read(entry["byte_size"])
    if len(raw) != entry["byte_size"]:
        raise IOError(f"short read for {entry['name']}: {len(raw)}/{entry['byte_size']}")
    return dequant_tensor(raw, entry["type"], entry["dims"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--out", default="benchmarks/results/experts_layer0.npz")
    args = ap.parse_args()

    shards = load_shards()
    print(f"shards={len(shards)} tensors[0]={len(shards[0]['tensors'])} "
          f"data_offset={shards[0]['data_offset']}")

    l = args.layer
    names = {
        "gate": f"blk.{l}.ffn_gate_exps.weight",
        "up": f"blk.{l}.ffn_up_exps.weight",
        "down": f"blk.{l}.ffn_down_exps.weight",
        "router": f"blk.{l}.ffn_gate_inp.weight",
    }
    arrays = {}
    for key, name in names.items():
        entry = find_tensor(shards, name)
        print(f"{name}: type={entry['type']} dims={entry['dims']} "
              f"bytes={entry['byte_size']:,} shard={entry['shard']['path'].name}")
        arr = read_tensor(entry)
        print(f"  -> {arr.shape} dtype={arr.dtype} "
              f"min={arr.min():.4f} max={arr.max():.4f} "
              f"finite={bool(np.isfinite(arr).all())}")
        arrays[key] = arr

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    print(f"Saved {out} ({out.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
