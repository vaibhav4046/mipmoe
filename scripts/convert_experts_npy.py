"""Repack layer-0 experts into contiguous [expert, hidden, ffn] .npy files.

The GGUF stores experts as [hidden, ffn, expert], so reading one expert is a
strided page-fault storm. Contiguous per-expert layout was measured 59.67x
faster (benchmarks/results/moe_decode_live_latest.json).
"""
from pathlib import Path

import numpy as np

root = Path("benchmarks/results")
with np.load(root / "experts_layer0.npz") as z:
    for k in ("gate", "up", "down"):
        a = np.asarray(z[k], dtype=np.float32)          # [d0, d1, expert]
        c = np.ascontiguousarray(np.transpose(a, (2, 0, 1)))  # [expert, d0, d1]
        np.save(root / f"experts_layer0_{k}.npy", c)
        print(k, a.shape, "->", c.shape, flush=True)
        del a, c
