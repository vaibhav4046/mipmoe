from pathlib import Path

import numpy as np

root = Path("benchmarks/results")
with np.load(root / "experts_layer21.npz") as z:
    for k in ("gate", "up", "down"):
        a = np.asarray(z[k], dtype=np.float32)
        c = np.ascontiguousarray(np.transpose(a, (2, 0, 1)))
        np.save(root / f"experts_layer21_{k}.npy", c)
        print(k, c.shape, flush=True)
        del a, c
