"""Print GGUF tensor byte sizes inferred from sorted offsets."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_inspect import Reader  # noqa: E402

prefix = sys.argv[2] if len(sys.argv) > 2 else "blk.0."
r = Reader(Path(sys.argv[1]))
_, tensors = r.read()
tensors = [t for t in tensors if t["name"].startswith(prefix)]
tensors.sort(key=lambda t: t["offset"])
prev = None
for t in tensors:
    size = (t["offset"] - prev) if prev is not None else 0
    n = 1
    for d in t["dims"]:
        n *= d
    bpw = (size * 8 / n) if size and n else 0
    print(f"{t['name']:44s} type={t['type']:3d} dims={str(t['dims']):24s} "
          f"nel={n:>10d} size={size:>10d} bpw={bpw:.3f}")
    prev = t["offset"]
