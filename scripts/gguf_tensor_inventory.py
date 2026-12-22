"""Print 'name nbytes shard abs_offset' for every tensor of a split GGUF.

abs_offset is the absolute byte offset of the tensor data in its shard file,
for engine/runtime/model_store_test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import gguf

first = Path(sys.argv[1])
if "-00001-of-" in first.name:
    prefix = first.name.split("-00001-of-")[0]
    shards = sorted(first.parent.glob(f"{prefix}-*-of-*.gguf"))
else:
    shards = [first]

for shard_idx, shard in enumerate(shards):
    r = gguf.GGUFReader(str(shard), "r")
    for t in r.tensors:
        print(f"{t.name} {t.n_bytes} {shard_idx} {t.data_offset}")
