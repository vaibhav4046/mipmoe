"""Minimal GGUF v3 metadata reader - no dependencies beyond the stdlib.

Only reads the header/KV/tensor-info directory; never loads tensor bytes.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

# GGUF value type codes
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
SCALARS = {UINT8: "<B", INT8: "<b", UINT16: "<H", INT16: "<h", UINT32: "<I", INT32: "<i", FLOAT32: "<f", BOOL: "<?",
           UINT64: "<Q", INT64: "<q", FLOAT64: "<d"}


class Reader:
    def __init__(self, path: Path):
        self.f = path.open("rb")
        magic = self.f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file: {magic!r}")
        self.version = self.u32()
        self.tensor_count = self.u64()
        self.kv_count = self.u64()

    def raw(self, n: int) -> bytes:
        data = self.f.read(n)
        if len(data) != n:
            raise EOFError(f"wanted {n} bytes, got {len(data)}")
        return data

    def u32(self) -> int:
        return struct.unpack("<I", self.raw(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.raw(8))[0]

    def string(self) -> str:
        return self.raw(self.u64()).decode("utf-8", errors="replace")

    def value(self, vtype: int):
        if vtype in SCALARS:
            return struct.unpack(SCALARS[vtype], self.raw(struct.calcsize(SCALARS[vtype])))[0]
        if vtype == STRING:
            return self.string()
        if vtype == ARRAY:
            etype = self.u32()
            count = self.u64()
            # Must CONSUME every element or the reader desynchronizes; only
            # retain a short preview for printing.
            kept = []
            for i in range(count):
                v = self.value(etype)
                if i < 8:
                    kept.append(v)
            if count > 8:
                kept.append("...")
                kept.append(f"( total={count} )")
            return kept
        raise ValueError(f"unknown GGUF type {vtype}")

    def read(self):
        meta = {}
        for _ in range(self.kv_count):
            key = self.string()
            meta[key] = self.value(self.u32())
        tensors = []
        for _ in range(self.tensor_count):
            name = self.string()
            ndims = self.u32()
            dims = [self.u64() for _ in range(ndims)]
            dtype = self.u32()
            offset = self.u64()
            tensors.append({"name": name, "dims": dims, "type": dtype, "offset": offset})
        # GGUF tensor data is aligned to `general.alignment` (default 32).
        # Offsets in tensor info are relative to that aligned origin.
        pos = self.f.tell()
        align = int(meta.get("general.alignment", 32))
        self.data_offset = ((pos + align - 1) // align) * align
        self.f.close()
        return meta, tensors


def main() -> int:
    path = Path(sys.argv[1])
    r = Reader(path)
    meta, tensors = r.read()
    print(f"version={r.version} tensors={len(tensors)} kv={len(meta)}")
    for key in ("general.architecture", "general.name", "expert_count", "expert_used_count"):
        if key in meta:
            print(f"{key}={meta[key]}")
    want = sys.argv[2] if len(sys.argv) > 2 else ""
    hits = [t for t in tensors if want.lower() in t["name"].lower()]
    for t in hits[:60]:
        print(f"{t['name']}  dims={t['dims']} type={t['type']} offset={t['offset']}")
    print(f"-- matched {len(hits)} of {len(tensors)} tensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
