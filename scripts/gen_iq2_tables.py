"""Extract ggml IQ2 lookup tables from the vendored ggml-common.h into a JSON file.

Parsing the authoritative source avoids transcription errors in the 256/512
entry grid tables.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "tools" / "strata" / "engine" / "third_party" / "strata-ggml" / "ggml" / "src" / "ggml-common.h"
OUT = ROOT / "engine" / "repacker" / "iq2_tables.json"


def extract(name: str, dtype: str) -> np.ndarray:
    text = HEADER.read_text(encoding="utf-8")
    m = re.search(rf"GGML_TABLE_BEGIN\(\s*{re.escape(dtype)}\s*,\s*{name}\s*,\s*(\d+)\s*\)\s*(.*?)GGML_TABLE_END", text, re.S)
    if m is None:
        raise KeyError(f"table {name} not found")
    expected, body = int(m.group(1)), m.group(2)
    values = [int(v, 0) for v in re.findall(r"-?0x[0-9a-fA-F]+|-?\d+", body)]
    if len(values) != expected:
        raise ValueError(f"{name}: expected {expected} values, got {len(values)}")
    return np.array(values, dtype={"uint64_t": np.uint64, "uint8_t": np.uint8}[dtype])


def main() -> int:
    tables = {
        "kmask_iq2xs": extract("kmask_iq2xs", "uint8_t"),
        "ksigns_iq2xs": extract("ksigns_iq2xs", "uint8_t"),
        "iq2xxs_grid": extract("iq2xxs_grid", "uint64_t"),
        "iq2xs_grid": extract("iq2xs_grid", "uint64_t"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("{\n" + ",\n".join(
        f' "{k}": {{"dtype": "{v.dtype}", "values": {json.dumps(v.tolist())}}}' for k, v in tables.items()) + "\n}\n",
        encoding="utf-8", newline="\n")
    for k, v in tables.items():
        print(f"{k}: {v.dtype} {v.shape}")
    print(f"Saved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
