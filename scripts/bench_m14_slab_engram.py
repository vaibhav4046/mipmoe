"""M14 verification: zero-RAM Engram direct-read throughput."""
from __future__ import annotations

import datetime
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))

from engine.kv.qsa_paged_kv import _UncachedIO  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "m14_slab_engram_latest.json"
ENGRAM = ROOT / "tools" / "models" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
ROW_BYTES = 90          # one PLE row
ROWS_PER_TOKEN = 16     # bigram + trigram hashes


def engram_direct_read(reads: int = 64) -> dict:
    """Measure 16-row direct reads (zero page cache) from the real PLE shard.

    Unbuffered reads must be a whole number of 512-byte sectors, so the
    1,440 payload bytes are fetched as 2,048 (one aligned sector group).
    """
    if not ENGRAM.exists():
        return {"error": "PLE shard not present"}
    fetch = ((ROW_BYTES * ROWS_PER_TOKEN) + 511) // 512 * 512  # 2048
    io = _UncachedIO(ENGRAM, fetch)
    rng = np.random.default_rng(5)
    max_off = (ENGRAM.stat().st_size - fetch) // 512 * 512
    offsets = [int(rng.integers(0, max_off)) // 512 * 512 for _ in range(reads)]
    t0 = time.perf_counter()
    total = 0
    for off in offsets:
        total += len(io.pread(fetch, off))
    dt = max(1e-9, time.perf_counter() - t0)
    io.close()
    per_token_us = dt / reads * 1e6
    return {
        "reads": reads,
        "useful_bytes_per_read": ROW_BYTES * ROWS_PER_TOKEN,
        "sector_aligned_fetch_bytes": fetch,
        "total_mib": round(total / 2**20, 3),
        "mib_per_s": round(total / 2**20 / dt, 2),
        "us_per_token_read": round(per_token_us, 2),
        "hideable_behind_2_layers_ms": round(per_token_us / 1000.0, 4),
        "note": "unbuffered O_DIRECT-style reads; hideable if well under a decode step",
    }


def main() -> int:
    report = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "MEASURED on this host",
        "engram_direct_read": engram_direct_read(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
