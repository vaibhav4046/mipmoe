"""Buffered vs FILE_FLAG_NO_BUFFERING top-512 QSA block gathers on D:."""
from __future__ import annotations

import datetime
import json
import random
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.kv.qsa_paged_kv import QSAPagedKV  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "direct_read_latest.json"
POOL_MB = 256
TOP_K = 512
TRIALS = 30


def measure(store: QSAPagedKV, ids: list[int]) -> dict:
    samples = []
    for _ in range(TRIALS):
        t0 = time.perf_counter()
        store.gather(ids, promote=False)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": round(statistics.median(samples), 4),
        "p95_ms": round(sorted(samples)[int(0.95 * len(samples))], 4),
        "mb_per_s": round((len(ids) * store.bytes_per_block / 1e6)
                          / (statistics.median(samples) / 1000.0), 2),
    }


def main() -> None:
    rng = random.Random(42)
    path = ROOT / "benchmarks" / "results" / "direct_pool.bin"
    total_tokens = (POOL_MB * 1024 * 1024 // 5760 // 4) * 4
    buffered = QSAPagedKV(path, total_tokens=total_tokens, hot_ram_bytes=1)
    chunk = bytes(rng.getrandbits(8) for _ in range(1024 * 1024))
    for offset in range(0, buffered.file_size, len(chunk)):
        buffered._io.pwrite(chunk[: min(len(chunk), buffered.file_size - offset)], offset)
    ids = rng.sample(range(buffered.total_blocks), TOP_K)
    buffered.close()

    results = {}
    for mode in ("buffered", "uncached"):
        store = QSAPagedKV(
            path, total_tokens=total_tokens, hot_ram_bytes=1, uncached=(mode == "uncached")
        )
        try:
            results[mode] = measure(store, ids)
        finally:
            store.close()
    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "measured on this host; top-512 QSA block gathers on D: NVMe",
        "pool_mb": POOL_MB,
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
