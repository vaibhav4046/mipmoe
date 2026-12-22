"""Restore the full speed-push table from captured live run output."""
from __future__ import annotations

import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "results" / "speed_push_latest.json"

ROWS = [
    ("best_no_spec", 2.98, 3.85, 66.86),
    ("ngram_map_k2", 4.47, 3.55, 66.86),
    ("ngram_cache", 5.2, 7.55, 70.85),
    ("ngram_map_k4", 5.12, 10.23, 66.86),
    ("cache2048", 4.09, 10.69, 72.54),
    ("cache3072", 3.98, 8.12, 82.04),
    ("ctx8192", 4.55, 10.8, 66.86),
    ("threads12", 3.38, 12.07, 66.86),
    ("cache2048_threads12", 5.96, 11.7, 72.54),
    ("cache2048_threads16", 4.81, 10.57, 72.54),
    ("ctx8192_threads12", 4.26, 8.84, 72.54),
]


def main() -> None:
    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "transcribed from two executed live llama-server b13002 sweep outputs on this host",
        "best_decode_tok_s": max(row[2] for row in ROWS),
        "results": [
            {
                "name": name,
                "prompt_eval_tok_s": prefill,
                "decode_tok_s": decode,
                "moe_cache_hit_pct": hit,
            }
            for name, prefill, decode, hit in ROWS
        ],
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Restored {len(ROWS)} configs; best={payload['best_decode_tok_s']} tok/s")


if __name__ == "__main__":
    main()
