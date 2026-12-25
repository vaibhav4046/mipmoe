"""Is a speed result real? Gates over the runs that ``bench_new_text_drafter.py`` saves (``benchmarks/results``).

    python -m benchmarks.verify_result RESULTS.json --a off-t6 --b on-t6 [--perplexity 13.417 13.444]

A run counts only with free RAM. Each arm needs three runs. The arms must use the same settings. The new arm may not take
more shared GPU memory than the old one (some is normal for this engine). A worse score on a fixed text fails.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

MIN_RUNS = 3
MIN_FREE_RAM_GB = 0.5               # below this the machine pages, and the number says more about the disk than the engine
MORE_SHARED_MB = 512.0
MAX_PERPLEXITY_RISE = 0.05
SAME = ("model", "ctx", "ubatch", "max_tokens", "flags")


def _arm(runs: list[dict]) -> dict:
    good = [r for r in runs if (r.get("telemetry") or {}).get("min_ram_avail_gb", 0) >= MIN_FREE_RAM_GB and not r.get("error")]
    speeds = [r["decode_tok_s_median"] for r in good]
    return {"runs": len(good), "discarded": len(runs) - len(good), "speeds": speeds,
            "median": statistics.median(speeds) if speeds else None,
            "vram_mib": max((r["telemetry"].get("peak_dedicated_vram_mib", 0) for r in good), default=None),
            "shared_growth_mb": statistics.median([r["telemetry"].get("shared_gpu_memory_growth_mb", 0) for r in good]) if good else None,
            "free_ram_min_gb": min((r["telemetry"]["min_ram_avail_gb"] for r in good), default=None),
            "pagefile_delta_mib": [r.get("pagefile_delta_mib") for r in good]}


def compare(a_runs: list[dict], b_runs: list[dict], perplexity: tuple[float, float] | None = None) -> dict:
    """The verdict on arm B against arm A: VERIFIED, or INVALID with the first gate that failed."""
    a, b = _arm(a_runs), _arm(b_runs)
    why = ""
    differ = [key for key in SAME if len({json.dumps(r.get(key), sort_keys=True) for r in a_runs + b_runs}) > 1]
    if differ:
        why = "the settings differ: " + ", ".join(differ)
    elif min(a["runs"], b["runs"]) < MIN_RUNS:
        why = f"fewer than {MIN_RUNS} runs with free RAM in an arm (a {a['runs']}, b {b['runs']})"
    elif b["shared_growth_mb"] - a["shared_growth_mb"] > MORE_SHARED_MB:
        why = f"arm b takes {b['shared_growth_mb'] - a['shared_growth_mb']:.0f} MB more shared GPU memory"
    elif perplexity and perplexity[1] - perplexity[0] > MAX_PERPLEXITY_RISE:
        why = f"perplexity rose from {perplexity[0]} to {perplexity[1]}"
    return {"status": "INVALID" if why else "VERIFIED", "why": why, "a": a, "b": b,
            "perplexity": list(perplexity) if perplexity else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--a", required=True, help="label start of the old arm")
    parser.add_argument("--b", required=True, help="label start of the new arm")
    parser.add_argument("--perplexity", type=float, nargs=2, metavar=("OLD", "NEW"))
    args = parser.parse_args()
    rows = json.loads(args.results.read_text("utf-8"))["rows"]
    arm = lambda start: [r for r in rows if str(r.get("label", "")).startswith(start + "-")]
    verdict = compare(arm(args.a), arm(args.b), tuple(args.perplexity) if args.perplexity else None)
    print(json.dumps(verdict, indent=1))
    return 0 if verdict["status"] == "VERIFIED" else 1


if __name__ == "__main__":
    sys.exit(main())
