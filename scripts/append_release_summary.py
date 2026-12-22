"""Append a measured Before/After table to docs/VERIFICATION_REPORT.md."""
from __future__ import annotations

import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
REPORT = ROOT / "docs" / "VERIFICATION_REPORT.md"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def main() -> None:
    engram = load("engram_fix_latest.json")
    cpu = load("cpu_vpmaddubsw_latest.json")
    async_kv = load("async_kv_recall_latest.json")
    dynamic = load("dynamic_lod_pareto_latest.json")
    cuda = load("cuda_sm86_latest.json")

    lines = [
        "",
        "---",
        "",
        f"## End-to-end Before vs After — {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "| Metric | Before | After | Source |",
        "|---|---:|---:|---|",
    ]
    for row in engram["results"]:
        lines.append(
            f"| {row['config']} prefill / decode tok/s | "
            f"{row['prompt_eval_tok_s']} / {row['decode_tok_s']} | - | engram_fix_latest.json |"
        )
    for row in cpu["bench"]:
        lines.append(
            f"| {row['working_set']} {row['bits']}-bit GB/s | {row['scalar_gbps']} | "
            f"{row['vpmaddubsw_gbps']} ({row['speedup']}x) | cpu_vpmaddubsw_latest.json |"
        )
    row = async_kv["results"][0]
    lines += [
        f"| Async stall ms/step | {row['sync']['stall_ms_per_step']} | "
        f"{row['async']['stall_ms_per_step']} | async_kv_recall_latest.json |",
        f"| Compute utilization % | {row['sync']['compute_utilization_pct']} | "
        f"{row['async']['compute_utilization_pct']} | async_kv_recall_latest.json |",
        f"| p99 step latency ms | {row['sync']['p99_ms']} | "
        f"{row['async']['p99_ms']} | async_kv_recall_latest.json |",
        f"| Dynamic LOD cosine 0% -> 100% refinement | "
        f"{dynamic['results'][0]['cosine_similarity_vs_full_precision']} -> "
        f"{dynamic['results'][-1]['cosine_similarity_vs_full_precision']} | "
        f"bytes 0.75 -> 1.50 GB/token | dynamic_lod_pareto_latest.json |",
        f"| CUDA sm_86 | - | {cuda['status']} | cuda_sm86_latest.json |",
        "",
        "Engram spillover target 0.00 MiB NOT met (139–323 MiB growth measured). "
        "No 100 tok/s claim is made.",
        "",
    ]
    with REPORT.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"Appended {len(lines)} lines to {REPORT}")


if __name__ == "__main__":
    main()
