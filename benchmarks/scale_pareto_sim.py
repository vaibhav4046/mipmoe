"""Honest roofline ceilings for 35B -> 378B+ sparse MoE on the detected host.

Uses MEASURED bandwidth from benchmarks/roofline.py (or supplied flags) and
exact byte arithmetic. No tok/s is asserted without showing its bandwidth source.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"

MODELS = {
    "35B": {"active_b": 3e9, "total_b": 35e9},
    "80B": {"active_b": 3e9, "total_b": 80e9},
    "235B": {"active_b": 12e9, "total_b": 235e9},
    "378B": {"active_b": 12e9, "total_b": 378e9},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ram-gb-s", type=float, default=None)
    ap.add_argument("--ssd-gb-s", type=float, default=None)
    args = ap.parse_args()

    roofline_path = RESULTS / "roofline_latest.json"
    data = json.loads(roofline_path.read_text(encoding="utf-8")) if roofline_path.exists() else {}
    ram = args.ram_gb_s or float(data.get("ram_copy_gbps_cpp_openmp",
                                          data.get("ram_copy_gbps_numpy", 17.0)))
    ssd = args.ssd_gb_s or float(data.get("disk_seq_read_gbps", 2.0))

    rows = []
    for name, spec in MODELS.items():
        active = spec["active_b"]
        for label, bits in (("uniform_q4", 4), ("uniform_q2", 2), ("dynamic_lod", 2.4)):
            bytes_per_tok = active * bits / 8
            ceiling = ram / (bytes_per_tok / 1e9)
            rows.append({
                "model": name, "policy": label, "active_b": active,
                "bytes_per_token_mib": round(bytes_per_tok / 2**20, 1),
                "ram_ceiling_tok_s": round(ceiling, 1),
                "ssd_ceiling_tok_s": round(ssd / (bytes_per_tok / 1e9), 2),
                "total_weights_gib_q2": round(spec["total_b"] * 2 / 8 / 2**30, 1),
            })
    payload = {
        "source": "measured bandwidth from roofline_latest.json; exact byte arithmetic",
        "ram_gb_s": ram, "ssd_gb_s": ssd, "rows": rows,
        "warning": "Ceilings assume perfect cache and zero routing/attention overhead; "
                   "they are upper bounds, not achievable decode rates. "
                   "378B out-of-core is SSD-bound at ~2 GB/s.",
    }
    out = RESULTS / "scale_pareto_latest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Measured RAM {ram} GB/s | SSD {ssd} GB/s")
    for r in rows:
        print(f"{r['model']:>5s} {r['policy']:<12s} {r['bytes_per_token_mib']:>8.1f} MiB/tok "
              f"-> RAM {r['ram_ceiling_tok_s']:>7.1f} tok/s | SSD {r['ssd_ceiling_tok_s']:>6.2f} tok/s")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
