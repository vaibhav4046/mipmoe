"""Analyze a think-infer --dump-routing trace with the REAP128 mask.

Record format (generate.cpp:1693): int32 layer, int32 k, k int32 ids, k float weights.
Measures, on REAL routing from the real model:
  - per-layer routed-expert histogram and gate mass
  - for layer 21: how much gate mass the REAP128 kept set captures
  - the same for every layer, to show where the mask is weakest
"""
from __future__ import annotations

import json
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "results" / "routing_real_analysis.json"
SAL = ROOT / "benchmarks" / "results" / "reap_40layer_saliency.json"


def parse(path: Path):
    data = path.read_bytes()
    off = 0
    records = []
    while off + 8 <= len(data):
        layer, k = struct.unpack_from("<ii", data, off)
        off += 8
        ids = np.frombuffer(data, dtype="<i4", count=k, offset=off)
        off += 4 * k
        w = np.frombuffer(data, dtype="<f4", count=k, offset=off)
        off += 4 * k
        records.append((layer, ids, w))
    return records


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/root/routing_real.bin")
    if not path.exists():
        raise SystemExit(f"missing routing dump {path}")
    records = parse(path)
    layers = defaultdict(lambda: {"counts": np.zeros(256), "mass": np.zeros(256), "tokens": 0})
    for layer, ids, w in records:
        e = layers[layer]
        np.add.at(e["counts"], ids, 1)
        np.add.at(e["mass"], ids, w)
        e["tokens"] += 1

    sal = json.loads(SAL.read_text(encoding="utf-8"))
    rank = {x["layer"]: np.array(x["rank_order"]) for x in sal["layers"]}

    per_layer = []
    for layer in sorted(layers):
        e = layers[layer]
        kept = rank.get(layer, np.arange(256))[:128]
        has_weights = e["mass"].sum() > 1e-6
        if has_weights:
            # gate-mass retention (serve-path traces carry true weights)
            dist = e["mass"] / e["mass"].sum()
            metric_name, retention = "reap128_gate_mass_retention", float(dist[kept].sum())
        else:
            # one-shot --dump-routing writes zero weights; use selection counts
            dist = e["counts"] / e["counts"].sum()
            metric_name, retention = "reap128_selection_retention", float(dist[kept].sum())
        # concentration of the distribution actually emitted
        nz = dist[dist > 0]
        ent = float(-(nz * np.log2(nz)).sum() / np.log2(256))
        per_layer.append({
            "layer": layer,
            "records": e["tokens"],
            "active_experts": int((e["counts"] > 0).sum()),
            "metric": metric_name,
            "reap128_retention": round(retention, 4),
            "normalized_entropy": round(ent, 4),
        })
        print(f"L{layer:>2}: records={e['tokens']:>3} active={int((e['counts']>0).sum()):>3} "
              f"{metric_name}={retention:.4f} entropy={ent:.4f}", flush=True)

    l21 = next((p for p in per_layer if p["layer"] == 21), None)
    worst = min(per_layer, key=lambda p: p["reap128_retention"]) if per_layer else None
    report = {
        "source": str(path),
        "records_total": len(records),
        "layers_seen": len(per_layer),
        "per_layer": per_layer,
        "layer_21": l21,
        "worst_layer": worst,
        "mean_reap128_retention": round(
            float(np.mean([p["reap128_retention"] for p in per_layer])), 4) if per_layer else None,
        "note": "one-shot --dump-routing writes zero weights (generate.cpp:1740-1750), "
                "so retention is measured on selection counts",
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("layer_21", "worst_layer", "mean_reap128_retention")}, indent=2))
    print("Saved", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
