"""Compare REAP-saliency masks vs real-traffic frequency masks on held-out routing.

Uses the captured think-infer trace (/root/routing_real.bin). Per layer the
records are split 60% calibration / 40% held-out, masks are built from the
calibration half only, and retention is measured on the held-out half.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_routing_dump as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "results" / "mask_comparison_real_routing.json"
SAL = ROOT / "benchmarks" / "results" / "reap_40layer_saliency.json"
BUDGETS = (128, 160)


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/root/routing_real.bin")
    recs = A.parse(path)
    per_layer = defaultdict(list)
    for layer, ids, _w in recs:
        per_layer[layer].append(np.asarray(ids))

    sal = {x["layer"]: np.array(x["rank_order"]) for x in json.loads(SAL.read_text(encoding="utf-8"))["layers"]}

    rows = []
    for layer in sorted(per_layer):
        lst = per_layer[layer]
        cut = max(1, int(0.6 * len(lst)))
        calib = np.concatenate(lst[:cut])
        held = np.concatenate(lst[cut:])
        if len(held) == 0:
            continue
        held_counts = np.bincount(held, minlength=256).astype(float)
        calib_counts = np.bincount(calib, minlength=256).astype(float)
        freq_rank = np.argsort(-calib_counts)
        sal_rank = sal.get(layer, np.arange(256))
        row = {"layer": layer}
        for m in BUDGETS:
            sal_mask = np.zeros(256, bool); sal_mask[sal_rank[:m]] = True
            frq_mask = np.zeros(256, bool); frq_mask[freq_rank[:m]] = True
            row[f"saliency_{m}"] = round(float(held_counts[sal_mask].sum() / held_counts.sum()), 4)
            row[f"frequency_{m}"] = round(float(held_counts[frq_mask].sum() / held_counts.sum()), 4)
            row[f"jaccard_{m}"] = round(float((sal_mask & frq_mask).sum() / max(1, (sal_mask | frq_mask).sum())), 4)
        rows.append(row)

    def mean(key):
        return round(float(np.mean([r[key] for r in rows])), 4)

    summary = {k: mean(k) for k in ("saliency_128", "frequency_128", "saliency_160", "frequency_160",
                                    "jaccard_128", "jaccard_160")}
    l21 = next((r for r in rows if r["layer"] == 21), None)
    l15 = next((r for r in rows if r["layer"] == 15), None)
    report = {
        "source": str(path),
        "split": "60% calibration / 40% held-out records per layer",
        "metric": "fraction of held-out routing selections covered by the mask",
        "summary_mean_over_layers": summary,
        "layer_21": l21,
        "layer_15": l15,
        "per_layer": rows,
        "note": "one-shot dump has zero weights; retention is selection-count based. "
                "Small sample (10 records/layer).",
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("L21", json.dumps(l21))
    print("L15", json.dumps(l15))
    print("Saved", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
