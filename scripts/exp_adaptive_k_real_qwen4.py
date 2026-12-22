"""Phase 0: adaptive-k gate-mass distribution on the REAL Qwen4 layer-0 router.

Answers: for real prompts, how many of the top-8 experts are needed to reach
90/95/99% of the selected gate mass? That is the byte-saving upper bound for
confidence-gated routing (no retraining, no synthetic weights).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import exp_domain_expert_pruning as X  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "adaptive_k_real_qwen4.json"


def main() -> int:
    gguf = ROOT / "tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
    ent = X.ENTERPRISE_PROMPTS
    gen = X.GENERAL_PROMPTS
    wr, acts = X.load_real_router_acts(gguf, 0, {"ent": ent, "gen": gen})
    report = {"source": "real Qwen4 layer-0 router + real token embeddings"}
    for name, x in acts.items():
        idx, w = X.route(x, wr, 8)
        cum = np.cumsum(np.sort(w, axis=-1)[:, ::-1], axis=-1)
        rows = {}
        for target in (0.90, 0.95, 0.99):
            k_needed = np.argmax(cum >= target, axis=-1) + 1
            rows[str(target)] = {
                "mean_k": round(float(k_needed.mean()), 3),
                "median_k": float(np.median(k_needed)),
                "p90_k": float(np.percentile(k_needed, 90)),
                "mass_fraction_with_k": round(float(k_needed.mean()) / 8, 4),
            }
        report[name] = rows
        print(name, json.dumps(rows))
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
