"""Turn a think-infer routing dump into a REAP-schema saliency profile.

The slice tool (scripts/gguf_reap_slice.py) only needs layers[].rank_order, so a
traffic-derived ranking can be substituted for the static saliency profile.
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
OUT = ROOT / "benchmarks" / "results" / "traffic_profile_40layer.json"


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/root/routing_real.bin")
    recs = A.parse(src)
    counts: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(256))
    for layer, ids, _w in recs:
        np.add.at(counts[layer], ids, 1)
    layers = []
    for layer in range(40):
        c = counts.get(layer)
        if c is None or c.sum() == 0:
            # unseen layer: fall back to the saliency order at the end
            rank = list(range(256))
        else:
            # ties broken by ascending id for determinism
            rank = np.lexsort((np.arange(256), -c)).tolist()
        layers.append({
            "layer": layer,
            "rank_order": [int(x) for x in rank],
            "source": "traffic" if c is not None and c.sum() else "unseen_fallback",
            "total_selections": int(c.sum()) if c is not None else 0,
        })
    profile = {
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "source": f"traffic-derived from {src} ({len(recs)} records)",
        "n_experts": 256,
        "layers": layers,
        "caveat": "few tokens per layer; ranking is noisy but measured on real routing",
    }
    OUT.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"wrote {OUT}: {sum(1 for l in layers if l['source']=='traffic')}/40 layers from traffic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
