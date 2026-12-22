import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_routing_dump as A

recs = A.parse(Path(sys.argv[1]))
layers = sorted({r[0] for r in recs})
print("layers seen", layers, "n=", len(layers))
mass = {}
for l, ids, w in recs:
    m = mass.setdefault(l, np.zeros(256))
    np.add.at(m, ids, w)
sal = json.load(open("benchmarks/results/reap_40layer_saliency.json"))
for layer in (0, 21):
    r = next(x for x in sal["layers"] if x["layer"] == layer)["rank_order"]
    m = mass[layer]
    top = np.argsort(-m)[:10]
    print(f"L{layer} top-mass ids", top.tolist())
    print(f"L{layer} their ranks in REAP order", [r.index(int(t)) if int(t) in r else -1 for t in top])
    print(f"L{layer} REAP top-10", r[:10])
    print(f"L{layer} ids max", int(max(max(ids) for l, ids, w in recs if l == layer)))
