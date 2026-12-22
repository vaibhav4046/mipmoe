import sys
from pathlib import Path

import analyze_routing_dump as A

recs = A.parse(Path(sys.argv[1]))
for r in recs[:3] + [x for x in recs if x[0] == 21][:2]:
    layer, ids, w = r
    print("layer", layer, "k", len(ids))
    print("  ids", ids.tolist())
    print("  w  ", [round(float(v), 3) for v in w])
