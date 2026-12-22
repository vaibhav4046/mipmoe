#!/usr/bin/env bash
cd /root/think-infer || exit 1
python3 - <<'PY'
import json
p='/root/qwen4-pack/think-infer.json'
d=json.load(open(p))
d['pack_dir']='pack-iq2'
d['trunk_gguf']='/root/qwen4-trunk40.gguf'
json.dump(d,open(p,'w'),indent=2)
print(json.dumps(d,indent=2))
PY
echo "=== serve dry-run ==="
think-infer serve /root/qwen4-pack --dry-run --ctx 1m --port 18096 2>&1 | head -80
