#!/usr/bin/env bash
cd /root/think-infer || exit 1
for f in strata_pack.py iq_pack.py nvfp4_local_pack.py pack_layer.py; do
  echo "=== $f ==="
  python3 runtime/tools/$f --help 2>&1 | head -35
done
