#!/usr/bin/env bash
cd /root/think-infer || exit 1
sed -n '120,300p' think_infer/pack.py
echo "=== vocab.py ==="
sed -n '1,160p' think_infer/vocab.py
echo "=== pack dirs in repo ==="
find /root/think-infer -maxdepth 3 -type d -name 'pack*' -o -name 'vocab*' | head -20
