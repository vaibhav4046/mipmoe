#!/usr/bin/env bash
cd /root/think-infer || exit 1
echo "=== conversion tools ==="
find . -maxdepth 4 -type f \( -name '*convert*' -o -name '*pack*' -o -name '*gguf*' \) | grep -v '.git' | head -50
echo "=== README pack section ==="
grep -n -i "pack\|convert\|trunk" README.md | head -60
echo "=== cli error source ==="
sed -n '95,120p' think_infer/cli.py
