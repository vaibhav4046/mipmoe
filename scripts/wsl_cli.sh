#!/usr/bin/env bash
cd /root/think-infer || exit 1
echo "=== no-arg ==="
./build/strata 2>&1 | head -40
echo "=== python cli ==="
python3 -m think_infer --help 2>&1 | head -40
echo "=== docs commands ==="
grep -rn "strata plan\|strata pack\|strata serve\|think-infer doctor" README.md docs/*.md 2>/dev/null | head -30
