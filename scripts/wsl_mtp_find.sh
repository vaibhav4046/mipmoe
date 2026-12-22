#!/usr/bin/env bash
cd /root/think-infer || exit 1
grep -rln "blk.40\|nextn_predict\|mtp-q2_0" runtime/tools/*.py | head -20
echo "=== q36 mtp tool header ==="
sed -n '1,50p' runtime/tools/qwen4_mtp_strata_to_gguf.py
