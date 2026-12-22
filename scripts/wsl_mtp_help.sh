#!/usr/bin/env bash
cd /root/think-infer || exit 1
python3 runtime/tools/mtp_rt.py --help 2>&1 | head -60
echo "=== mtp dir ==="
ls -la /root/qwen4-pack/mtp-rt-q2_0
