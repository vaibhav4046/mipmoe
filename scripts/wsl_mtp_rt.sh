#!/usr/bin/env bash
set -o pipefail
cd /root/think-infer || exit 1
python3 runtime/tools/qwen4_mtp_rt.py \
  --gguf /mnt/d/project/apex_harness/tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  --out /root/qwen4-pack/mtp-rt-q2_0 \
  --experts q4_0 2>&1 | tail -40
echo "RC=${PIPESTATUS[0]}"
ls -lh /root/qwen4-pack/mtp-rt-q2_0
