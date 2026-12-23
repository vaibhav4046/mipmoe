#!/usr/bin/env bash
set -o pipefail
cd /root/think-infer || exit 1
exec > /root/think-iqpack.log 2>&1
echo "START $(date)"
python3 runtime/tools/iq_pack.py \
  --gguf /mnt/d/project/apex_harness/tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  --out /root/qwen4-pack/pack-iq2 \
  --compat-bf16 2>&1 | tail -80
echo "RC=${PIPESTATUS[0]} END $(date)"
ls -lh /root/qwen4-pack/pack-iq2 2>&1 | head -20
