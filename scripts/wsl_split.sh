#!/usr/bin/env bash
set -o pipefail
cd /root/think-infer || exit 1
exec > /root/think-split.log 2>&1
echo "START $(date)"
python3 runtime/tools/qwen4_split_gguf.py \
  --gguf /mnt/d/project/apex_harness/tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  --out /root/qwen4-trunk40.gguf 2>&1 | tail -60
echo "RC=${PIPESTATUS[0]} END $(date)"
ls -lh /root/qwen4-trunk40.gguf 2>&1
