#!/usr/bin/env bash
set -o pipefail
cd /root/think-infer || exit 1
exec > /root/think-iqpack2.log 2>&1
echo "START $(date)"
ls -lh /root/qwen4-trunk40.gguf
python3 runtime/tools/iq_pack.py \
  --gguf /root/qwen4-trunk40.gguf \
  --out /root/qwen4-pack/pack-iq2 \
  --compat-bf16 2>&1 | tail -60
echo "RC=${PIPESTATUS[0]} END $(date)"
find /root/qwen4-pack/pack-iq2 -maxdepth 2 -type f | head -20
