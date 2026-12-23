#!/usr/bin/env bash
cd /root/think-infer || exit 1
echo "=== pack.py head ==="
sed -n '1,120p' think_infer/pack.py
echo "=== try pack ==="
mkdir -p /root/qwen4-pack
think-infer pack /root/qwen4-pack --vocab-preset en --ple-gguf /mnt/d/project/apex_harness/tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf --model-name qwen4-35b-a3b 2>&1 | head -60
echo "=== pack result ==="
ls -la /root/qwen4-pack | head -20
