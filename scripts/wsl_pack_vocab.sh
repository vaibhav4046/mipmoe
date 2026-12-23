#!/usr/bin/env bash
set -e
cd /root/think-infer || exit 1
P=/root/qwen4-pack
mkdir -p "$P/mtp-rt-q2_0"
ln -sf /mnt/d/project/apex_harness/tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf "$P/trunk-Qwen4-35B-A3B-IQ2_XXS.gguf"
ln -sf /mnt/d/project/apex_harness/tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf "$P/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
think-infer pack "$P" --vocab-preset en --model-name qwen4-35b-a3b 2>&1 | head -60
echo "=== files ==="
ls -lh "$P" "$P/mtp-rt-q2_0" | head -30
