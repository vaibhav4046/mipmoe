#!/usr/bin/env bash
set -o pipefail
cd /root/think-infer || exit 1
exec > /root/think-split2.log 2>&1
echo "START $(date)"
rm -f /root/qwen4-trunk40.gguf /root/qwen4-trunk40.part
python3 runtime/tools/qwen4_split_gguf.py \
  --gguf /mnt/d/project/apex_harness/tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  --out /root/qwen4-trunk40.part 2>&1 | tail -40
rc=${PIPESTATUS[0]}
echo "RC=$rc"
if [ "$rc" -eq 0 ]; then mv /root/qwen4-trunk40.part /root/qwen4-trunk40.gguf; fi
ls -lh /root/qwen4-trunk40.gguf 2>&1
echo "END $(date)"
