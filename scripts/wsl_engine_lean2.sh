#!/usr/bin/env bash
cd /root/think-infer || exit 1
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
exec > /root/think-engine-lean2.log 2>&1
echo "START $(date)"
/root/think-infer/build/strata \
  --pack /root/qwen4-pack/pack-iq2 \
  --native /root/qwen4-trunk40.gguf \
  --native-dense-gguf /root/qwen4-trunk40.gguf \
  --ple-gguf /mnt/d/project/apex_harness/tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf \
  --ple-inflight 512 \
  --expert-cache auto \
  --expert-profile /root/qwen4-pack/profile.bin \
  --prefill 2048 \
  --kv q4_0 \
  --max-context 8192 \
  --vram-reserve-mib 80 \
  --lookup-max-t 0 \
  --aux-cpus auto \
  --kv-resident 0 \
  --mtp /root/qwen4-pack/mtp-rt-q2_0 \
  --spec 4 \
  --spec-min-p 0.18 \
  --mtp-q4 proj \
  --mtp-draft-vocab /root/qwen4-pack/mtp-rt-q2_0/draft_vocab_en.bin \
  --tokens 1,2,3 \
  --max-new 16 2>&1 | tail -60
echo "RC=${PIPESTATUS[0]} END $(date)"
