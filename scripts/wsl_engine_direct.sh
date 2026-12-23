#!/usr/bin/env bash
cd /root/think-infer || exit 1
exec > /root/think-engine-direct.log 2>&1
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
echo "START $(date)"
/root/think-infer/build/strata \
  --pack /root/qwen4-pack/pack-iq2 \
  --native /root/qwen4-trunk40.gguf \
  --native-dense-gguf /root/qwen4-trunk40.gguf \
  --ple-gguf /mnt/d/project/apex_harness/tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf \
  --ple-inflight 512 \
  --expert-cache auto \
  --prefill auto \
  --kv int8 \
  --conversation-cache-mib 128 \
  --conversation-cache-min-tokens 256 \
  --max-context 65536 \
  --vram-reserve-mib 80 \
  --lookup-max-t 0 \
  --aux-cpus auto \
  --kv-resident 0 \
  --rope-scaling yarn \
  --rope-scale 4 \
  --yarn-orig-ctx 262144 \
  --pcie-frac 0.08 \
  --mtp /root/qwen4-pack/mtp-rt-q2_0 \
  --spec 4 \
  --spec-min-p 0.18 \
  --mtp-q4 proj \
  --mtp-draft-vocab /root/qwen4-pack/mtp-rt-q2_0/draft_vocab_en.bin \
  --tokens 1,2,3 \
  --max-new 4 2>&1 | tail -80
echo "RC=${PIPESTATUS[0]} END $(date)"
