#!/usr/bin/env bash
cd /root/think-infer || exit 1
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
exec > /root/think-engine-lean.log 2>&1
echo "START $(date)"
/root/think-infer/build/strata \
  --pack /root/qwen4-pack/pack-iq2 \
  --native /root/qwen4-trunk40.gguf \
  --native-dense-gguf /root/qwen4-trunk40.gguf \
  --ple-gguf /mnt/d/project/apex_harness/tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf \
  --ple-inflight 512 \
  --expert-cache auto \
  --prefill auto \
  --kv q4_0 \
  --max-context 16384 \
  --vram-reserve-mib 80 \
  --lookup-max-t 0 \
  --aux-cpus auto \
  --kv-resident 0 \
  --tokens 1,2,3 \
  --max-new 32 2>&1 | tail -50
echo "RC=${PIPESTATUS[0]} END $(date)"
