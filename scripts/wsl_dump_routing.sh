#!/usr/bin/env bash
cd /root/think-infer || exit 1
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
exec > /root/think-routing.log 2>&1
echo "START $(date)"
/root/think-infer/build/strata \
  --pack /root/qwen4-pack/pack-iq2 \
  --native /root/qwen4-trunk40.gguf \
  --native-dense-gguf /root/qwen4-trunk40.gguf \
  --ple-gguf /mnt/d/project/apex_harness/tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf \
  --ple-inflight 512 \
  --prefill 2048 \
  --kv q4_0 \
  --max-context 8192 \
  --vram-reserve-mib 80 \
  --lookup-max-t 0 \
  --dump-routing /root/qwen4-pack/routing.bin \
  --tokens 1,2,3,4,5,6,7,8 \
  --max-new 8 2>&1 | tail -40
echo "RC=${PIPESTATUS[0]} END $(date)"
ls -lh /root/qwen4-pack/routing.bin 2>&1
