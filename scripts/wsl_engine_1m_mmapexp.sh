#!/usr/bin/env bash
cd /root/think-infer || exit 1
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export STRATA_PREFILL_WARM=0
pkill -f 'build/strata' 2>/dev/null || true
sleep 1
: > /root/think-engine-1m-mmapexp.log
echo "START $(date)" >> /root/think-engine-1m-mmapexp.log
/root/think-infer/build/strata \
  --pack /root/qwen4-pack/pack-iq2 \
  --native /root/qwen4-trunk40.gguf \
  --native-dense-gguf /root/qwen4-trunk40.gguf \
  --ple-gguf /root/qwen4-ple.gguf \
  --ple-io mmap \
  --ple-inflight 512 \
  --mmap-experts \
  --expert-cache auto \
  --expert-profile /root/qwen4-pack/profile.bin \
  --prefill 2048 \
  --kv q4_0 \
  --max-context 1048576 \
  --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144 \
  --vram-reserve-mib 80 \
  --lookup-max-t 0 \
  --aux-cpus auto \
  --kv-resident 0 \
  --mtp /root/qwen4-pack/mtp-rt-q2_0 \
  --spec 4 \
  --spec-min-p 0.18 \
  --mtp-q4 proj \
  --mtp-draft-vocab /root/qwen4-pack/mtp-rt-q2_0/draft_vocab_en.bin \
  --tokens 1,2,3,4,5,6,7,8 \
  --max-new 8 >> /root/think-engine-1m-mmapexp.log 2>&1
rc=$?
echo "RC=$rc END $(date)" >> /root/think-engine-1m-mmapexp.log
