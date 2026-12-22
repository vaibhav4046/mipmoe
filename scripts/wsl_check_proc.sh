#!/usr/bin/env bash
echo "=== wrapper log ==="
tail -8 /root/think-detached-1m.log 2>&1
echo "=== pid file ==="
cat /root/think-detached-1m.pid 2>&1
echo "=== strata procs ==="
pgrep -af 'build/strata' | head -5
echo "=== gpu ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
echo "=== ram ==="
free -h | head -2
