#!/usr/bin/env bash
cd /root/think-infer || exit 1
exec > /root/think-serve-live.log 2>&1
echo "START $(date)"
think-infer serve /root/qwen4-pack --ctx 1m --port 18096 --host 127.0.0.1 --no-vision
echo "SERVE_EXIT=$? END $(date)"
