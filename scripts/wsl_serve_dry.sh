#!/usr/bin/env bash
cd /root/think-infer || exit 1
think-infer serve /root/qwen4-pack --dry-run --ctx 1m --port 18096 2>&1 | head -100
echo "DRY_DONE"
