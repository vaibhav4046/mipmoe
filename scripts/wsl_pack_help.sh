#!/usr/bin/env bash
cd /root/think-infer || exit 1
echo "=== pack help ==="
think-infer pack --help 2>&1 | head -80
echo "=== serve help ==="
think-infer serve --help 2>&1 | head -80
