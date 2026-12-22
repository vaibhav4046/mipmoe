#!/usr/bin/env bash
cd /root/think-infer || exit 1
python3 runtime/tools/qwen4_split_gguf.py --help 2>&1 | head -60
