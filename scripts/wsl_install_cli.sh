#!/usr/bin/env bash
cd /root/think-infer || exit 1
python3 -m pip install --break-system-packages -e . > /root/think-pip.log 2>&1
echo "PIP_RC=$?"
tail -8 /root/think-pip.log
echo "=== doctor ==="
think-infer doctor 2>&1 | head -120
