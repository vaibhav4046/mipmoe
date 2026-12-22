#!/usr/bin/env bash
cd /root/think-infer || exit 1
grep -rln "profile.bin\|expert-profile-save\|expert_profile" runtime/tools think_infer | head -20
echo "=== generate.cpp 3510-3530 ==="
sed -n '3510,3532p' engine/src/program/generate.cpp
