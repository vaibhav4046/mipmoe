#!/usr/bin/env bash
set -o pipefail
cd /root/think-infer || exit 1
./scripts/build.sh --arch 86 -j 4 2>&1 | tail -60
echo "BUILD_DONE"
