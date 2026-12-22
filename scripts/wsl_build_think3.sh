#!/usr/bin/env bash
cd /root/think-infer || exit 1
exec > /root/think-build3.log 2>&1
echo "START $(date)"
cmake --build /root/think-infer/build --target strata -j 1
rc=$?
echo "RC=$rc END $(date)"
