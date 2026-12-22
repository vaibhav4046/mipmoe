#!/usr/bin/env bash
cd /root/think-infer || exit 1
./scripts/build.sh --arch 86 -j 4 > /root/think-build.log 2>&1
echo $? > /root/think-build.exit
tail -80 /root/think-build.log
echo "EXIT=$(cat /root/think-build.exit)"
