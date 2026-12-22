#!/usr/bin/env bash
cd /root/think-infer || exit 1
exec > /root/think-doctor.log 2>&1
echo "=== strata --help ==="
./build/strata --help 2>&1 | head -60
echo "=== doctor ==="
./build/strata doctor 2>&1 | head -120
echo "DOCTOR_DONE"
