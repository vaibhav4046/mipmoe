#!/usr/bin/env bash
set -euo pipefail
echo "=== MipMoE Linux / WSL2 / VM Setup ==="

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
playwright install chromium

if command -v cmake >/dev/null 2>&1; then
  echo "Building MipMoE native bit-plane benchmark..."
  cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release -DMIPMOE_ENABLE_CUDA=OFF
  cmake --build engine/build -j"$(nproc)"
  ./engine/build/cpu_avx2_lod_bench
fi

echo ""
echo "Setup complete. Verify with:"
echo "  python -m pytest tests/test_core.py -v"
echo "  python benchmarks/roofline.py"
echo "  python scripts/launch.py --dry-run"
