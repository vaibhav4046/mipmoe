#!/usr/bin/env bash
for c in cmake ninja g++ nvcc clang++ python3 pip3 cmake; do
  printf '%s -> ' "$c"
  command -v "$c" || echo MISSING
done
echo '--- /usr/local/cuda ---'
ls -d /usr/local/cuda* 2>/dev/null || echo none
echo '--- windows cuda nvcc ---'
ls -l "/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe" 2>/dev/null || echo none
echo '--- python packages ---'
python3 -c "import importlib.util as u; print([(m, bool(u.find_spec(m))) for m in ['torch','numpy']])" 2>/dev/null || echo python3_missing
