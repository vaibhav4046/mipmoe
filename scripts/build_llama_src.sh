#!/usr/bin/env sh
# Builds the patched llama.cpp in tools/llama_src on Linux. Needs a C++ compiler, CMake, Ninja and the CUDA Toolkit.
# CUDA_ARCH builds for another card, for example CUDA_ARCH=86.
set -e
cd "$(dirname "$0")/.."
[ -f tools/llama_src/CMakeLists.txt ] || { echo 'error: tools/llama_src is missing. README.md, "Building the engine", has the git commands.' >&2; exit 1; }
arch=$(echo "${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)}" | tr -d .)
cmake -S tools/llama_src -B tools/llama_src/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch"
cmake --build tools/llama_src/build --target llama-server -j 6
