#!/usr/bin/env sh
# Gets the pinned llama.cpp commit into tools/llama_src and applies the Apex patches. For the release workflow.
# The second patch lets the engine choose its CPU code at run time (GGML_BACKEND_DL).
set -e
cd "$(dirname "$0")/.."
: "${LLAMA_COMMIT:?set LLAMA_COMMIT}"
[ ! -e tools/llama_src ] || { echo "error: tools/llama_src exists already" >&2; exit 1; }
git init -q tools/llama_src
cd tools/llama_src
git fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_COMMIT"
git checkout -q FETCH_HEAD
git apply ../../engine/patches/llama_cpp_630552e.patch
git apply ../../engine/patches/llama_cpp_run_time_cpu.patch
