#!/usr/bin/env bash
# Install CUDA 12.8 toolkit (compiler only; the WSL driver comes from Windows)
# inside Ubuntu-24.04. Authorized toolchain install, no model weights.
set -o pipefail
exec > /root/cuda128.log 2>&1
echo "START $(date)"
cd /tmp || exit 1
wget -q https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb -O keyring.deb || exit 1
dpkg -i keyring.deb
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cuda-toolkit-12-8
echo "INSTALL_EXIT=$?"
/usr/local/cuda-12.8/bin/nvcc --version 2>&1 | tail -2
echo "END $(date)"
