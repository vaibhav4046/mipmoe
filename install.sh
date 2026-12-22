#!/usr/bin/env sh
# Installs MipMoE: checks the toolchain and hardware, installs the package, runs doctor.
# --check only verifies, it changes nothing.
set -e
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
check=0
[ "$1" = "--check" ] && check=1

echo "== MipMoE install =="
echo "root: $root"

if ! command -v python >/dev/null 2>&1; then
    echo "error: python not found on PATH (need >= 3.10)" >&2
    exit 1
fi
python - <<'EOF'
import sys
if sys.version_info < (3, 10):
    sys.exit("error: python %d.%d is too old (need >= 3.10)" % sys.version_info[:2])
print("PASS python %d.%d.%d" % sys.version_info[:3])
EOF

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "gpu : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
else
    echo "gpu : not detected"
fi
if [ -r /proc/meminfo ]; then
    echo "ram : $(awk '/MemTotal/ {printf "%.1f GiB", $2/1048576}' /proc/meminfo)"
fi

model="$root/tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
if [ -f "$model" ]; then echo "PASS model: $model"; else echo "WARN model not found, run the 1-click hub pull: $model"; fi

if [ "$check" = "1" ]; then
    echo "check only, nothing installed"
    exec python -m mipmoe doctor
fi

python -m pip install -e "$root"
exec python -m mipmoe doctor
