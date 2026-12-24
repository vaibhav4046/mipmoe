#!/usr/bin/env bash
# Checks and builds the desktop app. Run it when the computer has no other load.
#   bash desktop/build.sh
# With the Tauri CLI (cargo tauri) it also makes the per-user installer; without it, only the program.
set -u
cd "$(dirname "$0")" || exit 1
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
[ "$CARGO_BUILD_JOBS" -le 4 ] || CARGO_BUILD_JOBS=4
failed=()

step() {
    local name=$1
    shift
    echo "== $name: $*"
    if "$@"; then echo "PASS $name"; else
        echo "FAIL $name"
        failed+=("$name")
    fi
}

step format cargo fmt --check
step clippy cargo clippy --locked --all-targets -- -D warnings
step tests cargo test --locked --test pure
if cargo tauri --version >/dev/null 2>&1; then
    step installer cargo tauri build -- --locked
    echo "installer: $PWD/target/release/bundle/nsis/"
else
    step release cargo build --locked --release --features tauri/custom-protocol
    echo "NOTE no installer: the Tauri CLI is not on this computer. Program: $PWD/target/release/apex-desktop.exe"
fi

if [ ${#failed[@]} -eq 0 ]; then echo "RESULT: all passed"; else
    echo "RESULT: failed: ${failed[*]}"
    exit 1
fi
