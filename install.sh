#!/usr/bin/env sh
# Installs Apex for the current user, then runs `apex setup`.
#
#   curl -LsSf https://raw.githubusercontent.com/vaibhav4046/mipmoe/main/install.sh | sh
#   sh install.sh            in a copy of the repository: installs that copy
#   sh install.sh --check    only checks this computer, changes nothing
#   sh install.sh --yes      accepts every question of the setup
#
# It changes only your home folder:
#   ~/.apex/app          the program, when you do not run this from a copy of the repository
#   ~/.apex/venv         its own Python packages
#   ~/.local/bin/apex    a link to the command
# To remove Apex: `apex disconnect <tool>` for each connected tool, then delete ~/.apex and the link.
set -eu

# everything is in a function, so a download that stops half-way runs nothing
main() {
    repo=https://github.com/vaibhav4046/mipmoe
    base="$HOME/.apex"
    check=0
    yes=
    for option in "$@"; do
        case "$option" in
            --check) check=1 ;;
            --yes) yes=--yes ;;
            *) echo "error: unknown option $option (use --check or --yes)" >&2; exit 2 ;;
        esac
    done

    here=$(CDPATH= cd -- "$(dirname -- "$0")" 2>/dev/null && pwd || echo "")
    copy=0
    if [ -n "$here" ] && [ -f "$here/install.sh" ] && [ -f "$here/apex_harness/cli.py" ]; then copy=1; fi
    if [ "$copy" = 1 ]; then app="$here"; else app="$base/app"; fi

    echo "== Apex install =="
    echo "program folder: $app"

    # Python 3.10 or newer, or uv, which brings its own Python
    python=
    for name in python3 python; do
        if command -v "$name" >/dev/null 2>&1 && "$name" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
            python=$name
            echo "PASS $("$name" --version)"
            break
        fi
    done
    uv=
    if command -v uv >/dev/null 2>&1; then uv=uv; fi
    if [ -z "$python" ] && [ -n "$uv" ]; then echo "PASS uv: it provides Python"; fi
    if [ -z "$python" ] && [ -z "$uv" ]; then
        echo "error: Python 3.10 or newer was not found. Install python3 and python3-venv with your package manager, then run this script again." >&2
        exit 1
    fi

    if command -v nvidia-smi >/dev/null 2>&1; then
        echo "gpu : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1)"
    else
        echo "gpu : not detected"
    fi
    if [ -r /proc/meminfo ]; then echo "ram : $(awk '/MemTotal/ {printf "%.1f GiB", $2/1048576}' /proc/meminfo)"; fi

    if [ "$check" = 1 ]; then
        echo "check only, nothing installed"
        if [ "$copy" = 0 ] || [ -z "$python" ]; then exit 0; fi
        cd "$app"
        exec "$python" -m apex_harness doctor
    fi

    if [ "$copy" = 0 ]; then
        command -v git >/dev/null 2>&1 || { echo "error: git was not found. Install it with your package manager, then run this script again." >&2; exit 1; }
        if [ -d "$app/.git" ]; then git -C "$app" pull --ff-only; else mkdir -p "$base"; git clone --depth 1 "$repo" "$app"; fi
    fi

    venv="$base/venv"
    # without the package python3-venv, Python leaves a folder that has no pip: make it again
    if [ -z "$uv" ] && [ -d "$venv" ] && ! "$venv/bin/python" -m pip --version >/dev/null 2>&1; then rm -rf "$venv"; fi
    if [ ! -x "$venv/bin/python" ]; then
        if [ -n "$python" ]; then
            "$python" -m venv "$venv" || { echo "error: could not make $venv. On Debian and Ubuntu, install python3-venv first." >&2; exit 1; }
        else
            uv venv --python 3.13 "$venv"
        fi
    fi
    if [ -n "$uv" ]; then uv pip install --python "$venv/bin/python" -e "$app"; else "$venv/bin/python" -m pip install --disable-pip-version-check -e "$app"; fi

    mkdir -p "$HOME/.local/bin"
    ln -sf "$venv/bin/apex" "$HOME/.local/bin/apex"
    case ":$PATH:" in
        *":$HOME/.local/bin:"*) ;;
        *) echo "Add ~/.local/bin to your PATH, so that connected tools find the command 'apex'." ;;
    esac
    PATH="$HOME/.local/bin:$PATH"
    export PATH

    # with `curl | sh` the standard input is this script, so the questions must read from the terminal
    if [ ! -t 0 ] && [ -z "$yes" ] && (: </dev/tty) 2>/dev/null; then
        exec "$venv/bin/python" -m apex_harness setup </dev/tty
    fi
    exec "$venv/bin/python" -m apex_harness setup $yes
}

main "$@"
