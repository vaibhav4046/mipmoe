"""Run the user's check command, such as ``python -m pytest -q``, and keep the end of its output."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .jobs import run_tree
from .tools import offline_refusal

CHECK_TIMEOUT_S = 600
CHECK_CHARS = 6_000
_TIMING = re.compile(r"\d+(?:\.\d+)? ?m?s\b")


def without_times(text: str) -> str:
    """"3 passed in 0.02s" and "in 0.01s" are the same result."""
    return _TIMING.sub("", text)


def run_check(command: str, folder: str | Path, live: set | None = None) -> tuple[bool, str]:
    """``live``: the check is in it while it runs, so that Stop can end it."""
    if why := offline_refusal(command):
        return False, why
    try:
        done = run_tree(command, folder, CHECK_TIMEOUT_S, live)
    except subprocess.TimeoutExpired as exc:
        return False, f"stopped after {CHECK_TIMEOUT_S} s\n" + f"{exc.stdout or ''}{exc.stderr or ''}"[-CHECK_CHARS:]
    return done.returncode == 0, (done.stdout + done.stderr)[-CHECK_CHARS:]
