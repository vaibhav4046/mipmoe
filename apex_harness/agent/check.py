"""Run the user's check command, such as ``python -m pytest -q``, and keep the end of its output."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .shellenv import shell_env
from .tools import offline_refusal

CHECK_TIMEOUT_S = 600
CHECK_CHARS = 6_000
_TIMING = re.compile(r"\d+(?:\.\d+)? ?m?s\b")


def without_times(text: str) -> str:
    """"3 passed in 0.02s" and "in 0.01s" are the same result."""
    return _TIMING.sub("", text)


def run_check(command: str, folder: str | Path) -> tuple[bool, str]:
    if why := offline_refusal(command):
        return False, why
    try:
        done = subprocess.run(command, shell=True, cwd=folder, capture_output=True, text=True, errors="replace",  # noqa: S602 - the user wrote this command
                              timeout=CHECK_TIMEOUT_S, stdin=subprocess.DEVNULL, check=False, env=shell_env())
    except subprocess.TimeoutExpired:
        return False, f"stopped after {CHECK_TIMEOUT_S} s"
    return done.returncode == 0, (done.stdout + done.stderr)[-CHECK_CHARS:]
