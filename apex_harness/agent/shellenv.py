"""The environment of every shell command that Apex runs, so that a folder cannot replace the programs in it."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("NoDefaultCurrentDirectoryInExePath", "1")      # also for this process: shutil.which and its children

# A repository's own settings that make a plain `git status` or `git diff` start a program
_RUNS_A_PROGRAM = r"^(core\.(fsmonitor|hookspath|pager|sshcommand)|pager\..*|diff\.external|diff\..*\.(textconv|command)|filter\..*|include\..*|includeif\..*|alias\..*)$"


def shell_env() -> dict[str, str]:
    """Without the first setting, cmd.exe looks in the folder before PATH: a file git.bat there would run as `git`."""
    return {**os.environ, "NoDefaultCurrentDirectoryInExePath": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def git_runs_programs(folder: Path) -> bool:
    """True when the settings of this repository start a program, or when they cannot be read."""
    git = shutil.which("git")
    if git is None:
        return True
    try:
        done = subprocess.run([git, "config", "--local", "--name-only", "--get-regexp", _RUNS_A_PROGRAM],  # noqa: S603
                              cwd=folder, capture_output=True, stdin=subprocess.DEVNULL, timeout=10, check=False, env=shell_env())
    except (OSError, subprocess.TimeoutExpired):
        return True
    return done.returncode not in (1, 128)      # 1: no such setting, 128: not a repository
