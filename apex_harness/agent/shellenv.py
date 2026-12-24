"""The environment of every shell command that Apex runs, so that a folder cannot replace the programs in it."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("NoDefaultCurrentDirectoryInExePath", "1")      # also for this process: shutil.which and its children

# A repository's own settings that make a plain `git status` or `git diff` start a program
_RUNS_A_PROGRAM = r"^(core\.(fsmonitor|hookspath|pager|sshcommand)|pager\..*|gpg\..*|credential\..*|core\.editor|diff\.external|diff\..*\.(textconv|command)|filter\..*|include\..*|includeif\..*|alias\..*)$"


def shell_env() -> dict[str, str]:
    """Without the first setting, cmd.exe looks in the folder before PATH: a file git.bat there would run as `git`."""
    return {**os.environ, "NoDefaultCurrentDirectoryInExePath": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def git_runs_programs(folder: Path) -> bool:
    """True when the settings of this repository start a program, when it has submodules (Git runs in each one, with its
    own settings), or when this cannot be read."""
    git = shutil.which("git")
    if git is None:
        return True

    def run(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run([git, "-c", "core.fsmonitor=false", *args], cwd=folder, capture_output=True,  # noqa: S603
                              stdin=subprocess.DEVNULL, timeout=20, check=False, env=shell_env())

    try:
        for scope in ("--local", "--worktree"):
            if run("config", scope, "--name-only", "--get-regexp", _RUNS_A_PROGRAM).returncode not in (1, 128):      # 1: none, 128: no repository
                return True
        return any(line.startswith(b"160000 ") for line in run("ls-files", "--stage").stdout.splitlines())
    except (OSError, subprocess.TimeoutExpired):
        return True
