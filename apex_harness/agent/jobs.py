"""Background commands: each one reports its end as a message. All are stopped when the run ends."""
from __future__ import annotations

import os
import signal
import subprocess
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from .shellenv import shell_env

LIMIT_S = 3600.0
TAIL_CHARS = 4000


def stop_tree(process: subprocess.Popen) -> None:
    """The shell and everything that it started."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)  # noqa: S603, S607
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_tree(command: str, cwd: str | Path, timeout: float, live: set | None = None) -> subprocess.CompletedProcess:
    """A command in the foreground. At the time limit, or when ``live`` is stopped, everything that it started ends too."""
    process = subprocess.Popen(  # noqa: S602 - the caller has passed the permission engine
        command, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True,
        errors="replace", start_new_session=os.name != "nt", env=shell_env())
    if live is not None:
        live.add(process)
    try:
        out, err = process.communicate(timeout=timeout)
    except BaseException:
        stop_tree(process)
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise
    finally:
        if live is not None:
            live.discard(process)
    return subprocess.CompletedProcess(command, process.returncode, out, err)


class Jobs:
    def __init__(self, notify: Callable[[str], None]) -> None:
        self._notify, self._live, self._count = notify, {}, 0
        self.front: set = set()      # commands that the agent waits for now

    @property
    def running(self) -> int:
        return len(self._live)

    def start(self, command: str, cwd: Path, seconds: float = LIMIT_S) -> str:
        output = tempfile.TemporaryFile()  # noqa: SIM115 - the waiting thread closes it
        process = subprocess.Popen(  # noqa: S602 - the caller has passed the permission engine
            command, shell=True, cwd=cwd, stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            start_new_session=os.name != "nt", env=shell_env())
        self._count += 1
        name = f"job{self._count}"
        self._live[name] = process
        threading.Thread(target=self._wait, args=(name, command, process, output, min(seconds, LIMIT_S)), daemon=True).start()
        return f"{name} started in the background; its result arrives as a message when it ends"

    def _wait(self, name: str, command: str, process: subprocess.Popen, output, seconds: float) -> None:
        try:
            status = f"exit {process.wait(seconds)}"
        except subprocess.TimeoutExpired:
            stop_tree(process)
            process.wait()
            status = f"stopped after {seconds:.0f} s"
        output.seek(0)
        tail = output.read().decode("utf-8", "replace")[-TAIL_CHARS:]
        output.close()
        if name in self._live:          # not stopped by close(): tell first, then count it as ended
            self._notify(f"[background {name} finished: {status}] {command}\n{tail}")
            self._live.pop(name, None)

    def close(self) -> None:
        for process in list(self.front):
            stop_tree(process)
        for name in list(self._live):
            process = self._live.pop(name, None)
            if process is not None:
                stop_tree(process)
