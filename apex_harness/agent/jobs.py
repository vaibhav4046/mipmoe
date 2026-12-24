"""Background commands: each one reports its end as a message. All are stopped when the run ends."""
from __future__ import annotations

import locale
import os
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .shellenv import shell_env

LIMIT_S = 3600.0
TAIL_CHARS = 4000
KEEP_BYTES = 1 << 20      # of each end of a command's output: a loop that prints can write gigabytes


def _env() -> dict[str, str]:
    """A Python program that writes into a pipe uses the Windows code page and dies on "\u2192": ask it for UTF-8."""
    return {"PYTHONIOENCODING": "utf-8", **shell_env()}


def _drain(pipe, out: list) -> None:
    """Read to the end, keeping the start and the end of the output, cut at line ends."""
    with pipe:
        head, tail, left_out = pipe.read(KEEP_BYTES), bytearray(), 0
        while chunk := pipe.read(65536):
            tail += chunk
            if len(tail) > 2 * KEEP_BYTES:
                left_out += len(tail) - KEEP_BYTES
                del tail[:-KEEP_BYTES]
    if len(tail) > KEEP_BYTES:
        left_out += len(tail) - KEEP_BYTES
        del tail[:-KEEP_BYTES]
    if left_out:
        head = head[:head.rfind(b"\n") + 1] or head
        out += [head, b"[%d bytes left out]\n" % left_out, bytes(tail[tail.find(b"\n") + 1:])]
    else:
        out.append(head + tail)


def _text(data: bytes) -> str:
    """UTF-8 when it is UTF-8 (Git, most tools), else the code page of the system; line ends as text mode gives them."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode(locale.getpreferredencoding(False), "replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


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
        command, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
        start_new_session=os.name != "nt", env=_env())
    if live is not None:
        live.add(process)
    out, err = [], []
    readers = [threading.Thread(target=_drain, args=pair, daemon=True) for pair in ((process.stdout, out), (process.stderr, err))]
    try:
        deadline = time.monotonic() + timeout
        for reader in readers:
            reader.start()
        for reader in readers:
            reader.join(max(0.0, deadline - time.monotonic()))
        if any(reader.is_alive() for reader in readers):
            raise subprocess.TimeoutExpired(command, timeout)
        process.wait(max(0.0, deadline - time.monotonic()))
    except BaseException as exc:
        stop_tree(process)
        for reader in readers:
            reader.join(5)
        if isinstance(exc, subprocess.TimeoutExpired):      # what it printed says how far it came
            raise subprocess.TimeoutExpired(command, timeout, _text(b"".join(out)), _text(b"".join(err))) from None
        raise
    finally:
        if live is not None:
            live.discard(process)
    return subprocess.CompletedProcess(command, process.returncode, _text(b"".join(out)), _text(b"".join(err)))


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
            start_new_session=os.name != "nt", env=_env())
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
        output.seek(max(0, output.seek(0, os.SEEK_END) - 4 * TAIL_CHARS))      # only the end: the file can be huge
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
