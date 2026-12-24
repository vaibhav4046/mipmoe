"""Everything that Apex saves about a chat goes through here: chats, agent checkpoints and scheduled tasks.

On Windows the files are sealed with the Data Protection API of the signed-in user (``CryptProtectData``).
What that stops: another user of this computer, and a copy of the files taken to another computer or read from the
disk without the user's password. What it does not stop: a program that runs as the same user, because Windows
opens the data for that user. On other systems the standard library has no cipher: the files are plain, only their
owner can read them, and ``SEALED`` is False so that the page says so.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

SEALED = os.name == "nt"
MARK = b"APEXSEAL1\n"                  # a file without it is an older plain file
_ENTROPY = b"apex saved chats v1"      # not a secret: it keeps our data apart from that of other programs
_NO_UI = 0x1                           # CRYPTPROTECT_UI_FORBIDDEN


class SealError(ValueError):
    """A saved file cannot be opened. It stays as it is."""


def _dpapi(function: str, data: bytes) -> bytes:
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.c_void_p)]

    def blob(raw: bytes):
        buffer = ctypes.create_string_buffer(raw, len(raw))
        return Blob(len(raw), ctypes.cast(buffer, ctypes.c_void_p)), buffer      # the buffer must live as long as the blob

    (source, _keep), (entropy, _keep_too), out = blob(data), blob(_ENTROPY), Blob()
    call = getattr(ctypes.WinDLL("crypt32", use_last_error=True), function)
    call.argtypes = [ctypes.c_void_p] * 5 + [wintypes.DWORD, ctypes.c_void_p]
    call.restype = wintypes.BOOL
    if not call(ctypes.byref(source), None, ctypes.byref(entropy), None, None, _NO_UI, ctypes.byref(out)):
        raise OSError(f"{function} failed with Windows error {ctypes.get_last_error()}")
    free = ctypes.WinDLL("kernel32").LocalFree
    free.argtypes = [ctypes.c_void_p]
    try:
        return ctypes.string_at(out.data, out.size)
    finally:
        free(out.data)


def seal(data: bytes) -> bytes:
    return MARK + _dpapi("CryptProtectData", data) if SEALED else data


def unseal(data: bytes) -> bytes:
    if not data.startswith(MARK):
        return data
    if not SEALED:
        raise SealError("it was sealed by Windows on another computer")
    try:
        return _dpapi("CryptUnprotectData", data[len(MARK):])
    except OSError as exc:
        raise SealError(str(exc)) from exc


def store(path: Path, value: object) -> None:
    """Write JSON, sealed, in one step. Only the owner can read the file."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    data = seal(json.dumps(value).encode("ascii"))      # ASCII JSON holds a half character too
    with os.fdopen(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as out:
        out.write(data)
    os.replace(temp, path)


def load(path: Path) -> object:
    """Read what ``store`` wrote, or an older plain file. FileNotFoundError, or SealError for a file that stays as it is."""
    try:
        return json.loads(unseal(path.read_bytes()))
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as exc:
        raise SealError(f"The saved file {path.name} cannot be opened: it is damaged, or another Windows user or computer "
                        f"made it. Apex did not change it. (Details: {exc})") from exc
