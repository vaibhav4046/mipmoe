"""Private mode: Apex connects to this computer and to nothing else. This module is the one place that decides it.

Set ``APEX_OFFLINE=1``, or ``"offline": true`` in ``<home>/.apex/setup.json``. ``apex_harness/__init__.py`` calls
``start`` before any other part of Apex runs. A check of every connection, datagram and name lookup of Python then
refuses an address that is not this computer, whichever library asks. Proxy settings are removed, because a local
proxy forwards to the internet. The engine and the model downloader are told to stay offline.

Limit: this process is checked, not other programs. A shell command that the person approves, a hook or compiled code
with its own sockets is not seen. Commands that are known to use the network are refused, and Apex starts no browser
and no MCP server in private mode.
"""
from __future__ import annotations

import ipaddress
import json
import os
import sys

from . import auth

REFUSED = "private mode is on (APEX_OFFLINE or setup.json): Apex does not connect to {}. It connects to this computer only."
refused: list[str] = []      # what was asked for and refused in this process
_on = False


class OfflineError(OSError):
    """An address that is not this computer, in private mode. An OSError, so that callers report it as they report a dead network."""


def on() -> bool:
    return _on


def requested() -> bool:
    if os.environ.get("APEX_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    try:
        return json.loads((auth.folder().parent / "setup.json").read_text(encoding="utf-8")).get("offline") is True
    except (OSError, ValueError, AttributeError, RuntimeError):     # no file, not an object, or no home folder
        return False


def _address(host: str):
    try:
        ip = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        return None
    return getattr(ip, "ipv4_mapped", None) or ip


def check(host: object, *, lookup: bool = False) -> None:
    """Refuse a host that is not this computer. ``lookup``: only a name is looked up, a number asks no server."""
    if not _on or host is None:
        return
    name = (host.decode("ascii", "replace") if isinstance(host, bytes) else str(host)).rstrip(".").lower()
    ip = _address(name)
    if name in ("", "localhost") or (ip is not None and (lookup or ip.is_loopback or ip.is_unspecified)):
        return
    refused.append(name)
    raise OfflineError(REFUSED.format(name))


def _audit(event: str, args: tuple) -> None:
    if not event.startswith("socket."):
        return
    if event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
        if isinstance(args[1], tuple):      # not a tuple: a local (Unix) socket, or no address
            check(args[1][0])
    elif event in ("socket.getaddrinfo", "socket.gethostbyname"):
        check(args[0], lookup=True)
    elif event == "socket.gethostbyaddr":
        check(args[0])
    elif event == "socket.getnameinfo":     # a reverse lookup asks a name server
        check(args[0][0])


def _watch_windows_loop() -> None:
    """The asyncio loop of Windows connects without the event that the check above reads."""
    from asyncio import proactor_events

    loop, connect = proactor_events.BaseProactorEventLoop, proactor_events.BaseProactorEventLoop.sock_connect

    async def sock_connect(self, sock, address):
        if isinstance(address, tuple):
            check(address[0])
        return await connect(self, sock, address)

    loop.sock_connect = sock_connect


def start() -> None:
    """Turn private mode on when it is asked for. It cannot be turned off again in the same process."""
    global _on
    if _on or not requested():
        return
    _on = True
    os.environ.update(APEX_OFFLINE="1", HF_HUB_OFFLINE="1", LLAMA_ARG_OFFLINE="1", NO_PROXY="*", no_proxy="*")     # programs that Apex starts
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(name, None)
        os.environ.pop(name.upper(), None)
    sys.addaudithook(_audit)
    if sys.platform == "win32":
        _watch_windows_loop()
