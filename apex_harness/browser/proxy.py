"""The way out for a browser that may open the whole web.

A check of an address before the browser connects is not enough: the name can get another address a moment later, one in
the local network. So the browser connects through this proxy on 127.0.0.1. It looks each name up once, checks every
address and connects to a checked one. It also ends a connection that brings too much or takes too long.
"""
from __future__ import annotations

import select
import socket
import socketserver
import threading
import time
from collections.abc import Callable
from urllib.parse import urlsplit

from .safety import SafetyRefusal, is_loopback, public_addresses

MAX_HEAD = 65536
MAX_BYTES = 100 * 2**20         # for each connection
MAX_SECONDS = 300.0
QUIET_SECONDS = 60.0
CONNECT_SECONDS = 8.0


class _Tunnel(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        try:
            self.request.settimeout(QUIET_SECONDS)
            head, body = self._head()
            line, *headers = head.split(b"\r\n")
            method, target, _version = line.decode("latin-1").split(" ")
            parts = urlsplit(f"//{target}" if method == "CONNECT" else target)
            with self._connect(parts.hostname or "", parts.port or 80) as out:
                if method == "CONNECT":
                    self.request.sendall(b"HTTP/1.1 200 OK\r\n\r\n")
                else:
                    kept = [h for h in headers if not h.lower().startswith((b"connection:", b"proxy-"))]
                    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
                    body = b"\r\n".join([f"{method} {path} HTTP/1.1".encode("latin-1"), *kept, b"Connection: close", b"", body])
                out.sendall(body)
                self._relay(out)
        except (OSError, ValueError):       # SafetyRefusal is an OSError; the driver says why, because it checks first
            try:
                self.request.sendall(b"HTTP/1.1 502 Refused\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:
                pass

    def _head(self) -> tuple[bytes, bytes]:
        data = b""
        while b"\r\n\r\n" not in data:
            part = self.request.recv(8192)
            if not part or len(data) > MAX_HEAD:
                raise ValueError("no request")
            data += part
        head, _, body = data.partition(b"\r\n\r\n")
        return head, body

    def _connect(self, host: str, port: int) -> socket.socket:
        local = is_loopback(host)
        if local and not self.server.allow(f"http://{host}:{port}/"):
            raise SafetyRefusal(f"{host}:{port} is refused")
        problem = OSError(f"cannot connect to {host}")
        for address in ("127.0.0.1", "::1") if local else public_addresses(host):
            try:
                return socket.create_connection((address, port), CONNECT_SECONDS)
            except OSError as exc:
                problem = exc
        raise problem

    def _relay(self, out: socket.socket) -> None:
        left, end = MAX_BYTES, time.monotonic() + MAX_SECONDS
        other = {self.request: out, out: self.request}
        while left > 0 and time.monotonic() < end:
            ready = select.select(list(other), [], [], QUIET_SECONDS)[0]
            for sock in ready:
                data = sock.recv(min(65536, max(left, 1)))
                if not data:
                    return
                left -= len(data)
                other[sock].sendall(data)
            if not ready:
                return


class CheckedProxy(socketserver.ThreadingTCPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, allow: Callable[[str], bool]) -> None:
        super().__init__(("127.0.0.1", 0), _Tunnel)
        self.allow = allow
        self.address = f"http://127.0.0.1:{self.server_address[1]}"
        threading.Thread(target=self.serve_forever, name="browser-proxy", daemon=True).start()

    def close(self) -> None:
        self.shutdown()
        self.server_close()
