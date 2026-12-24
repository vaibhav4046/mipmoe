"""Phone access: a phone pairs once with a one-use code, then opens Apex in its browser. Off until the person turns it on.

  * Phones have a listener of their own, and the main server stays on 127.0.0.1. Way "wifi": HTTPS on the home address
    of this computer. Way "tailscale": ``tailscale serve`` in front of a loopback port.
  * ``Gate`` is the app of that listener, so each request through it is from a phone. It puts ``auth.PHONE`` in the ASGI
    scope, which no header can reach. It allows one Host, our own pages, paired phones and the requests in ``PHONE_MAY``.
  * A phone has its own key in a cookie. ``<home>/.apex/auth/phones`` has one file for each phone, with a hash of the key.
    To remove the file ends the access. A new Apex token (``apex auth rotate``) ends the access of every phone.

What it does not stop: a person who holds a paired phone that is not locked.
"""
from __future__ import annotations

import datetime
import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
from html import escape
from pathlib import Path
from urllib.parse import parse_qs

from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from . import auth

PORT = 8447             # Tailscale Funnel cannot use it: Funnel has only 443, 8443 and 10000
CODE_TTL_S = 300
TICK_S = 10.0
STATUS_TTL_S = 30.0
SEEN_STEP_S = 60.0
COOKIE = "__Host-apex_phone"        # a browser accepts this prefix only with Secure, Path=/ and no Domain
COOKIE_DAYS = 400                   # browsers keep no cookie longer
MAX_FORM_BYTES = 4096
MAX_CONNECTIONS = 100
WAYS = ("wifi", "tailscale")
HOME_NETS = tuple(ipaddress.ip_network(net) for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
PHONE_MAY = frozenset({
    *(("GET", path) for path in (
        "/app", "/app/chat", "/app/code", "/app/models", "/app/memory", "/app/scheduled", "/app/settings", "/health", "/metrics/tokenomics",
        "/ui/api/agent", "/ui/api/agent/chats", "/ui/api/instructions", "/ui/api/memory", "/ui/api/usage", "/ui/api/browser", "/ui/api/machine", "/ui/api/models", "/ui/api/schedule", "/ui/api/swarm",
        "/ui/api/telemetry", "/v1/models")),
    *(("POST", path) for path in (
        "/ui/api/agent/attach", "/ui/api/instructions/save", "/ui/api/memory/correct", "/ui/api/memory/forget", "/ui/api/memory/off",
        "/ui/api/memory/on", "/ui/api/schedule/add", "/ui/api/schedule/delete", "/ui/api/schedule/pause", "/ui/api/schedule/resume",
        "/ui/api/schedule/run", "/ui/api/swarm/apply", "/ui/api/swarm/start",
        "/ui/api/agent/answer", "/ui/api/agent/chat", "/ui/api/agent/mode", "/ui/api/agent/new", "/ui/api/agent/open",
        "/ui/api/browser/switch", "/ui/api/agent/send", "/ui/api/agent/stop", "/ui/api/swarm/stop", "/v1/chat/completions")),
})
_ID = re.compile(r"[0-9a-f]{16}")
_DNS_NAME = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)+")
_NOT_PASSED_ON = frozenset({b"host", b"origin", b"cookie", b"authorization", b"x-api-key"})
NO_HOME_ADDRESS = "This computer has no home network address now. Connect it to your Wi-Fi or router. Apex tries again by itself."
log = logging.getLogger(__name__)


class RemoteError(ValueError):
    """Something the person can correct. The text says what to do."""


# --- files -------------------------------------------------------------------------------------------------------------


def _folder() -> Path:
    path = auth._prepare() / "phones"
    path.mkdir(exist_ok=True)      # no mode: Python 3.13 then gives SYSTEM access, and the parent is for its owner only
    return path


def _save(path: Path, text: str) -> None:
    temp = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")
    auth._private_file(temp, text)
    try:
        os.replace(temp, path)
    except OSError:
        temp.unlink(missing_ok=True)
        raise


def _load(path: Path) -> dict:
    """A missing or damaged file is empty: phone access is then off, or that phone has no access."""
    try:
        data = json.loads(auth._read(path))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _name(text: str) -> str:
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())[:40].rstrip()


# --- the home network ------------------------------------------------------------------------------------------------------


def _is_home(address: str) -> bool:
    return any(ipaddress.ip_address(address) in net for net in HOME_NETS)


def private_address() -> str | None:
    """The address of this computer in the home network. UDP ``connect`` only looks up the route: it sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))
        except OSError:
            return None
        address = probe.getsockname()[0]
    return address if _is_home(address) else None


def _answers(address: str) -> bool:
    try:
        socket.create_connection((address, PORT), 2).close()
    except OSError:
        return False
    return True


def certificate(address: str) -> tuple[Path, Path, str]:
    """(certificate, key, fingerprint) for one address. The key stays; a new address or an old date makes a new certificate."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    cert_path, key_path = _folder() / "cert.pem", _folder() / "key.pem"
    now, ip = datetime.datetime.now(datetime.timezone.utc), ipaddress.ip_address(address)
    pem, raw = serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    try:
        key = serialization.load_pem_private_key(key_path.read_bytes(), None)
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.IPAddress)
        fits = (names == [ip] and cert.not_valid_after_utc > now + datetime.timedelta(days=30)
                and cert.public_key().public_bytes(pem, raw) == key.public_key().public_bytes(pem, raw))
    except (OSError, ValueError, x509.ExtensionNotFound):
        key, fits = None, False
    if not fits:
        if key is None:
            key = ec.generate_private_key(ec.SECP256R1())
            _save(key_path, key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode())
        name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "Apex")])
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                .serial_number(x509.random_serial_number())
                .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=397))
                .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip)]), critical=False)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
                .sign(key, hashes.SHA256()))
        _save(cert_path, cert.public_bytes(pem).decode())
    return cert_path, key_path, cert.fingerprint(hashes.SHA256()).hex(":").upper()


# --- Tailscale -------------------------------------------------------------------------------------------------------------


def _tailscale_path() -> Path | None:
    if os.name == "nt":     # not PATH: Windows also looks in the current folder, where somebody can put a file with this name
        path = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe"
        return path if path.is_file() else None
    found = shutil.which("tailscale")
    return Path(found) if found else None


def _tailscale(*args: str) -> str:
    """Run the installed command. When Serve is not allowed yet, it prints a link and waits, so there is a time limit."""
    command = [str(_tailscale_path()), *args]
    try:
        done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=20, check=False,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        failed, said = done.returncode, done.stdout if not done.returncode else done.stderr + done.stdout
    except subprocess.TimeoutExpired as exc:
        failed, said = 1, (exc.stderr or b"") + (exc.output or b"")
    except OSError as exc:
        raise RemoteError(f"The Tailscale command did not start. ({exc})") from exc
    text = said.decode("utf-8", "replace")
    if failed:
        raise RemoteError(f"Tailscale did not do it. It said: {' '.join(text.split())[:400] or 'nothing'}")
    return text


def _tailscale_json(*args: str) -> dict:
    try:
        data = json.loads(_tailscale(*args, "--json") or "{}")
    except json.JSONDecodeError as exc:
        raise RemoteError("Tailscale gave an answer that Apex does not understand. Update Tailscale.") from exc
    return data if isinstance(data, dict) else {}


def tailscale_status() -> tuple[str, str | None, str | None]:
    """(ready | signed-out | missing, name of this computer, what to do)."""
    if _tailscale_path() is None:
        return "missing", None, "Tailscale is not installed. Get it from https://tailscale.com/download, for this computer and for the phone."
    try:
        data = _tailscale_json("status")
    except RemoteError as exc:
        return "signed-out", None, f"Open Tailscale on this computer and sign in. ({exc})"
    if data.get("BackendState") != "Running":
        return "signed-out", None, "Open Tailscale on this computer, sign in and connect."
    name = str((data.get("Self") or {}).get("DNSName") or "").rstrip(".").lower()
    if not _DNS_NAME.fullmatch(name) or name not in (data.get("CertDomains") or []):
        return "ready", None, ("Turn on MagicDNS and HTTPS certificates for Tailscale: https://login.tailscale.com/admin/dns. "
                               "The name of this computer is then in a public list of certificates.")
    return "ready", name, None


def _target() -> str:
    return f"http://127.0.0.1:{PORT}"


def _serve_state() -> str:
    """Who uses our port in Tailscale: "free", "ours" or "other". Apex changes nothing that the person set up."""
    config = _tailscale_json("serve", "status")
    mine = [value for name, value in (config.get("Web") or {}).items() if name.endswith(f":{PORT}")]
    if str(PORT) not in (config.get("TCP") or {}) and not mine:
        return "free"
    ours = {"Handlers": {"/": {"Proxy": _target()}}}
    return "ours" if mine and all(value == ours for value in mine) else "other"


# --- the listener ----------------------------------------------------------------------------------------------------------


class Listener:
    """One more server for the same app, on one address, in its own thread."""

    def __init__(self, gate: Gate, address: str, tls: tuple[Path, Path] | None) -> None:
        import uvicorn

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if os.name == "nt":     # no other program can take the same port on another socket
                self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.bind((address, PORT))
        except OSError as exc:
            self.sock.close()
            raise RemoteError(f"Apex cannot use port {PORT} on {address}. Is Apex open two times? Close the other one. ({exc})") from exc
        files = {"ssl_certfile": tls[0], "ssl_keyfile": tls[1], "ssl_ciphers": "ECDHE+AESGCM:ECDHE+CHACHA20"} if tls else {}
        # no access log: the pairing address has the code. No proxy headers: the gate decides who the sender is.
        self.server = uvicorn.Server(uvicorn.Config(
            gate, lifespan="off", ws="none", log_config=None, access_log=False, proxy_headers=False, server_header=False,
            limit_concurrency=MAX_CONNECTIONS, **files))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [self.sock]}, name="phones", daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.server.started and self.thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not self.server.started:
            self.stop()
            raise RemoteError("The server for phones did not start. Start Apex again.")

    def stop(self) -> None:
        self.server.should_exit = self.server.force_exit = True     # does not wait for an answer that is on its way
        self.thread.join(5)
        self.sock.close()


class Phones:
    """The switch, the paired phones and the open code. Each method can be called from any thread."""

    def __init__(self) -> None:
        self.app, self.port = None, auth.UI_PORT
        self.way = self.address = self.bound = self.fingerprint = self.error = self.server = self.pairing = None
        self.served = self.ended = False
        self._work, self._files = threading.RLock(), threading.RLock()      # the listener; the files and the code
        self._status: tuple = (0.0, None)

    # -- on and off --

    def start(self, app, port: int) -> None:
        """Called once by the server. It turns phone access on again when it was on."""
        self.app, self.port = app, port
        threading.Thread(target=self._watch, name="phone-access", daemon=True).start()

    def _watch(self) -> None:
        while not self.ended:
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - the thread must go on
                log.exception("phone access")
            time.sleep(TICK_S)

    def _state(self) -> dict:
        state = _load(_folder() / "state.json")
        return state if state.get("way") in WAYS else {}

    def _set(self, state: dict) -> None:
        _save(_folder() / "state.json", json.dumps(state))

    def tick(self) -> None:
        """Make the listener agree with the switch, the network address and Tailscale, as they are now."""
        with self._work:
            way = self._state().get("way") if auth.enabled() and not self.ended else None
            try:
                host = self._host(way)
                bound = {"wifi": host, "tailscale": "127.0.0.1", None: None}[way]
                if self.server and (self.way, self.bound) == (way, bound) and self.address == f"https://{host}:{PORT}" and _answers(bound):
                    return
                self._stop()
                if way:
                    self._open(way, host, bound)
                    self.error = None
            except (RemoteError, OSError) as exc:
                self._stop()
                if str(exc) != self.error:
                    log.warning("phone access: %s", exc)
                self.error = str(exc)

    def _host(self, way: str | None) -> str | None:
        if way == "wifi":
            address = private_address()
            if not address:
                raise RemoteError(NO_HOME_ADDRESS)
            return address
        if way == "tailscale":
            _, name, problem = self._tailscale_now()
            if problem:
                raise RemoteError(problem)
            return name
        return None

    def _open(self, way: str, host: str, bound: str) -> None:
        tls = None
        if way == "wifi":
            cert, key, self.fingerprint = certificate(host)
            tls = (cert, key)
            self._remember(host)
        self.server = Listener(Gate(self, self.app, f"{host}:{PORT}"), bound, tls)
        self.way, self.bound = way, bound
        if way == "tailscale":
            if _serve_state() == "other":
                raise RemoteError(f"Tailscale Serve uses port {PORT} for something else. Free it, or use the Wi-Fi way.")
            _tailscale("serve", "--bg", f"--https={PORT}", _target())
            self.served = True
        self.address = f"https://{host}:{PORT}"

    def _remember(self, address: str) -> None:
        """A phone keeps its key for one address only, so the person must hear about a new one."""
        with self._files:
            state = self._state()
            before = state.get("before") or state.get("last")      # the address that the phones know
            moved = {"before": before} if before not in (None, address) and self._devices() else {}
            self._set({"way": "wifi", "last": address, **moved})

    def _stop(self) -> None:
        if self.server:
            self.server.stop()
        self.server = self.way = self.bound = self.address = self.fingerprint = self.pairing = None
        if self.served:
            self.served = False
            try:
                if _serve_state() == "ours":
                    _tailscale("serve", f"--https={PORT}", "off")
            except RemoteError as exc:      # nothing listens behind it any more
                log.warning("Tailscale Serve still has the entry of Apex. To remove it: tailscale serve --https=%s off (%s)", PORT, exc)

    def turn_on(self, way: str) -> dict:
        if way not in WAYS:
            raise RemoteError("Choose Wi-Fi or Tailscale.")
        if self.app is None:
            raise RemoteError("Phone access is not ready. Start Apex again.")
        with self._work:
            self._status = (0.0, None)
            self._set({**(self._state() if way == "wifi" else {}), "way": way})
            self.tick()
            if not self.address:
                why = self.error or "Phone access did not start. Start Apex again."
                self.turn_off()
                raise RemoteError(why)
        return self.view()

    def turn_off(self) -> None:
        """The phones stay in the list. They have access again after the next `on`."""
        with self._work:
            self.served = self.served or self._state().get("way") == "tailscale" and _tailscale_path() is not None
            with self._files:       # a pairing at the same moment must not write the switch back
                (_folder() / "state.json").unlink(missing_ok=True)
            self._stop()
            self.error = None

    def close(self) -> None:
        """The server ends. The switch stays as it is for the next start."""
        self.ended = True
        with self._work:
            self._stop()

    def _tailscale_now(self) -> tuple:
        with self._work:
            when, status = self._status
            if status is None or not 0 <= time.time() - when < STATUS_TTL_S:
                status = tailscale_status()
                self._status = (time.time(), status)
            return status

    # -- pairing --

    def pair(self) -> dict:
        import qrcode
        from qrcode.image.svg import SvgPathImage

        with self._files:
            if not self.address:
                raise RemoteError(self.error or "Turn on phone access first.")
            code = secrets.token_urlsafe(32)
            link = f"{self.address}/pair?code={code}"
            svg = qrcode.make(link, image_factory=SvgPathImage).to_string(encoding="unicode")
            self.pairing = {"code": code, "link": link, "qr_svg": svg, "ends": time.time() + CODE_TTL_S}
            return self._offer()

    def _offer(self) -> dict | None:
        offer = self.pairing
        left = offer["ends"] - time.time() if offer else 0
        return {**{k: offer[k] for k in ("qr_svg", "link", "code")}, "expires_s": int(left)} if left > 0 else None

    def cancel(self) -> None:
        with self._files:
            self.pairing = None

    def redeem(self, code: str, name: str) -> str | None:
        """The key for the cookie of a new phone. The code works once."""
        with self._files:
            offer = self._offer()
            if not offer or not hmac.compare_digest(auth._digest(code), auth._digest(offer["code"])):
                return None
            self.pairing = None
            ident, key = secrets.token_hex(8), secrets.token_urlsafe(32)
            data = {"name": _name(name) or "Phone", "added": time.time(), "key": auth._digest(key), "owner": auth._digest(auth.token())}
            _save(self._path(ident), json.dumps(data))
            state = self._state()
            if state.pop("before", None):
                self._set(state)
            return f"{ident}.{key}"

    # -- paired phones --

    @staticmethod
    def _path(ident: str) -> Path:
        if not _ID.fullmatch(ident):
            raise RemoteError("That phone is not in the list any more.")
        return _folder() / f"phone-{ident}.json"

    def _device(self, ident: str) -> dict:
        data = _load(self._path(ident))
        if data.get("owner") != auth._digest(auth.token()):
            raise RemoteError("That phone is not in the list any more.")
        return data

    def _devices(self) -> list[dict]:
        found = []
        with self._files:
            for path in _folder().glob("phone-*.json"):
                ident = path.stem.removeprefix("phone-")
                try:
                    data = self._device(ident)
                    found.append({"id": ident, "name": data["name"], "added": data["added"], "seen": path.stat().st_mtime})
                except (RemoteError, OSError, KeyError):
                    continue
        return sorted(found, key=lambda d: d["added"])

    def check(self, value: str) -> str | None:
        """The id of the phone that has this key."""
        ident, _, key = value.partition(".")
        with self._files:
            try:
                data, path = self._device(ident), self._path(ident)
                if not hmac.compare_digest(str(data.get("key")), auth._digest(key)):
                    return None
                if time.time() - path.stat().st_mtime > SEEN_STEP_S:
                    os.utime(path)      # the time of the file is `seen`
            except (RemoteError, OSError):
                return None
        return ident

    def known(self, ident: str) -> bool:
        return self._path(ident).is_file()

    def rename(self, ident: str, name: str) -> None:
        name = _name(name)
        if not name:
            raise RemoteError("Write a name for the phone.")
        with self._files:
            path, data = self._path(ident), self._device(ident)
            seen = path.stat().st_mtime
            _save(path, json.dumps({**data, "name": name}))
            os.utime(path, (seen, seen))

    def remove(self, ident: str) -> None:
        with self._files:
            try:
                self._path(ident).unlink()
            except FileNotFoundError:
                raise RemoteError("That phone is not in the list any more.") from None

    # -- for the page --

    def view(self) -> dict:
        state, (tailscale, _, problem) = self._state(), self._tailscale_now()
        problems = [self.error] if self.error else []
        if state.get("before"):
            problems.append(f"The address of this computer changed from {state['before']} to {state['last']}. Pair your phone again. "
                            "To keep one address, reserve it for this computer in your router, or use Tailscale.")
        if state.get("way") == "tailscale" and problem and problem not in problems:
            problems.append(problem)
        with self._files:
            return {"on": bool(state), "way": state.get("way"), "address": self.address, "problems": problems, "tailscale": tailscale,
                    "devices": self._devices(), "pairing": self._offer(), "fingerprint": self.fingerprint}


# --- each request of a phone -------------------------------------------------------------------------------------------------


class _Removed(OSError):
    """The phone was removed while it got an answer."""


def _guess(agent: str) -> str:
    return next((name for name in ("iPhone", "iPad", "Android") if name in agent), "Phone")


def _form(code: str, name: str, text: str, status: int) -> HTMLResponse:
    return HTMLResponse(
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>Pair this phone - Apex</title><link rel="stylesheet" href="{auth.PUBLIC_PREFIX}control.css"></head>'
        f'<body><main><h1>Pair this phone with Apex</h1><p>{escape(text)}</p><form method="post" action="/pair">'
        f'<p><label>Code<br><input name="code" value="{escape(code)}" required maxlength="100" autocomplete="off" autocapitalize="none" spellcheck="false"></label></p>'
        f'<p><label>Name of this phone<br><input name="name" value="{escape(name)}" maxlength="40" autocomplete="off"></label></p>'
        '<p><button type="submit">Pair</button></p></form></main></body></html>', status, {
            "Cache-Control": "no-store", "X-Frame-Options": "DENY", "Referrer-Policy": "strict-origin",     # the address has the code
            "Content-Security-Policy": "default-src 'none'; style-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"})


def _refusal(status: int, text: str, html: bool = False) -> Response:
    if html:
        return HTMLResponse(f'<!doctype html><meta name="viewport" content="width=device-width"><p>{escape(text)}</p><p><a href="/app">Open Apex</a></p>',
                            status, {"Cache-Control": "no-store", "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'"})
    return JSONResponse({"ok": False, "phone": True, "error": text}, status, {"Cache-Control": "no-store"})


class Gate:
    """The app of the phone listener. Behind it, the main app sees a local request that has the mark of the phone."""

    def __init__(self, phones: Phones, app, host: str) -> None:
        self.phones, self.app, self.host = phones, app, host

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return
        scope = {**scope, "scheme": "https"}      # Tailscale ends the HTTPS connection before this listener
        reply = await self._answer(scope, receive, send)
        if reply:
            await reply(scope, receive, send)

    async def _answer(self, scope, receive, send) -> Response | None:
        """Pass an allowed request on, or give the reply that refuses it."""
        headers, method, path = auth._headers(scope), scope["method"], scope["path"]
        if headers.get("host") != [self.host]:
            return _refusal(421, "This address is not the address of Apex.")
        if "tailscale-funnel-request" in headers:
            return _refusal(403, "Apex does not work over the public internet. Turn off Tailscale Funnel for this port.")
        if method in auth.SAFE_METHODS and path.startswith(auth.PUBLIC_PREFIX):
            return await self._pass_on(scope, receive, send, "")
        html = method in auth.SAFE_METHODS and "text/html" in ",".join(headers.get("accept", []))
        ident = self._phone(headers)
        if path == "/pair":
            return await self._pair(scope, receive, headers, ident)
        if not ident:
            text = "This phone is not paired. On the computer, open Apex, then Settings, and scan the code."
            return _form("", _guess("".join(headers.get("user-agent", []))), text, 401) if html else _refusal(401, text)
        if not auth._own_page(scope, headers):
            return _refusal(403, "This request did not come from an Apex page.")
        if (method, path) not in PHONE_MAY:
            return _refusal(403, "Do this on the computer. A phone cannot use this part of Apex.", html)
        return await self._pass_on(scope, receive, send, ident)

    def _phone(self, headers: dict[str, list[str]]) -> str | None:
        pairs = (item.strip().partition("=") for line in headers.get("cookie", []) for item in line.split(";"))
        return next((ident for name, _, value in pairs if name == COOKIE and (ident := self.phones.check(value))), None)

    async def _pair(self, scope, receive, headers, ident: str | None) -> Response:
        name = _guess("".join(headers.get("user-agent", [])))
        if scope["method"] == "GET":
            code = parse_qs(scope.get("query_string", b"").decode("latin-1")).get("code", [""])[0]
            return RedirectResponse("/app", 303) if ident else _form(code, name, "Press Pair. The code works once, within 5 minutes.", 200)
        if scope["method"] != "POST":
            return _refusal(405, "Open this page in a browser.")
        if not auth._own_page(scope, headers):
            return _refusal(403, "This request did not come from an Apex page.")
        body = b""
        while True:
            part = await receive()
            body += part.get("body", b"")
            if len(body) > MAX_FORM_BYTES:
                return _refusal(413, "The form is too large.")
            if not part.get("more_body"):
                break
        fields = {key: values[0] for key, values in parse_qs(body.decode("utf-8", "replace")).items()}
        try:
            value = self.phones.redeem(fields.get("code", "").strip(), fields.get("name", name))
        except OSError:
            return _form("", name, "The phone was not saved. Check the free disk space of the computer, then make a new code.", 500)
        if value:
            return RedirectResponse("/app", 303, {"Cache-Control": "no-store", "Set-Cookie":
                                    f"{COOKIE}={value}; Path=/; Max-Age={COOKIE_DAYS * 86400}; HttpOnly; Secure; SameSite=Strict"})
        if auth._failed("phone"):
            return _form("", name, "Too many wrong codes. Wait one minute.", 429)
        return _form("", name, "This code was used already, is too old or is wrong. Make a new code on the computer.", 401)

    async def _pass_on(self, scope, receive, send, ident: str) -> None:
        kept = [(name, value) for name, value in scope["headers"] if name.lower() not in _NOT_PASSED_ON]
        inner = {**scope, auth.PHONE: ident, "server": ("127.0.0.1", self.phones.port),
                 "headers": [(b"host", f"127.0.0.1:{self.phones.port}".encode()), *kept]}
        removed = False

        async def checked(message) -> None:
            nonlocal removed
            if ident and not self.phones.known(ident):
                removed = True
                raise _Removed("the phone was removed")
            await send(message)

        try:
            await self.app(inner, receive, checked)
        except Exception:  # noqa: BLE001 - a middleware can wrap _Removed in another exception
            if not removed:
                raise
