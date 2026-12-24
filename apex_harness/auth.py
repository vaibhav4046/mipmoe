"""Sign-in for the local servers: one token for each user, and a browser cookie made from a one-use link.

What it stops: web pages, other users of this computer, and programs that do not know the token. What it does not
stop: a program that runs as the same user, because that program can read the token file.

  * The token is in ``<home>/.apex/auth/token`` (``APEX_HOME`` moves the home folder). Only its owner can read it.
    Only ``apex auth show`` prints it.
  * Programs send ``Authorization: Bearer`` or ``x-api-key``. ``client_options`` adds the header for our own clients,
    and only for an address on this computer.
  * Browsers open ``/login?code=...`` once within 5 minutes and get a cookie. The token itself is never in a URL.
  * ``APEX_AUTH=off`` turns sign-in off.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import time
from collections import deque
from html import escape
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

TOKEN_PREFIX = "apex-"                            # makes a leaked token easy to recognise and to mask
TOKEN_RE = re.compile(r"apex-[A-Za-z0-9_\-]{43}")
PLACEHOLDER_KEY = "apex-local"                    # what `connect` wrote before there was a token
CODE_TTL_S = 300
SESSION_TTL_S = 12 * 3600
MAX_FAILURES, FAILURE_WINDOW_S = 10, 60.0
COOKIE = "apex_session"
HOME_PAGE = "/app"
UI_PORT = 8088
LOGIN_PATH = "/login"
PUBLIC_PREFIX = "/ui/static/"
SAFE_METHODS = frozenset({"GET", "HEAD"})
REALM = 'Bearer realm="Apex"'
PHONE = "apex.phone"                             # in the ASGI scope: this request came through the listener for phones (remote.py)
SHOW_COMMAND = "apex auth show"
LINK_COMMAND = "apex auth login-link"
log = logging.getLogger(__name__)


class AuthError(RuntimeError):
    """The token cannot be created or read. A server must not start without it."""


def enabled() -> bool:
    """Only the exact word ``off`` turns sign-in off, so a typing error leaves it on."""
    return os.environ.get("APEX_AUTH", "").strip().lower() != "off"


# --- the token file --------------------------------------------------------------------------------------------------


def folder() -> Path:
    override = os.environ.get("APEX_HOME")
    return (Path(override).expanduser() if override else Path.home()) / ".apex" / "auth"


def token_path() -> Path:
    return folder() / "token"


def _restrict(path: Path) -> None:
    """Give the folder to its owner only. Files made in it later take over the same access."""
    if os.name != "nt":
        path.chmod(0o700)
        return
    user = os.environ.get("USERNAME")
    domain = os.environ.get("USERDOMAIN")
    if not user:
        return
    tool = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "icacls.exe"
    account = f"{domain}\\{user}" if domain else user
    try:    # grant first: if this account name is not accepted, the inherited access stays
        # the last step removes SYSTEM, Administrators and OWNER RIGHTS where a machine set them on the folder itself
        for change in (["/grant:r", f"{account}:(OI)(CI)F"], ["/inheritance:r"], ["/remove:g", "*S-1-5-18", "*S-1-5-32-544", "*S-1-3-4"]):
            if subprocess.run([str(tool), str(path), *change], capture_output=True, timeout=20, check=False).returncode:
                log.warning("could not limit access to %s; it keeps the access of your user folder", path)
                return
    except (OSError, subprocess.SubprocessError):
        log.warning("could not limit access to %s; it keeps the access of your user folder", path)


def _private_file(path: Path, text: str) -> None:
    """Write a new file that only the owner can read. FileExistsError if it is there already."""
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="ascii", newline="") as out:
        out.write(text)


def _prepare() -> Path:
    base = folder()
    if not base.is_dir():
        base.mkdir(parents=True, exist_ok=True)
        _restrict(base)
    return base


def _read(path: Path) -> str:
    """Windows refuses to open a file for a moment while another server puts it in place, so try for one second."""
    for _ in range(20 if os.name == "nt" else 0):
        try:
            return path.read_text(encoding="ascii")
        except PermissionError:
            time.sleep(0.05)
    return path.read_text(encoding="ascii")


def peek() -> str | None:
    """The saved token, or None when no server has made one yet."""
    try:
        text = _read(token_path()).strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as exc:
        raise AuthError(f"cannot read {token_path()}: {exc}") from exc
    if not TOKEN_RE.fullmatch(text):
        raise AuthError(f"{token_path()} does not hold an Apex token. Make a new one with: apex auth rotate")
    return text


def _new_file() -> Path:
    temp = _prepare() / f"token.{secrets.token_hex(8)}.tmp"
    # no newline at the end: some tools use the file content as it is
    _private_file(temp, TOKEN_PREFIX + secrets.token_urlsafe(32))
    return temp


def token() -> str:
    """The token of this user. The first call makes it."""
    try:
        saved = peek()
        if saved:
            return saved
        temp = _new_file()
        try:    # two servers can start together: the first file wins, and it is complete when it appears
            (os.rename if os.name == "nt" else os.link)(temp, token_path())     # neither replaces a file
        except FileExistsError:
            pass
        temp.unlink(missing_ok=True)
        return peek() or _fail()
    except OSError as exc:
        raise AuthError(f"cannot save the sign-in token in {folder()}: {exc}") from exc


def _fail() -> str:
    raise AuthError(f"{token_path()} disappeared")


def rotate() -> str:
    """A new token. The old one, every open login link and every browser session stop working."""
    try:
        os.replace(_new_file(), token_path())
        for item in _prepare().glob("code-*"):
            item.unlink(missing_ok=True)
    except OSError as exc:
        raise AuthError(f"cannot save the sign-in token in {folder()}: {exc}") from exc
    return token()


def redact(text: str) -> str:
    return TOKEN_RE.sub("<Apex token>", text)


# --- our own clients ------------------------------------------------------------------------------------------------


def is_loopback(url: str) -> bool:
    """True only when the URL surely names this computer."""
    if "\\" in url or any(ord(c) <= 32 for c in url):      # URL parsers disagree about these
        return False
    try:
        parts = urlsplit(url)
        host = parts.hostname
        parts.port      # noqa: B018 - raises for a bad port
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def token_for(url: str) -> str | None:
    """The token for a server on this computer; None for any other host."""
    return peek() if enabled() and is_loopback(url) else None


def client_options(url: str) -> dict:
    """Keyword arguments for an httpx client that talks to ``url``."""
    key = token_for(url)
    # trust_env off: with HTTP_PROXY set, the request and its token would go to the proxy, not to this computer
    return {"headers": {"Authorization": f"Bearer {key}"}, "trust_env": False} if key else {}


def chat_options(url: str) -> dict:
    """``client_options``, or the key in APEX_API_KEY that the user set for an endpoint of their own."""
    own = os.environ.get("APEX_API_KEY", "").strip()
    ours = own == PLACEHOLDER_KEY or TOKEN_RE.fullmatch(own) is not None
    if is_loopback(url) and enabled() and (ours or not own):
        return client_options(url)      # the file is newer than a variable that was set before `auth rotate`
    if not own or (enabled() and own == peek()):
        return {}
    return {"headers": {"Authorization": f"Bearer {own}"}}


def engine_env() -> dict[str, str]:
    """The key for llama-server. Its command line would show the key to other users, so the key goes through a file."""
    if not enabled():
        return {}
    key = token()
    if os.name == "nt" and not str(token_path()).isascii():     # the engine cannot open every such path
        return {"LLAMA_API_KEY": key}
    return {"LLAMA_ARG_API_KEY_FILE": str(token_path())}


# --- one-use login codes: files, so that `auth login-link` works while a server runs ------------------------------------


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()


def _code_path(code: str, port: int) -> Path:
    return folder() / f"code-{_digest(f'{port}:{code}')}"


def new_code(port: int = UI_PORT) -> str:
    """A code for one port: another program that listens on that port cannot use it on an Apex server on another one."""
    token()
    now = time.time()
    for item in _prepare().glob("code-*"):
        try:
            if now - item.stat().st_mtime > CODE_TTL_S:
                item.unlink(missing_ok=True)
        except OSError:
            continue
    code = secrets.token_urlsafe(32)
    _private_file(_code_path(code, port), str(now + CODE_TTL_S))
    return code


def use_code(code: str, port: int = UI_PORT) -> bool:
    """True once for each code, also when two servers get it at the same moment."""
    path = _code_path(code, port)
    lock = path.with_name(path.name + ".lock")
    if not path.is_file():
        return False
    try:
        _private_file(lock, "")
    except OSError:
        return False
    try:
        expires = float(path.read_text(encoding="ascii"))
        path.unlink()
        return time.time() < expires
    except (OSError, ValueError):
        return False
    finally:
        lock.unlink(missing_ok=True)


def login_url(port: int, host: str = "127.0.0.1") -> str:
    return f"http://{host}:{port}{LOGIN_PATH}?code={quote(new_code(port))}"


# --- browser sessions and failed attempts, in memory ---------------------------------------------------------------------


_sessions: dict[str, tuple[float, str]] = {}     # hash of the cookie -> (end time, hash of the token it belongs to)
_failures: dict[str, deque] = {"token": deque(), "code": deque(), "phone": deque()}


def new_session() -> str:
    now = time.monotonic()
    for key in [k for k, (end, _) in _sessions.items() if end <= now]:
        _sessions.pop(key, None)
    value = secrets.token_urlsafe(32)
    _sessions[_digest(value)] = (now + SESSION_TTL_S, _digest(token()))
    return value


def session_ok(value: str) -> bool:
    end, owner = _sessions.get(_digest(value), (0.0, ""))
    return time.monotonic() < end and owner == _digest(token())


def _failed(kind: str) -> bool:
    """Count one failed attempt. True when there were too many in the last minute."""
    now, seen = time.monotonic(), _failures[kind]
    while seen and now - seen[0] > FAILURE_WINDOW_S:
        seen.popleft()
    if len(seen) >= MAX_FAILURES:
        return True
    seen.append(now)
    return False


# --- the check in front of every route ----------------------------------------------------------------------------------


def _through_proxy(headers: dict[str, list[str]]) -> bool:
    """A proxy on this computer connects from 127.0.0.1 too. `tailscale serve` always adds headers of these names."""
    return any(name == "forwarded" or name.startswith(("x-forwarded-", "tailscale-")) for name in headers)


def _headers(scope: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name, value in scope.get("headers", []):
        out.setdefault(name.decode("latin-1").lower(), []).append(value.decode("latin-1"))
    return out


def _sent_keys(headers: dict[str, list[str]]) -> list[str]:
    keys = list(headers.get("x-api-key", []))
    for value in headers.get("authorization", []):
        scheme, _, key = value.partition(" ")
        if scheme.lower() == "bearer":
            keys.append(key.strip())
    return [key for key in keys if key]


def _cookie_name(scope: dict) -> str:
    """Browsers share cookies between the ports of a host, so each port has its own name."""
    return f"{COOKIE}_{(scope.get('server') or ('', 0))[1]}"


def _has_session(scope: dict, headers: dict[str, list[str]]) -> bool:
    pairs = (item.strip().partition("=") for line in headers.get("cookie", []) for item in line.split(";"))
    return any(session_ok(value) for name, _, value in pairs if name == _cookie_name(scope))


def _own_page(scope: dict, headers: dict[str, list[str]]) -> bool:
    """A cookie counts only for a request from our own page. SameSite does not see ports: a page of another program on
    127.0.0.1 is the same site."""
    def first(name: str) -> str | None:
        return headers.get(name, [None])[0]

    origin, site = first("origin"), first("sec-fetch-site")
    scheme = {"ws": "http", "wss": "https"}.get(scope["scheme"], scope["scheme"])
    if origin is not None:
        return origin == f"{scheme}://{first('host')}"
    if scope.get("method") not in SAFE_METHODS:
        return site == "same-origin"
    opened_as_page = first("sec-fetch-mode") == "navigate" and first("sec-fetch-dest") == "document"
    return site in (None, "none", "same-origin") or opened_as_page


async def _reply(send, status: int, body: bytes, kind: bytes, *extra: tuple[bytes, bytes]) -> None:
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", kind), (b"content-length", str(len(body)).encode()), (b"cache-control", b"no-store"),
        (b"referrer-policy", b"no-referrer"), (b"x-frame-options", b"DENY"), *extra]})
    await send({"type": "http.response.body", "body": body})


def _page(title: str, text: str, port: int) -> bytes:
    command = LINK_COMMAND + (f" --port {port}" if port != UI_PORT else "")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f'<title>{escape(title)} - Apex</title><link rel="stylesheet" href="{PUBLIC_PREFIX}control.css"></head>'
        f"<body><main><h1>{escape(title)}</h1><p>{escape(text)}</p><p>Start Apex again (double-click Start-Apex.cmd). It opens "
        "this page, signed in.</p><p>Or run this command in a terminal. It prints a link that works once, within 5 minutes:</p>"
        f"<pre><code>{command}</code></pre></main></body></html>").encode()


async def _refuse(send, status: int, message: str, page_port: int | None = None) -> None:
    """JSON for programs, or the sign-in page when ``page_port`` is given."""
    extra: tuple = ((b"www-authenticate", REALM.encode()),) if status == 401 else ()
    if status == 429:
        extra = ((b"retry-after", str(int(FAILURE_WINDOW_S)).encode()),)
    if page_port is not None:
        csp = (b"content-security-policy", b"default-src 'none'; style-src 'self'; frame-ancestors 'none'")
        return await _reply(send, status, _page("Sign in", message, page_port), b"text/html; charset=utf-8", csp, *extra)
    kind = {401: "authentication_error", 403: "permission_error", 429: "rate_limit_error"}.get(status, "invalid_request_error")
    # one shape that OpenAI, Anthropic and Ollama clients all read
    body = json.dumps({"type": "error", "error": {"type": kind, "message": message}}).encode()
    await _reply(send, status, body, b"application/json", *extra)


class AuthMiddleware:
    """Pure ASGI: it answers before anything reads the body of a request that is not signed in."""

    def __init__(self, app) -> None:
        self.app = app
        if not enabled():
            log.warning("APEX_AUTH=off: sign-in is off. Every program and every user on this computer can use this "
                        "server. Remove APEX_AUTH to turn sign-in on.")

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan" or PHONE in scope:      # remote.Gate checked the phone
            return await self.app(scope, receive, send)
        headers = _headers(scope)
        if scope["type"] == "http" and _through_proxy(headers):
            return await _refuse(send, 403, "This request came through a proxy. To use Apex from a phone, turn on phone access in Settings.")
        if not enabled():
            return await self.app(scope, receive, send)
        if scope["type"] != "http":
            allowed = self._key_ok(headers) or (_has_session(scope, headers) and _own_page(scope, headers))
            return await (self.app(scope, receive, send) if allowed else send({"type": "websocket.close", "code": 1008}))
        path, method = scope["path"], scope["method"]
        if path == LOGIN_PATH:
            return await self._login(scope, headers, send)
        if method in SAFE_METHODS and (path == "/health" or path.startswith(PUBLIC_PREFIX)):
            return await self.app(scope, receive, send)
        if self._key_ok(headers):
            return await self.app(scope, receive, send)
        port = (scope.get("server") or ("", UI_PORT))[1]
        html = method in SAFE_METHODS and "text/html" in ",".join(headers.get("accept", []))
        if _has_session(scope, headers):
            if _own_page(scope, headers):
                return await self.app(scope, receive, send)
            return await _refuse(send, 403, "This request did not come from an Apex page.")
        # A correct key passes even during the limit: it cannot be guessed, and one wrong tool must not lock out the rest.
        if _sent_keys(headers) and _failed("token"):
            return await _refuse(send, 429, "Too many attempts with a wrong key. Wait one minute.")
        await _refuse(send, 401, "You are not signed in, or your session ended." if html else
                      "Missing or wrong key. Send the Apex token as 'Authorization: Bearer' or 'x-api-key'. For a connected "
                      f"tool, run `apex connect <tool>` again. `{SHOW_COMMAND}` prints the token.", port if html else None)

    @staticmethod
    def _key_ok(headers: dict[str, list[str]]) -> bool:
        want = token().encode()
        return any([hmac.compare_digest(key.encode("latin-1"), want) for key in _sent_keys(headers)])

    async def _login(self, scope, headers, send) -> None:
        code = parse_qs(scope.get("query_string", b"").decode("latin-1")).get("code", [""])[0]
        scope["query_string"] = b""     # the access log reads this after the reply: keep the code out of it
        if scope["method"] != "GET":
            return await _refuse(send, 405, "Open the sign-in link in a browser.")
        port = (scope.get("server") or ("", UI_PORT))[1]
        go_home = (b"location", HOME_PAGE.encode())
        if code and use_code(code, port):
            cookie = f"{_cookie_name(scope)}={new_session()}; Path=/; Max-Age={SESSION_TTL_S}; HttpOnly; SameSite=Strict"
            return await _reply(send, 303, b"", b"text/plain", go_home, (b"set-cookie", cookie.encode()))
        if _has_session(scope, headers):
            return await _reply(send, 303, b"", b"text/plain", go_home)
        if code and _failed("code"):
            return await _refuse(send, 429, "Too many attempts with a wrong link. Wait one minute.", port)
        await _refuse(send, 401, "This link was used already or is too old." if code else "You are not signed in.", port)


# --- `apex auth` ------------------------------------------------------------------------------------------------------


def _command(args: argparse.Namespace) -> int:
    from apex_harness import connectors

    try:
        if args.auth_command == "show":
            print(token())
        elif args.auth_command == "login-link":
            print(login_url(args.port))
            print("Open this link in a browser. It works once, within 5 minutes.", file=sys.stderr)
        else:
            try:
                old = peek()
            except AuthError:       # a damaged file: replace it
                old = None
            again = connectors.apps_with_key(old) if old else []
            rotate()
            print("The new token is saved. The old one no longer works, and browsers must sign in again.")
            print("If the engine runs, stop it and start it again: it keeps the old token until then.")
            if again:
                print("Connect these tools again. Their settings still hold the old token:")
            for command in again:
                print(f"  apex {command}")
    except (AuthError, connectors.ConnectorError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def register(subparsers) -> None:
    parser = subparsers.add_parser("auth", help="the token that protects the local servers")
    sub = parser.add_subparsers(dest="auth_command", required=True)
    sub.add_parser("show", help="print the token, for a tool that you set up by hand").set_defaults(func=_command)
    sub.add_parser("rotate", help="make a new token and end every session").set_defaults(func=_command)
    link = sub.add_parser("login-link", help="print a link that signs a browser in once")
    link.add_argument("--port", type=int, default=UI_PORT, help=f"port of the Web UI (default {UI_PORT})")
    link.set_defaults(func=_command)
