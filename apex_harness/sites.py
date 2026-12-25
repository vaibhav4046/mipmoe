"""Websites that may use the model on this computer ("Bring your own computer"). None may, until the person says yes.

  * A grant is for one exact address (scheme, host and port). The website gets a key of its own. Apex keeps only the hash.
    ``<home>/.apex/auth/sites`` has one sealed file for each website. To remove the file ends the access, also in the
    middle of an answer. A new Apex token (``apex auth rotate``) ends the access of every website.
  * ``server/site_gate.py`` answers the requests of websites. They get to the model and to nothing else.
  * The person can type the address and copy a key, or the website can open ``/connect`` (OAuth code flow with PKCE).

What it does not stop: a program on this computer that sends the Origin header of a website and knows the key of it.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import re
import secrets
import sys
import threading
import time
from datetime import date
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from . import auth, sealed

KEY_PREFIX = "apex-site-"
MODEL = "apex-local"            # the only model that a website sees
DAILY_TOKENS = 200_000          # written by the model: about two hours at 25 tokens a second
ANSWER_TOKENS = 8_192
ASK_TTL_S, CODE_TTL_S = 600.0, 120.0
MAX_OPEN = 50                   # open questions and unused codes: a page cannot fill the memory
CONNECT_PATH, EXCHANGE_PATH = "/connect", "/connect/token"
NOT_AN_ADDRESS = "This is not the address of a website. Copy it from the address bar, for example https://example.com."
OLD_QUESTION = "This question is too old or was answered already. Go back to the website and start again."
_HOST = re.compile(r"[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?(\.[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?)*")
_B64_SHA256 = re.compile(r"[A-Za-z0-9_-]{43}")
_VERIFIER = re.compile(r"[A-Za-z0-9._~-]{43,128}")
_lock = threading.RLock()


class SiteError(ValueError):
    """Something the person or the website can correct. The text says what to do."""


# --- addresses ---------------------------------------------------------------------------------------------------------


def is_local(host: str) -> bool:
    return host in ("localhost", "127.0.0.1") or host.endswith(".localhost")


def origin_of(address: str) -> str:
    """The origin of an address, as a browser writes it in the Origin header. An international name is in its ASCII form."""
    text = address.strip()
    if not text or len(text) > 2000 or "\\" in text or any(ord(c) <= 32 or ord(c) == 127 for c in text):
        raise SiteError(NOT_AN_ADDRESS)
    try:
        parts = urlsplit(text if "://" in text else f"https://{text}")
        host, port = (parts.hostname or "").encode("idna").decode("ascii").lower(), parts.port
    except (ValueError, UnicodeError):
        raise SiteError(NOT_AN_ADDRESS) from None
    if parts.scheme not in ("http", "https") or "@" in parts.netloc or not _HOST.fullmatch(host):
        raise SiteError(NOT_AN_ADDRESS)
    if parts.scheme == "http" and not is_local(host):
        raise SiteError("Only an address with https can use Apex. With http, others on the network can take the key.")
    usual = port is None or port == {"http": 80, "https": 443}[parts.scheme]
    return f"{parts.scheme}://{host}" + ("" if usual else f":{port}")


# --- the grants ----------------------------------------------------------------------------------------------------------


def _folder() -> Path:
    return auth.folder() / "sites"


def _path(origin: str) -> Path:
    return _folder() / f"{auth._digest(origin)[:32]}.json"


def _load(path: Path) -> dict:
    """A missing or damaged file is empty: the website then has no access."""
    try:
        data = sealed.load(path)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def find(origin: str) -> dict | None:
    """The grant of this exact origin."""
    grant = _load(_path(origin))
    return grant if grant.get("origin") == origin and grant.get("owner") == auth._digest(auth.token()) else None


def allow(address: str, daily: int | None = None, answer: int | None = None) -> tuple[str, str]:
    """(origin, new key). A second time for the same website: the old key stops, and the limits stay."""
    origin = origin_of(address)
    old = find(origin) or {}
    daily, answer = daily or old.get("daily", DAILY_TOKENS), answer or old.get("answer", ANSWER_TOKENS)
    if min(daily, answer) < 1:
        raise SiteError("A limit is a number of tokens, 1 or more.")
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    auth._prepare()
    _folder().mkdir(exist_ok=True)      # no mode, as for the phones: the parent is for its owner only
    with _lock:
        sealed.store(_path(origin), {"origin": origin, "key": auth._digest(key), "owner": auth._digest(auth.token()),
                                     "created": time.time(), "daily": daily, "answer": answer})
    return origin, key


def remove(address: str) -> str:
    origin = origin_of(address)
    for code in [code for code, item in list(_codes.items()) if item["origin"] == origin]:
        _codes.pop(code, None)
    with _lock:
        try:
            _path(origin).unlink()
        except FileNotFoundError:
            raise SiteError(f"{origin} is not in the list.") from None
        _path(origin).with_suffix(".used").unlink(missing_ok=True)
    stop(origin)
    return origin


def used(origin: str) -> dict:
    """What the website used today. Its file is not the file of the grant, so that a count never brings back a removed grant."""
    data, today = _load(_path(origin).with_suffix(".used")), date.today().isoformat()
    return {"day": today, "tokens": data.get("tokens", 0) if data.get("day") == today else 0, "last": data.get("last")}


def charge(origin: str, tokens: int) -> None:
    with _lock:
        if _path(origin).is_file():
            now = used(origin)
            sealed.store(_path(origin).with_suffix(".used"), {**now, "tokens": max(0, now["tokens"] + tokens), "last": time.time()})


def listing() -> list[dict]:
    """For the person. No key and no hash."""
    grants = [grant for path in _folder().glob("*.json") if (grant := find(str(_load(path).get("origin"))))]
    rows = [{**{name: grant[name] for name in ("origin", "created", "daily", "answer")},
             "used": (now := used(grant["origin"]))["tokens"], "last": now["last"]} for grant in grants]
    return sorted(rows, key=lambda row: row["origin"])


# --- the connect flow: question, one-time code, key. Both lists are in memory and end with the server ------------------------


_asks: dict[str, dict] = {}
_codes: dict[str, dict] = {}      # hash of the code -> the website that may use it


def _keep(items: dict[str, dict], name: str, value: dict) -> None:
    now = time.monotonic()
    for old in [key for key, item in list(items.items()) if item["ends"] <= now]:
        items.pop(old, None)
    while len(items) >= MAX_OPEN:
        items.pop(next(iter(items)), None)
    items[name] = value


def _take(items: dict[str, dict], name: str) -> dict | None:
    """Each entry works once, also after a wrong try."""
    item = items.pop(name, None)
    return item if item and time.monotonic() < item["ends"] else None


def ask(query: list[tuple[str, str]], base: str) -> dict:
    """Check what a website sent to /connect and keep it for the answer of the person."""
    sent = dict(query)
    if len(sent) != len(query):
        raise SiteError("The website sent the same field two times. Apex did not go on.")
    origin = origin_of(sent.get("client_id", ""))
    target = sent.get("redirect_uri", "")
    if origin != sent["client_id"] or "://" not in target or "#" in target or origin_of(target) != origin:
        raise SiteError("The website asked to send the answer to another address. Apex did not go on.")
    if (sent.get("response_type") != "code" or sent.get("code_challenge_method") != "S256"
            or not _B64_SHA256.fullmatch(sent.get("code_challenge", "")) or not 1 <= len(sent.get("state", "")) <= 200):
        raise SiteError("The website did not send a correct request. Its connection code needs an update.")
    parts = urlsplit(target)
    question = {"origin": origin, "back": f"{origin}{parts.path or '/'}?{parts.query}{'&' if parts.query else ''}", "base": base,
                "state": sent["state"], "challenge": sent["code_challenge"], "ends": time.monotonic() + ASK_TTL_S}
    ident = secrets.token_urlsafe(24)
    _keep(_asks, ident, question)
    return {"id": ident, "origin": origin}


def answer(ident: str, yes: bool) -> str | None:
    """The address to go back to with a one-time code. After a no the website gets nothing, not even the no."""
    question = _take(_asks, ident)
    if not yes:
        return None
    if not question:
        raise SiteError(OLD_QUESTION)
    code = secrets.token_urlsafe(32)
    _keep(_codes, auth._digest(code), {"origin": question["origin"], "challenge": question["challenge"], "ends": time.monotonic() + CODE_TTL_S})
    return question["back"] + urlencode({"code": code, "state": question["state"], "iss": question["base"]})


def _waiting(origin: str) -> bool:
    """The person said yes a moment ago, and the website did not fetch its key yet."""
    return any(item["origin"] == origin and time.monotonic() < item["ends"] for item in list(_codes.values()))


def exchange(origin: str, code: str, verifier: str) -> str:
    item = _take(_codes, auth._digest(code))
    made = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("utf-8", "replace")).digest()).rstrip(b"=").decode()
    if not item or item["origin"] != origin or not _VERIFIER.fullmatch(verifier) or not hmac.compare_digest(made, item["challenge"]):
        raise SiteError("This code is wrong, too old or used already. Connect again.")
    return allow(origin)[1]


# --- the answers on their way ---------------------------------------------------------------------------------------------


_running: dict[str, tuple | None] = {}      # origin -> (loop, task) of the answer on its way


def stop(origin: str | None = None) -> None:
    """End the answer of one website, or of all of them."""
    for name, call in list(_running.items()):
        if call and origin in (None, name):
            try:
                call[0].call_soon_threadsafe(call[1].cancel)      # phones have a loop of their own
            except RuntimeError:      # that loop ended just now
                pass


# --- `apex site` ---------------------------------------------------------------------------------------------------------


def _when(moment: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(moment)) if moment else "never"


def _command(args: argparse.Namespace) -> int:
    try:
        if args.site_command == "allow":
            origin, key = allow(args.origin, args.daily_tokens, args.answer_tokens)
            print(f"{origin} may use the model on this computer. Paste these into its AI model settings:")
            print(f"  Provider URL  http://127.0.0.1:{args.port}/v1\n  Key           {key}\n  Model         {MODEL}")
            print("Apex does not show the key again.", file=sys.stderr)
        elif args.site_command == "remove":
            print(f"{remove(args.origin)} has no access now.")
        else:
            rows = listing()
            for row in rows:
                print(f"{row['origin']}  allowed {_when(row['created'])}  last used {_when(row['last'])}  "
                      f"today {row['used']} of {row['daily']} tokens")
            if not rows:
                print("No website may use the model on this computer.")
    except (SiteError, auth.AuthError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def register(subparsers) -> None:
    parser = subparsers.add_parser("site", help="websites that may use the model on this computer")
    sub = parser.add_subparsers(dest="site_command", required=True)
    add = sub.add_parser("allow", help="make a key for one website")
    add.add_argument("origin", help="address of the website, for example https://example.com")
    add.add_argument("--port", type=int, default=auth.UI_PORT, help=f"port of the Web UI (default {auth.UI_PORT})")
    add.add_argument("--daily-tokens", type=int, default=None, help=f"tokens that the model writes for it in one day (default {DAILY_TOKENS})")
    add.add_argument("--answer-tokens", type=int, default=None, help=f"tokens in one answer (default {ANSWER_TOKENS})")
    sub.add_parser("list", help="show the websites")
    gone = sub.add_parser("remove", help="end the access of one website")
    gone.add_argument("origin", help="address of the website")
    for command in (add, gone, sub.choices["list"]):
        command.set_defaults(func=_command)
