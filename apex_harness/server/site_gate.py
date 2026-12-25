"""What a website may do: ask for the model list and for one answer at a time, with a key for its own address (see ``sites.py``).

  * ``AuthMiddleware`` answers a request from another website itself. Such a request gets to the model and to nothing
    else: no page, no tool, no file, no chat, no other route. ``_clean`` and ``AuthMiddleware._chat`` have the limits.
  * A website without a grant gets one empty refusal for everything, and its browser shows it the same error as a
    computer without Apex. What stays: a website can measure how long the refusal takes.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import time
from collections import Counter
from html import escape
from urllib.parse import parse_qsl, urlencode, urlsplit

from .. import auth
from ..sites import CONNECT_PATH, EXCHANGE_PATH, MODEL, SiteError, _path, _running, _waiting, charge, exchange, find, is_local, stop, used
from ..tokenomics.middleware import TRACKED_PATHS, parse_usage

SITE = "apex.site"             # in the ASGI scope: this request came from a website. No header can reach it
MAX_BODY_BYTES = 2 * 2**20
MAX_EXCHANGE_BYTES = 4096
TAIL_BYTES = 64 * 1024
TURN_WAIT_S, TURN_LOOK_S, MAX_IN_LINE = 120.0, 0.1, 8       # the agents of one website ask side by side, and do not try again after a 429
MODELS_PATH, CHAT_PATH = "/v1/models", "/v1/chat/completions"
# Everything else in a request is dropped: the engine has fields that lift the token limit, choose a slot or load a file.
PASSED_ON = ("tools", "tool_choice", "parallel_tool_calls", "temperature", "top_p", "stop", "seed", "response_format",
             "presence_penalty", "frequency_penalty", "reasoning_effort")
NO_ENGINE = "The model on this computer does not answer now. Open Apex and start a model, then try again."
BAD_REPLY = "The model wrote a reply that Apex could not read. Try again."
_HEADER_NAMES = re.compile(r"[A-Za-z0-9_, -]{1,1000}")
_own: set[object] = set()                   # model requests of the person now, from the page, a phone or a connected tool
_in_line: Counter[str] = Counter()
log = logging.getLogger(__name__)


def _clean(body: object, grant: dict, left: int) -> dict:
    """The request that goes to the engine: only known fields, text only, one model, and at most ``left`` tokens."""
    messages = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(messages, list) or not messages or not all(isinstance(message, dict) for message in messages):
        raise SiteError("Send a JSON object with a list of messages.")
    for message in messages:
        content = message.get("content")
        parts = content if isinstance(content, list) else []
        if not isinstance(content, (str, list, type(None))) or any(not isinstance(p, dict) or p.get("type") != "text" for p in parts):
            raise SiteError("The model on this computer reads text only.")      # the engine would also fetch the address of an image
    # The engine reuses what it has read when two prompts start alike. With this first line, no prompt of a website starts like
    # a chat of the person, so its speed does not show what that chat says.
    first, line = messages[0], f"Website: {grant['origin']}"
    if first.get("role") in ("system", "developer"):
        text = first.get("content") or ""
        text = text if isinstance(text, str) else "\n".join(str(part.get("text", "")) for part in text)
        messages = [{**first, "content": f"{line}\n\n{text}"}, *messages[1:]]
    else:
        messages = [{"role": "system", "content": line}, *messages]
    asked = body.get("max_completion_tokens") or body.get("max_tokens")
    most = min(grant["answer"], left)
    limit = min(asked, most) if isinstance(asked, int) and asked > 0 else most
    stream = body.get("stream") is True
    return {**{name: body[name] for name in PASSED_ON if body.get(name) is not None}, "model": "apex", "messages": messages, "stream": stream,
            "max_tokens": int(limit),
            # the engine's templates put tools before our first line, so with tools nothing from an earlier prompt is reused
            **({"cache_prompt": False} if body.get("tools") else {}), **({"stream_options": {"include_usage": True}} if stream else {})}


async def _read(receive, most: int) -> bytes | None:
    """The body, or None when it is too large or the website went away."""
    data = b""
    while True:
        part = await receive()
        data += part.get("body", b"")
        if part["type"] != "http.request" or len(data) > most:
            return None
        if not part.get("more_body"):
            return data


def _json(data: bytes) -> object:
    try:
        return json.loads(data)
    except (ValueError, RecursionError):
        return None


async def _nothing(send) -> None:
    """The one answer for a website without a grant. The last header makes the browser hide that there was an answer at all."""
    await auth._reply(send, 403, b"", b"text/plain", (b"cross-origin-resource-policy", b"same-origin"))


async def _say(send, cors: tuple, status: int, data: dict, *extra: tuple[bytes, bytes]) -> None:
    await auth._reply(send, status, json.dumps(data).encode(), b"application/json", *cors, *extra)


async def _error(send, cors: tuple, status: int, kind: str, text: str, wait: int = 0) -> None:
    extra = ((b"retry-after", str(wait).encode()),) if wait else ()
    await _say(send, cors, status, {"error": {"type": kind, "code": kind, "message": text}}, *extra)


def _opens_connect(scope: dict, headers: dict[str, list[str]]) -> bool:
    return (scope["path"], scope["method"]) == (CONNECT_PATH, "GET") and _from_elsewhere(headers) and _is_page(headers)


def _from_elsewhere(headers: dict[str, list[str]]) -> bool:
    return any(site in ("cross-site", "same-site") for site in headers.get("sec-fetch-site", []))


def _is_page(headers: dict[str, list[str]]) -> bool:
    return headers.get("sec-fetch-mode") == ["navigate"] and headers.get("sec-fetch-dest") == ["document"]


def _is_remote_site(origin: str) -> bool:
    """A web address that is not on this computer. ``null``, an extension or a desktop app is not one."""
    if not origin.lower().startswith(("http://", "https://")):
        return False
    try:
        return not is_local(urlsplit(origin).hostname or "")
    except ValueError:
        return True


class AuthMiddleware(auth.AuthMiddleware):
    """The sign-in check of Apex, with the websites in front of it: what a website sends never gets to the sign-in."""

    def __init__(self, app) -> None:
        super().__init__(self._signed_in)
        self.inner = app

    async def _signed_in(self, scope, receive, send):
        """A request that passed the check. For one to the model, the person goes first: the answers for websites end."""
        if scope["type"] != "http" or scope["path"] not in TRACKED_PATHS:
            return await self.inner(scope, receive, send)
        mark = object()
        _own.add(mark)
        # ponytail: also when the engine has a free slot. Ask it for its slots if websites are stopped too often
        stop()
        try:
            await self.inner(scope, receive, send)
        finally:
            _own.discard(mark)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or auth.PHONE in scope:
            return await super().__call__(scope, receive, send)
        headers = auth._headers(scope)
        if auth._through_proxy(headers):
            return await super().__call__(scope, receive, send)
        if _opens_connect(scope, headers):
            return await self._come_in(scope, send)
        if self._from_a_site(scope, headers):
            return await self._site(scope, headers, receive, send)
        await super().__call__(scope, receive, send)

    def _from_a_site(self, scope, headers) -> bool:
        origins = headers.get("origin", [])
        if headers.get("sec-fetch-site") == ["same-origin"]:
            return False      # only the browser sets this, so this is our own page, also behind a proxy that changes Host
        if origins and origins != [f"{scope['scheme']}://{headers.get('host', [''])[0]}"]:
            if any(_is_remote_site(origin) or find(origin) or _waiting(origin) for origin in origins):
                return True      # also with the main key: no website has a use for that one
        elif origins:
            return False
        return _from_elsewhere(headers) and not _is_page(headers) and not (auth.enabled() and self._key_ok(headers))

    @staticmethod
    async def _come_in(scope, send) -> None:
        """A browser does not send our cookie when a website opens a page of ours. This page opens the same address again, and
        then the browser sends it. It shows nothing that the website does not know."""
        query = scope.get("query_string", b"").decode("latin-1")
        if len(query) > 8000:
            return await _nothing(send)
        address = escape(f"{CONNECT_PATH}?{urlencode(parse_qsl(query, keep_blank_values=True))}")
        page = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                f'<title>Connect a website</title><meta http-equiv="refresh" content="0;url={address}"></head>'
                f'<body><p><a href="{address}">Go on</a></p></body></html>')
        await auth._reply(send, 200, page.encode(), b"text/html; charset=utf-8", (b"cross-origin-opener-policy", b"same-origin"),
                          (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'; base-uri 'none'"))

    async def _site(self, scope, headers, receive, send) -> None:
        origins, path, method, port = headers.get("origin", []), scope["path"], scope["method"], (scope.get("server") or ("", 0))[1]
        if len(origins) != 1 or headers.get("host") not in ([f"127.0.0.1:{port}"], [f"localhost:{port}"]):
            return await _nothing(send)
        origin = origins[0]
        grant = find(origin)
        may = {MODELS_PATH: "GET", CHAT_PATH: "POST"} if grant else {}
        if _waiting(origin):
            may[EXCHANGE_PATH] = "POST"
        cors = ((b"access-control-allow-origin", origin.encode("latin-1")), (b"vary", b"Origin"), (b"access-control-expose-headers", b"Retry-After"))
        if path not in may:
            return await _nothing(send)
        if method == "OPTIONS" and headers.get("access-control-request-method") == [may[path]]:
            return await self._preflight(headers, send, cors, may[path])
        if method != may[path]:
            return await _nothing(send)
        if path == EXCHANGE_PATH:
            return await self._exchange(scope, origin, receive, send, cors)
        keys = auth._sent_keys(headers)
        if len(keys) != 1 or not hmac.compare_digest(auth._digest(keys[0]), grant["key"]):
            return await _error(send, cors, 401, "authentication_error", "Apex does not know this key. Connect this website to Apex again.")
        if path == MODELS_PATH:
            return await _say(send, cors, 200, {"object": "list", "data": [
                {"id": MODEL, "object": "model", "created": int(grant["created"]), "owned_by": "apex"}]})
        if not await self._turn(origin):
            return await _error(send, cors, 429, "rate_limit_error", "This website already gets an answer. Wait until it ends, then try again.", 5)
        try:
            if find(origin) != grant:      # removed, or a new key, while it waited
                return await _nothing(send)
            await self._chat(scope, grant, headers, receive, send, cors)
        finally:
            _running.pop(origin, None)

    @staticmethod
    async def _turn(origin: str) -> bool:
        """Take the one place of this website, now or after a short wait. False when the line is full or the wait too long."""
        if _in_line[origin] >= MAX_IN_LINE:
            return False
        _in_line[origin] += 1
        try:
            end = time.monotonic() + TURN_WAIT_S
            while origin in _running:
                if time.monotonic() >= end:
                    return False
                await asyncio.sleep(TURN_LOOK_S)
            _running[origin] = None      # no await since the check, so two requests cannot both pass it
            return True
        finally:
            _in_line[origin] -= 1

    @staticmethod
    async def _preflight(headers, send, cors: tuple, method: str) -> None:
        extra = [(b"access-control-allow-methods", method.encode()), (b"access-control-max-age", b"600")]
        wanted = ",".join(headers.get("access-control-request-headers", []))
        if _HEADER_NAMES.fullmatch(wanted):
            extra.append((b"access-control-allow-headers", wanted.encode()))      # each one is dropped before the request goes on
        if headers.get("access-control-request-private-network") == ["true"]:
            extra.append((b"access-control-allow-private-network", b"true"))
        await auth._reply(send, 204, b"", b"text/plain", *cors, *extra)

    @staticmethod
    async def _exchange(scope, origin: str, receive, send, cors: tuple) -> None:
        body = _json(await _read(receive, MAX_EXCHANGE_BYTES) or b"")
        fields = body if isinstance(body, dict) else {}
        try:
            key = exchange(origin, str(fields.get("code") or ""), str(fields.get("code_verifier") or ""))
        except SiteError as exc:
            return await _error(send, cors, 400, "invalid_grant", str(exc))
        except OSError:
            return await _error(send, cors, 503, "server_error", "Apex could not save the grant. Check the free disk space, then connect again.")
        grant = find(origin) or {}
        await _say(send, cors, 200, {"access_token": key, "token_type": "Bearer", "model": MODEL,
                                     "base_url": f"http://127.0.0.1:{scope['server'][1]}/v1",
                                     "daily_tokens": grant.get("daily"), "answer_tokens": grant.get("answer")})

    async def _chat(self, scope, grant: dict, headers, receive, send, cors: tuple) -> None:
        from .app import BACKEND_URL      # here, because app imports this module

        origin = grant["origin"]
        if not auth.is_loopback(BACKEND_URL):
            return await _error(send, cors, 503, "server_error", "Apex uses a model on another computer now. Websites can use only a local one.")
        if _own:
            return await _error(send, cors, 429, "rate_limit_error", "The owner of this computer uses the model now. Try again in a moment.", 5)
        left = grant["daily"] - used(origin)["tokens"]
        if left < 1:
            return await _error(send, cors, 429, "insufficient_quota", "This website used all its tokens for today. "
                                "The owner of this computer can give it a higher limit in Apex.", 3600)
        size = headers.get("content-length", ["0"])[0]
        body = await _read(receive, MAX_BODY_BYTES) if not size.isdigit() or int(size) <= MAX_BODY_BYTES else None
        if body is None:
            return await _error(send, cors, 413, "invalid_request_error", f"The request is larger than {MAX_BODY_BYTES // 2**20} MB.")
        try:
            payload = _clean(_json(body), grant, left)
            charge(origin, payload["max_tokens"])      # all of it now. What the model did not write comes back at the end
        except SiteError as exc:
            return await _error(send, cors, 400, "invalid_request_error", str(exc))
        except OSError:
            return await _error(send, cors, 503, "server_error", "Apex could not save its count. Check the free disk space.")
        await _Answer(self.inner, scope, grant, payload, send, cors).run(receive)


class _Answer:
    """One answer for a website, from the request to the last byte."""

    def __init__(self, app, scope, grant: dict, payload: dict, send, cors: tuple) -> None:
        origin = grant["origin"]
        self.app, self.origin, self.grant, self.payload, self.send, self.cors = app, origin, grant, payload, send, cors
        self.body = json.dumps(payload).encode("ascii")
        # no header of the website goes on: some of them mean something inside Apex
        self.scope = {**scope, SITE: origin, "headers": [(b"host", f"127.0.0.1:{scope['server'][1]}".encode()), (b"content-type", b"application/json"),
                                           (b"content-length", str(len(self.body)).encode())]}
        self.status, self.started, self.ended, self.tail = 0, False, False, b""

    async def run(self, receive) -> None:
        work = asyncio.ensure_future(self.app(self.scope, self._receive, self._pass_on))
        gone = asyncio.ensure_future(self._wait_until_gone(receive))
        _running[self.origin] = (asyncio.get_running_loop(), work)
        if _own:      # the person came while the request was read
            work.cancel()
        try:
            await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
            left = not work.done()
            stopped = not left and work.cancelled()
            if not left and not stopped and work.exception() and _path(self.origin).is_file():
                log.error("an answer for a website failed: %s", type(work.exception()).__name__)
        finally:
            work.cancel()
            gone.cancel()
            await asyncio.gather(work, gone, return_exceptions=True)
        self._settle(stopped)
        if left or self.ended:
            return
        if find(self.origin) == self.grant:
            await self._explain(stopped)
        elif not self.started:      # removed, or a new key: the same empty refusal as for a website without a grant
            await _nothing(self.send)

    async def _receive(self) -> dict:
        body, self.body = self.body, None
        if body is not None:
            return {"type": "http.request", "body": body, "more_body": False}
        return await asyncio.get_running_loop().create_future()      # never: `run` cancels the work when the website goes away

    @staticmethod
    async def _wait_until_gone(receive) -> None:
        while (await receive())["type"] != "http.disconnect":
            pass

    async def _pass_on(self, message: dict) -> None:
        if message["type"] == "http.response.start":
            self.status = message["status"]
            self.kind = dict(message.get("headers", [])).get(b"content-type", b"application/json")
            return      # sent with the first part, so that a problem before it has a status of its own
        if self.status >= 500:      # its text has addresses and names from inside
            return
        if find(self.origin) != self.grant:
            raise asyncio.CancelledError      # removed, or a new key, while it got an answer
        if not self.started:
            self.started = True
            await self.send({"type": "http.response.start", "status": self.status, "headers": [
                (b"content-type", self.kind), (b"cache-control", b"no-store"), *self.cors]})
        self.tail = (self.tail + message.get("body", b""))[-TAIL_BYTES:]
        self.ended = not message.get("more_body")
        await self.send(message)

    def _settle(self, stopped: bool) -> None:
        """Give back the tokens that the model did not write. Without a count from the engine, all of them stay used."""
        written = parse_usage(self.tail)[1] if self.status < 400 else None if self.status == 502 else 0      # 502: it wrote, and we cannot use it
        if written is None and stopped and not self.started:
            written = 0
        if written is not None:
            try:
                charge(self.origin, written - self.payload["max_tokens"])
            except OSError:
                log.warning("the count of a website was not saved")

    async def _explain(self, stopped: bool) -> None:
        text = "The owner of this computer uses the model now. Try again in a moment." if stopped else BAD_REPLY if self.status == 502 else NO_ENGINE
        if not stopped:
            log.warning("an answer for a website failed with status %s", self.status)      # the status only, never its text
        if self.started:      # a stream: the error is its last event, and there is no normal end
            event = json.dumps({"error": {"type": "server_error", "message": text}})
            return await self.send({"type": "http.response.body", "body": f"\n\ndata: {event}\n\n".encode()})
        if stopped:
            return await _error(self.send, self.cors, 429, "rate_limit_error", text, 5)
        await _error(self.send, self.cors, 503, "server_error", text)
