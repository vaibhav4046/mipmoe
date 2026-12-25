"""Websites that may use the model: the grant, the two ways to give it, the limits, and what an attacker can try. No engine runs."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import http.server
import json
import re
import shutil
import socket
import ssl
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient

from apex_harness import auth, cli, remote, sealed, sites
from apex_harness.server import app as gateway
from apex_harness.server import site_gate
from tests.conftest import real_browser
from tests.test_auth import _routes

SITE = "https://recheck.example"
CHAT, MODELS, TOKEN = "/v1/chat/completions", "/v1/models", "/connect/token"
PAGE = {"Origin": "http://127.0.0.1:8088", "Sec-Fetch-Site": "same-origin"}
ASK = {"messages": [{"role": "user", "content": "PRIVATE-PROMPT"}]}
VERIFIER = "v" * 43
CHALLENGE = base64.urlsafe_b64encode(hashlib.sha256(VERIFIER.encode()).digest()).rstrip(b"=").decode()
WEB = Path(site_gate.__file__).parent / "ui_static"


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("APEX_HOME", str(tmp_path))
    monkeypatch.setenv("APEX_GOVERNANCE_DIR", str(tmp_path / "governance"))
    monkeypatch.delenv("APEX_AUTH")
    for items in (auth._sessions, sites._asks, sites._codes, sites._running, site_gate._own, site_gate._in_line):
        items.clear()
    for seen in auth._failures.values():
        seen.clear()
    return tmp_path


class Engine:
    """Stands in for llama-server: it keeps what it got and answers with ``written`` tokens."""

    def __init__(self) -> None:
        self.seen: list[dict] = []
        self.written, self.status, self.pause = 7, 200, None

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.seen.append({"body": body, "headers": request.headers, "url": str(request.url)})
        if self.pause:
            await self.pause()
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "/opt/private-folder/model.gguf is broken", "type": "x"}})
        usage = {"prompt_tokens": 5, "completion_tokens": self.written}
        if not body["stream"]:
            return httpx.Response(200, json={"model": "m", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}], "usage": usage})
        parts = [{"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
                 {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}, {"choices": [], "usage": usage}]

        async def lines():
            for part in parts:
                yield f"data: {json.dumps(part)}\n\n".encode()
                if self.pause:
                    await self.pause()
            yield b"data: [DONE]\n\n"

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=lines())


@pytest.fixture
def engine(monkeypatch) -> Engine:
    made, real = Engine(), httpx.AsyncClient
    monkeypatch.setattr(gateway, "BACKEND_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **options: real(transport=httpx.MockTransport(made), headers=options.get("headers")))
    return made


@pytest.fixture
def web() -> TestClient:
    """A browser or a program without a session."""
    return TestClient(gateway.app, base_url="http://127.0.0.1:8088", follow_redirects=False)


@pytest.fixture
def person() -> TestClient:
    client = TestClient(gateway.app, base_url="http://127.0.0.1:8088", headers=PAGE, follow_redirects=False)
    assert client.get("/login", params={"code": auth.new_code()}).status_code == 303
    return client


def site(key: str, origin: str = SITE, **more: str) -> dict:
    return {"Origin": origin, "Authorization": f"Bearer {key}", "Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "cors", **more}


def learned_nothing(reply) -> bool:
    """The same empty answer for every website and every address, and one that the browser hides from the website."""
    visible = {name for name in reply.headers if name.startswith("access-control-")}
    return (reply.status_code == 403 and reply.content == b"" and not visible and "apex" not in str(reply.headers).lower()
            and reply.headers["cross-origin-resource-policy"] == "same-origin")


# --- the address -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("typed", "origin"), [
    ("https://recheck.example", SITE), ("recheck.example", SITE), (" https://Recheck.Example:443/start?x=1#top ", SITE),
    ("https://recheck.example:8443/", "https://recheck.example:8443"), ("http://localhost:5173", "http://localhost:5173"),
    ("https://b\u00fccher.example", "https://xn--bcher-kva.example"),
])
def test_an_address_becomes_the_origin_that_a_browser_sends(typed: str, origin: str) -> None:
    assert sites.origin_of(typed) == origin


@pytest.mark.parametrize("typed", [
    "", " ", "null", "*", "https://", "https://*", "https://*.example", "http://recheck.example", "file:///c:/x", "javascript:alert(1)", "ftp://recheck.example",
    "https://recheck.example@evil.example", "https://recheck.example\\@evil.example", "https://recheck.example:99999", "https://recheck.example.",
    "https://re check.example", "https://recheck.example\r\nX: y", "https://recheck%2eexample", "https://" + "a" * 3000,
])
def test_what_is_not_one_website_is_refused(typed: str) -> None:
    if typed in ("null",):      # a bare word is a host name, never the opaque origin
        assert sites.origin_of(typed) == "https://null"
        return
    with pytest.raises(sites.SiteError):
        sites.allow(typed)


# --- by hand: what sites do today -------------------------------------------------------------------------------------------


def test_only_a_hash_is_saved_and_the_file_is_sealed(home: Path) -> None:
    _, key = sites.allow(SITE)
    files = [path for path in (home / ".apex" / "auth" / "sites").iterdir()]
    raw = b"".join(path.read_bytes() for path in files)
    assert len(files) == 1 and key.encode() not in raw and "recheck" not in files[0].name
    assert raw.startswith(sealed.MARK) == sealed.SEALED
    assert key not in json.dumps(sites.find(SITE)) and "key" not in sites.listing()[0]


def test_a_site_reads_the_models_and_gets_an_answer(web, engine) -> None:
    _, key = sites.allow(SITE)
    models = web.get(MODELS, headers=site(key))
    assert models.status_code == 200 and [m["id"] for m in models.json()["data"]] == ["apex-local"]
    reply = web.post(CHAT, json=ASK, headers=site(key))
    assert reply.status_code == 200 and reply.json()["choices"][0]["message"]["content"] == "hi"
    for answer in (models, reply):
        assert answer.headers["access-control-allow-origin"] == SITE and answer.headers["vary"] == "Origin"
        assert "access-control-allow-credentials" not in answer.headers and not [n for n in answer.headers if n.startswith("x-apex")]
    row = sites.listing()[0]
    assert row["used"] == 7 and row["last"] and row["daily"] == sites.DAILY_TOKENS


def test_a_stream_with_tools_goes_through(web, engine) -> None:
    _, key = sites.allow(SITE)
    tools = [{"type": "function", "function": {"name": "read_document", "parameters": {"type": "object"}}}]
    reply = web.post(CHAT, json={**ASK, "stream": True, "tools": tools, "tool_choice": "auto", "model": "anything"}, headers=site(key))
    assert reply.headers["content-type"].startswith("text/event-stream") and reply.text.rstrip().endswith("[DONE]") and '"hi"' in reply.text
    assert engine.seen[0]["body"]["tools"][0]["function"]["name"] == "read_document" and sites.used(SITE)["tokens"] == 7


def test_the_preflight_of_a_browser(web) -> None:
    sites.allow(SITE)
    ask = {"Origin": SITE, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization,content-type,x-stainless-os"}
    reply = web.options(CHAT, headers=ask)
    assert reply.status_code == 204 and reply.headers["access-control-allow-origin"] == SITE and reply.headers["access-control-allow-methods"] == "POST"
    assert reply.headers["access-control-allow-headers"] == "authorization,content-type,x-stainless-os"
    assert "access-control-allow-private-network" not in reply.headers
    private = web.options(CHAT, headers={**ask, "Access-Control-Request-Private-Network": "true"})
    assert private.headers["access-control-allow-private-network"] == "true"
    assert learned_nothing(web.options(CHAT, headers={**ask, "Access-Control-Request-Method": "DELETE"}))
    assert learned_nothing(web.options("/ui/api/agent", headers=ask))


# --- the address is the lock ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("origin", [
    "https://evil.example", "http://recheck.example", "https://recheck.example:8443", "https://recheck.example.evil.example", "https://evil-recheck.example",
    "https://www.recheck.example", "https://recheck.example.", "https://RECHECK.example", "https://recheck.example/", "https://xn--rechek-example",
])
def test_the_key_from_another_address_is_nothing(web, engine, origin: str) -> None:
    _, key = sites.allow(SITE)
    for reply in (web.get(MODELS, headers=site(key, origin)), web.post(CHAT, json=ASK, headers=site(key, origin)),
                  web.options(CHAT, headers={"Origin": origin, "Access-Control-Request-Method": "POST"})):
        assert learned_nothing(reply)
    assert not engine.seen


def test_no_origin_a_null_origin_or_two_origins(web, engine) -> None:
    _, key = sites.allow(SITE)
    alone = {"Authorization": f"Bearer {key}"}
    assert web.post(CHAT, json=ASK, headers=alone).status_code == 401      # a program: the key is not the key of a program
    assert learned_nothing(web.post(CHAT, json=ASK, headers=site(key, "null")))
    assert web.post(CHAT, json=ASK, headers={**alone, "Origin": "null"}).status_code == 401
    for pair in ((SITE, "https://evil.example"), ("https://evil.example", SITE), (SITE, SITE), ("http://127.0.0.1:8088", SITE)):
        assert learned_nothing(web.get(MODELS, headers=[("Authorization", f"Bearer {key}"), *(("Origin", origin) for origin in pair)]))
    assert not engine.seen


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.1:9999", "localhost", "localhost:80", "recheck.example", "127.0.0.1.evil.example:8088", "[::1]:8088", "testserver:8088"])
def test_another_host_name_is_refused(web, engine, host: str) -> None:
    """DNS rebinding: the page of the attacker calls its own name, and that name points at this computer."""
    _, key = sites.allow(SITE)
    reply = web.post(CHAT, json=ASK, headers=site(key, Host=host))
    assert reply.status_code in (400, 403) and "access-control-allow-origin" not in reply.headers and "apex" not in reply.text.lower() and not engine.seen
    assert web.get(MODELS, headers=site(key, Host="localhost:8088")).status_code == 200


def test_the_new_routes_are_closed_and_the_host_check_stays_first(web) -> None:
    mine = {(m, p) for p, route in _routes(gateway.app.routes) if p == "/connect" or p.startswith("/ui/api/sites") for m in route.methods}
    assert {p for _, p in mine} == {"/connect", "/ui/api/sites", "/ui/api/sites/{action}"}
    assert {web.request(method, path).status_code for method, path in mine} == {401} and web.post(TOKEN).status_code == 401
    assert [m.cls.__name__ for m in gateway.app.user_middleware][:2] == ["TrustedHostMiddleware", "AuthMiddleware"]


def test_a_rebound_name_is_not_our_own_page(web) -> None:
    same = {"Origin": "http://evil.example:8088", "Host": "evil.example:8088", "Sec-Fetch-Site": "same-origin"}
    assert web.get("/ui/api/sites", headers=same).status_code == 400


# --- a site key opens nothing else ------------------------------------------------------------------------------------------------


def test_a_site_key_opens_no_other_route(web, engine) -> None:
    _, key = sites.allow(SITE)
    checked = 0
    for full, route in _routes(gateway.app.routes):
        for method in getattr(route, "methods", None) or []:
            path = re.sub(r"\{[^}]+\}", "1", full)
            if (method, path) in (("GET", MODELS), ("POST", CHAT)):
                continue
            checked += 1
            assert learned_nothing(web.request(method, path, headers=site(key))) or method == "HEAD", (method, path)
            if path not in ("/health", "/ui/static/1"):
                assert web.request(method, path, headers={"x-api-key": key}).status_code in (401, 429), (method, path)
    assert checked >= 60 and not engine.seen


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/responses", "/api/chat", "/v1//models", "/v1/models/", "/v1/chat/completions/..", "/V1/models", "/ui/static/theme.js", "/health", "/mcp"])
def test_other_spellings_and_protocols_are_closed(web, path: str) -> None:
    _, key = sites.allow(SITE)
    for method in ("GET", "POST"):
        assert learned_nothing(web.request(method, path, headers=site(key)))


def test_the_main_key_from_a_foreign_origin_is_refused(web, engine) -> None:
    sites.allow(SITE)
    for origin in ("https://evil.example", "http://192.168.1.9"):
        assert learned_nothing(web.post(CHAT, json=ASK, headers=site(auth.token(), origin)))
        assert learned_nothing(web.get("/ui/api/telemetry", headers={"Origin": origin, "x-api-key": auth.token()}))
    assert web.post(CHAT, json=ASK, headers=site(auth.token())).status_code == 401      # also from a website that has a grant
    assert not engine.seen
    assert web.get(MODELS, headers={"Authorization": f"Bearer {auth.token()}"}).status_code == 200      # a program still works
    assert web.get(MODELS, headers={"Authorization": f"Bearer {auth.token()}", "Origin": "vscode-webview://x"}).status_code == 200


def test_the_session_of_the_person_does_not_help_a_website(person) -> None:
    for more in ({"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}, {"Origin": SITE, "Sec-Fetch-Site": "cross-site"}):
        for path in ("allow", "remove", "answer"):
            assert learned_nothing(person.post(f"/ui/api/sites/{path}", json={"address": "https://evil.example"}, headers=more))
    for more in ({"Sec-Fetch-Site": "cross-site"}, {"Origin": "http://127.0.0.1:3000", "Sec-Fetch-Site": "same-site"}, {"Origin": "null"}):
        assert person.post("/ui/api/sites/allow", json={"address": "https://evil.example"}, headers={"Origin": "", **more}).status_code == 403
    assert not sites.listing()


@pytest.mark.parametrize("dest", ["script", "style", "image", "iframe", "empty"])
def test_a_page_cannot_find_out_that_apex_runs(web, dest: str) -> None:
    mode = "navigate" if dest == "iframe" else "no-cors"
    for path in ("/ui/static/theme.js", "/ui/static/apex-connect.js", "/health", "/app", "/login", "/connect", "/nothing"):
        assert learned_nothing(web.get(path, headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": mode, "Sec-Fetch-Dest": dest}))


# --- limits -------------------------------------------------------------------------------------------------------------------


def test_a_removed_or_replaced_grant_stops_at_once(web, engine, person) -> None:
    _, old = sites.allow(SITE)
    _, key = sites.allow(SITE)
    assert web.get(MODELS, headers=site(old)).status_code == 401 and web.get(MODELS, headers=site(key)).status_code == 200
    assert person.post("/ui/api/sites/remove", json={"address": SITE}).status_code == 200
    assert learned_nothing(web.get(MODELS, headers=site(key))) and sites.listing() == []
    _, key = sites.allow(SITE)
    auth.rotate()      # the person makes a new Apex token: every website ends
    assert learned_nothing(web.get(MODELS, headers=site(key)))


def test_a_count_never_brings_back_a_removed_grant() -> None:
    sites.allow(SITE)
    sites.remove(SITE)
    sites.charge(SITE, 10)
    assert sites.find(SITE) is None and not list(sites._folder().iterdir())


def test_the_site_cannot_choose_the_model_or_reach_engine_options(web, engine) -> None:
    _, key = sites.allow(SITE)
    bad = {"model": "claude-opus-4-1", "n_predict": -1, "id_slot": 0, "cache_prompt": True, "lora": [{"id": 0}], "n": 50, "max_tokens": 10**9,
           "max_completion_tokens": -5, "grammar": "x", "chat_template_kwargs": {"x": 1}, "temperature": 0.2}
    assert web.post(CHAT, json={**ASK, **bad}, headers=site(key, **{"X-Apex-Agent-Id": "boss", "Cookie": "a=b", "X-Apex-Action": "submit_external"})).status_code == 200
    sent = engine.seen[0]
    assert sent["body"]["model"] == "apex" and sent["body"]["max_tokens"] == sites.ANSWER_TOKENS and sent["body"]["temperature"] == 0.2
    assert not {"n_predict", "id_slot", "cache_prompt", "lora", "n", "grammar", "chat_template_kwargs", "max_completion_tokens"} & set(sent["body"])
    assert sent["url"].startswith("http://127.0.0.1:1/") and key not in str(sent["headers"]) and "cookie" not in sent["headers"]


def test_no_request_leaves_this_computer(web, engine, monkeypatch) -> None:
    _, key = sites.allow(SITE)
    monkeypatch.setattr(gateway, "BACKEND_URL", "https://api.cloud.example")
    assert web.post(CHAT, json=ASK, headers=site(key)).status_code == 503 and not engine.seen


def test_the_prompt_cannot_match_a_chat_of_the_person(web, engine) -> None:
    """Else the engine would answer faster when a website guesses the start of a private chat."""
    _, key = sites.allow(SITE)
    for first in ({"role": "system", "content": "You are Apex"}, {"role": "system", "content": [{"type": "text", "text": "You are Apex"}]}, {"role": "user", "content": "x"}):
        assert web.post(CHAT, json={"messages": [first]}, headers=site(key)).status_code == 200
    heads = [seen["body"]["messages"][0] for seen in engine.seen]
    assert all(head["role"] == "system" and head["content"].startswith(f"Website: {SITE}") for head in heads)
    assert [len(seen["body"]["messages"]) for seen in engine.seen] == [1, 1, 2] and "You are Apex" in heads[1]["content"]


@pytest.mark.parametrize("body", [
    b"", b"[]", b"{", b'"x"', b"DEEP", b'{"messages": []}', b'{"messages": "x"}', b'{"messages": [1]}', b'{"messages": [{"role": "user", "content": {"a": 1}}]}',
    b'{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://192.168.1.1/"}}]}]}',
])
def test_a_damaged_request_is_a_clear_400(web, engine, body: bytes) -> None:
    _, key = sites.allow(SITE)
    reply = web.post(CHAT, content=body.replace(b"DEEP", b"[" * 100_000), headers=site(key))
    assert reply.status_code == 400 and reply.json()["error"]["message"] and not engine.seen and sites.used(SITE)["tokens"] == 0


def test_a_body_that_is_too_large_is_refused(web, engine) -> None:
    _, key = sites.allow(SITE)
    large = b'{"messages": [{"role": "user", "content": "' + b"x" * site_gate.MAX_BODY_BYTES + b'"}]}'
    assert web.post(CHAT, content=large, headers=site(key)).status_code == 413
    assert web.post(CHAT, content=iter([large[:1000], large[1000:]]), headers=site(key)).status_code == 413      # no length sent
    assert not engine.seen and not sites._running


@pytest.mark.parametrize("piece", ["x", "a-", "a/", "a.", "{", "```", "\n"])
def test_a_large_odd_text_does_not_hold_up_apex(web, engine, piece: str) -> None:
    """The code behind the gate runs in the one loop of the server: what is slow there stops the person too."""
    _, key = sites.allow(SITE)
    text = piece * (site_gate.MAX_BODY_BYTES // 3 // len(piece))
    began = time.monotonic()
    assert web.post(CHAT, json={"messages": [{"role": "user", "content": text}]}, headers=site(key)).status_code == 200
    assert time.monotonic() - began < 5


def test_the_daily_limit(web, engine) -> None:
    _, key = sites.allow(SITE, daily=20, answer=15)
    engine.written = 12
    assert web.post(CHAT, json=ASK, headers=site(key)).status_code == 200
    assert web.post(CHAT, json=ASK, headers=site(key)).status_code == 200
    assert [seen["body"]["max_tokens"] for seen in engine.seen] == [15, 8]      # 20 for the day, 12 used
    reply = web.post(CHAT, json=ASK, headers=site(key))
    assert reply.status_code == 429 and "today" in reply.json()["error"]["message"] and reply.headers["access-control-allow-origin"] == SITE
    assert len(engine.seen) == 2
    sealed.store(sites._path(SITE).with_suffix(".used"), {"day": "2000-01-01", "tokens": 99})
    assert web.post(CHAT, json=ASK, headers=site(key)).status_code == 200      # a new day


def test_a_new_key_keeps_the_limits_and_the_count(web, engine) -> None:
    _, key = sites.allow(SITE, daily=9, answer=9)
    web.post(CHAT, json=ASK, headers=site(key))
    sites.allow(SITE)
    row = sites.listing()[0]
    assert (row["daily"], row["answer"], row["used"]) == (9, 9, 7)


def test_an_engine_error_shows_no_paths_and_costs_nothing(web, engine) -> None:
    _, key = sites.allow(SITE)
    engine.status = 500
    reply = web.post(CHAT, json=ASK, headers=site(key))
    assert reply.status_code == 503 and "private-folder" not in reply.text and "127.0.0.1" not in reply.text and reply.headers["access-control-allow-origin"] == SITE
    assert sites.used(SITE)["tokens"] == 0


def test_the_prompt_is_not_in_the_log(web, engine, caplog, home: Path) -> None:
    caplog.set_level(0)
    _, key = sites.allow(SITE)
    web.post(CHAT, json=ASK, headers=site(key))
    saved = b"".join(path.read_bytes() for path in home.rglob("*") if path.is_file())
    assert "PRIVATE-PROMPT" in json.dumps(engine.seen[0]["body"]) and "PRIVATE-PROMPT" not in caplog.text and key not in caplog.text
    assert b"PRIVATE-PROMPT" not in saved


# --- two requests at the same time ------------------------------------------------------------------------------------------------


class Call:
    """One raw request, so that a test can look at it and end it while it runs."""

    def __init__(self, headers: dict, body: dict) -> None:
        self.sent, self.gone, self.asked, self.data = [], asyncio.Event(), False, json.dumps(body).encode()
        scope = {"type": "http", "method": "POST", "path": CHAT, "scheme": "http", "query_string": b"", "root_path": "", "http_version": "1.1",
                 "server": ("127.0.0.1", 8088), "client": ("127.0.0.1", 5),
                 "headers": [(k.lower().encode(), v.encode()) for k, v in {"Host": "127.0.0.1:8088", **headers}.items()]}
        self.task = asyncio.ensure_future(gateway.app(scope, self.receive, self.send))

    async def receive(self) -> dict:
        if not self.asked:
            self.asked = True
            return {"type": "http.request", "body": self.data, "more_body": False}
        await self.gone.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: dict) -> None:
        self.sent.append(message)

    @property
    def status(self) -> int | None:
        return self.sent[0]["status"] if self.sent else None

    @property
    def text(self) -> str:
        return b"".join(message.get("body", b"") for message in self.sent).decode()


async def until(ready) -> None:
    for _ in range(500):
        if ready():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("it did not happen")


def test_one_request_at_a_time_for_each_site(engine, monkeypatch) -> None:
    monkeypatch.setattr(site_gate, "TURN_WAIT_S", 0.0)

    async def go() -> None:
        _, key = sites.allow(SITE)
        _, other = sites.allow("https://other.example")
        free = asyncio.Event()
        engine.pause = free.wait
        first = Call(site(key), ASK)
        await until(lambda: engine.seen)
        second, third = Call(site(key), ASK), Call(site(other, "https://other.example"), ASK)
        await second.task
        assert second.status == 429 and "already" in second.text and dict(second.sent[0]["headers"])[b"retry-after"]
        await until(lambda: len(engine.seen) == 2)      # another website has a place of its own
        free.set()
        await asyncio.gather(first.task, third.task)
        assert first.status == third.status == 200 and not sites._running

    asyncio.run(go())


def test_agents_of_one_site_that_ask_side_by_side_take_turns(engine, monkeypatch) -> None:
    monkeypatch.setattr(site_gate, "TURN_LOOK_S", 0.01)
    monkeypatch.setattr(site_gate, "MAX_IN_LINE", 2)
    at_work, most = 0, 0

    async def work() -> None:
        nonlocal at_work, most
        at_work += 1
        most = max(most, at_work)
        await asyncio.sleep(0.03)
        at_work -= 1

    async def go() -> None:
        _, key = sites.allow(SITE)
        engine.pause = work
        calls = [Call(site(key), ASK) for _ in range(5)]
        await asyncio.gather(*(call.task for call in calls))
        assert sorted(call.status for call in calls) == [200, 200, 200, 429, 429] and most == 1 and not sites._running
        free = asyncio.Event()
        engine.pause = free.wait
        first, second = Call(site(key), ASK), Call(site(key), ASK)
        await until(lambda: len(engine.seen) == 4)
        sites.remove(SITE)      # the second one waits, and its grant goes
        await asyncio.wait_for(asyncio.gather(first.task, second.task), 5)
        assert second.status == 403 and not second.text and len(engine.seen) == 4

    asyncio.run(go())


@pytest.mark.parametrize("stream", [False, True])
def test_the_person_goes_first(engine, stream: bool) -> None:
    async def go() -> None:
        _, key = sites.allow(SITE)
        mine = {"Authorization": f"Bearer {auth.token()}"}
        free = asyncio.Event()
        engine.pause = free.wait
        theirs = Call(site(key), {**ASK, "stream": stream})
        await until(lambda: engine.seen)
        if stream:
            engine.pause = None
            free.set()
            free = asyncio.Event()
            engine.pause = free.wait
            await until(lambda: theirs.sent)
        chat = Call(mine, {**ASK, "stream": False})
        await theirs.task      # it ends before the chat of the person does
        assert not chat.task.done()
        late = Call(site(key), ASK)
        await late.task
        assert late.status == 429 and "owner" in late.text
        assert (theirs.status, "owner" in theirs.text, "[DONE]" in theirs.text) == (200 if stream else 429, True, False)
        free.set()
        await chat.task
        assert chat.status == 200 and not sites._running and not site_gate._own
        assert sites.used(SITE)["tokens"] == (sites.ANSWER_TOKENS if stream else 0)      # no count from the engine: all of it stays used

    asyncio.run(go())


def test_a_request_without_the_key_does_not_stop_a_site(engine) -> None:
    async def go() -> None:
        _, key = sites.allow(SITE)
        free = asyncio.Event()
        engine.pause = free.wait
        theirs = Call(site(key), ASK)
        await until(lambda: engine.seen)
        await Call({"Authorization": "Bearer wrong"}, ASK).task
        await Call({"Origin": "https://evil.example"}, ASK).task
        await asyncio.sleep(0.05)
        assert not theirs.task.done()
        free.set()
        await theirs.task
        assert theirs.status == 200

    asyncio.run(go())


def test_a_site_that_goes_away_frees_its_place(engine) -> None:
    async def go() -> None:
        _, key = sites.allow(SITE)
        engine.pause = asyncio.Event().wait
        first = Call(site(key), ASK)
        await until(lambda: engine.seen)
        first.gone.set()
        await asyncio.wait_for(first.task, 5)
        assert not first.sent and not sites._running
        assert sites.used(SITE)["tokens"] == sites.ANSWER_TOKENS      # else a website could stop each answer before it is counted

    asyncio.run(go())


def test_remove_ends_an_answer_on_its_way(engine) -> None:
    async def go() -> None:
        _, key = sites.allow(SITE)
        free = asyncio.Event()
        engine.pause = free.wait
        first = Call(site(key), {**ASK, "stream": True})
        await until(lambda: engine.seen)
        sites._path(SITE).unlink()      # as `apex site remove` does in another process
        free.set()
        await asyncio.wait_for(first.task, 5)
        assert not first.text and not sites._running
        _, key = sites.allow(SITE)
        engine.pause = asyncio.Event().wait
        second = Call(site(key), ASK)
        await until(lambda: len(engine.seen) == 2)
        await asyncio.to_thread(sites.remove, SITE)      # as Settings does
        await asyncio.wait_for(second.task, 5)
        assert not second.text

    asyncio.run(go())


# --- the connect flow ----------------------------------------------------------------------------------------------------------


def query(**change: str) -> dict:
    return {"client_id": SITE, "redirect_uri": f"{SITE}/start?lang=en", "response_type": "code", "state": "st&te", "code_challenge": CHALLENGE,
            "code_challenge_method": "S256", **change}


def question(person, **change: str) -> str:
    page = person.get("/connect", params=query(**change))
    assert page.status_code == 200, page.text
    return re.search(r'data-ask="([^"]+)"', page.text)[1]


def yes(person, ident: str, answer: bool = True) -> str | None:
    reply = person.post("/ui/api/sites/answer", json={"id": ident, "yes": answer})
    assert reply.status_code == 200, reply.text
    return reply.json()["location"]


def code_of(location: str) -> str:
    return parse_qs(urlsplit(location).query)["code"][0]


def swap(web, code: str, verifier: str = VERIFIER, origin: str = SITE):
    return web.post(TOKEN, json={"code": code, "code_verifier": verifier}, headers={"Origin": origin, "Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "cors"})


@pytest.fixture
def signed(person):
    """The same browser as ``person``. A page load sends no Origin."""
    del person.headers["Origin"]
    client = TestClient(gateway.app, base_url="http://127.0.0.1:8088", headers=PAGE, cookies=person.cookies, follow_redirects=False)
    real = client.get
    client.get = lambda url, **options: person.get(url, **options) if url == "/connect" else real(url, **options)
    return client


def test_the_whole_connect_flow(web, signed, engine) -> None:
    back = yes(signed, question(signed))
    where, sent = urlsplit(back), parse_qs(urlsplit(back).query)
    assert f"{where.scheme}://{where.netloc}{where.path}" == f"{SITE}/start"
    assert sent["lang"] == ["en"] and sent["state"] == ["st&te"] and sent["iss"] == ["http://127.0.0.1:8088"] and not sites.listing()
    ask = {"Origin": SITE, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    assert web.options(TOKEN, headers=ask).headers["access-control-allow-origin"] == SITE
    reply = swap(web, sent["code"][0])
    got = reply.json()
    assert reply.status_code == 200 and reply.headers["access-control-allow-origin"] == SITE and reply.headers["cache-control"] == "no-store"
    assert got["base_url"] == "http://127.0.0.1:8088/v1" and got["model"] == sites.MODEL
    assert web.post(CHAT, json=ASK, headers=site(got["access_token"])).status_code == 200
    assert learned_nothing(swap(web, sent["code"][0]))      # the code is used: the address is closed again
    assert [row["origin"] for row in sites.listing()] == [SITE]


def test_a_used_an_old_a_foreign_and_a_guessed_code(web, signed, monkeypatch) -> None:
    code, spare = code_of(yes(signed, question(signed))), code_of(yes(signed, question(signed)))
    assert swap(web, code).status_code == 200
    again = swap(web, code)      # `spare` keeps the address open, so this is the code itself
    assert again.status_code == 400 and again.json()["error"]["code"] == "invalid_grant"
    assert swap(web, "guess").status_code == 400
    assert learned_nothing(swap(web, spare, origin="https://evil.example"))
    other = code_of(yes(signed, question(signed, client_id="https://evil.example", redirect_uri="https://evil.example/")))
    assert swap(web, spare, origin="https://evil.example").status_code == 400      # a stolen code of another website
    assert sites.find("https://evil.example") is None and other
    late = code_of(yes(signed, question(signed)))
    now = sites.time.monotonic()
    monkeypatch.setattr(sites.time, "monotonic", lambda: now + sites.CODE_TTL_S + 1)
    assert learned_nothing(swap(web, late))


def test_a_wrong_verifier_burns_the_code(web, signed) -> None:
    code, _spare = code_of(yes(signed, question(signed))), yes(signed, question(signed))
    for verifier in ("w" * 43, VERIFIER):
        assert swap(web, code, verifier).status_code == 400
    assert swap(web, code_of(yes(signed, question(signed))), "").status_code == 400
    assert sites.find(SITE) is None


def test_a_code_is_worth_nothing_after_remove(web, signed) -> None:
    sites.allow(SITE)
    code = code_of(yes(signed, question(signed)))
    sites.remove(SITE)
    assert learned_nothing(swap(web, code)) and sites.find(SITE) is None


@pytest.mark.parametrize("change", [
    {"redirect_uri": "https://evil.example/"}, {"redirect_uri": "https://recheck.example.evil.example/"}, {"redirect_uri": "https://recheck.example@evil.example/"},
    {"redirect_uri": "https://recheck.example:8443/"}, {"redirect_uri": "http://recheck.example/"}, {"redirect_uri": "//evil.example/"}, {"redirect_uri": "/start"},
    {"redirect_uri": "https://recheck.example\\@evil.example/"}, {"redirect_uri": f"{SITE}/#x"}, {"redirect_uri": "javascript:alert(1)//"}, {"redirect_uri": ""},
    {"client_id": "https://evil.example"}, {"client_id": "null"}, {"client_id": f"{SITE}/"}, {"client_id": "http://recheck.example"}, {"client_id": ""},
    {"code_challenge_method": "plain"}, {"code_challenge_method": ""}, {"code_challenge": "short"}, {"response_type": "token"}, {"state": ""},
])
def test_a_wrong_connect_request_asks_nothing(signed, change: dict) -> None:
    page = signed.get("/connect", params=query(**change))
    assert page.status_code == 400 and "data-ask" not in page.text and not sites._asks


def test_a_field_that_comes_two_times_is_refused(signed) -> None:
    page = signed.get("/connect", params=[*query().items(), ("client_id", "https://evil.example")])
    assert page.status_code == 400 and not sites._asks


def test_the_page_names_the_address_and_no_is_the_default(signed) -> None:
    page = signed.get("/connect", params=query(client_id="https://recheck.example.evil.example", redirect_uri="https://recheck.example.evil.example/"))
    assert '<h2 class="big mono" id="consent-origin">https://recheck.example.evil.example</h2>' in page.text
    buttons = re.findall(r"<button[^>]*id=\"consent-(no|yes)\"[^>]*>", page.text)
    assert buttons == ["no", "yes"] and re.search(r'id="consent-no" autofocus', page.text) and re.search(r'id="consent-yes" disabled', page.text)
    assert page.headers["x-frame-options"] == "DENY" and "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert page.headers["referrer-policy"] == "no-referrer" and page.headers["cross-origin-opener-policy"] == "same-origin"
    odd = signed.get("/connect", params=query(state="<script>alert(1)</script>", client_id="https://<b>.example"))
    assert "<script>alert" not in odd.text and "<b>" not in odd.text


def test_no_tells_the_website_nothing(web, signed) -> None:
    assert yes(signed, question(signed), answer=False) is None
    assert not sites._codes and not sites.listing() and learned_nothing(swap(web, "x"))


def test_only_our_page_can_say_yes_and_only_once(web, signed) -> None:
    ident = question(signed)
    assert web.post("/ui/api/sites/answer", json={"id": ident, "yes": True}, headers=PAGE).status_code == 401
    for more in ({"Origin": "http://127.0.0.1:3000", "Sec-Fetch-Site": "same-site"}, {"Origin": SITE, "Sec-Fetch-Site": "cross-site"}):
        assert signed.post("/ui/api/sites/answer", json={"id": ident, "yes": True}, headers=more).status_code == 403
    for wrong in ({"yes": True}, {"id": "x", "yes": True}):
        assert signed.post("/ui/api/sites/answer", json=wrong).status_code == 400
    assert not sites._codes and yes(signed, ident)
    assert signed.post("/ui/api/sites/answer", json={"id": ident, "yes": True}).status_code == 400


def test_the_page_opens_when_a_website_sends_the_browser_to_it(web, person) -> None:
    """The cookie is SameSite=Strict: the browser does not send it for a link of a website, so our page opens itself again."""
    opened = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}
    page = web.get("/connect", params=query(state="'\"><script>"), headers=opened)
    again = re.search(r'content="0;url=([^"]+)"', page.text)[1].replace("&amp;", "&")
    assert page.status_code == 200 and "<script>" not in page.text and again.startswith("/connect?") and "'" not in again
    assert parse_qs(urlsplit(again).query)["state"] == ["'\"><script>"] and "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert not sites._asks and web.get(again).status_code == 401      # nobody is signed in: no question
    del person.headers["Origin"]
    assert 'id="consent"' in person.get(again).text


def test_open_questions_do_not_fill_the_memory(signed) -> None:
    for _ in range(sites.MAX_OPEN + 5):
        question(signed)
    assert len(sites._asks) == sites.MAX_OPEN


def test_a_phone_cannot_allow_a_website(monkeypatch) -> None:
    assert not [path for _, path in remote.PHONE_MAY if "sites" in path or "connect" in path]


def test_with_sign_in_off_a_website_still_needs_a_grant(web, engine, monkeypatch) -> None:
    monkeypatch.setenv("APEX_AUTH", "off")
    assert learned_nothing(web.post(CHAT, content=json.dumps(ASK), headers={"Origin": "https://evil.example", "Content-Type": "text/plain"}))
    assert web.get("/connect", params=query()).status_code == 400
    assert web.post("/ui/api/sites/allow", json={"address": SITE}, headers=PAGE).status_code == 403 and not engine.seen


# --- settings, command line and the files for the browser -----------------------------------------------------------------------------


def test_settings_give_lists_and_remove(person, web) -> None:
    made = person.post("/ui/api/sites/allow", json={"address": "recheck.example/start"}).json()
    assert made["origin"] == SITE and made["url"] == "http://127.0.0.1:8088/v1" and web.get(MODELS, headers=site(made["key"])).status_code == 200
    listed = person.get("/ui/api/sites")
    assert [row["origin"] for row in listed.json()["sites"]] == [SITE] and made["key"] not in listed.text
    assert person.post("/ui/api/sites/allow", json={"address": "http://x.example"}).status_code == 400
    assert person.post("/ui/api/sites/remove", json={"address": SITE}).status_code == 200
    assert person.post("/ui/api/sites/remove", json={"address": SITE}).status_code == 400
    assert person.post("/ui/api/sites/other", json={}).status_code == 404
    page, script = person.get("/app/settings").text, (WEB / "sites.js").read_text("utf-8")
    wanted = {name for name in re.findall(r'(?:part|getElementById)\("([\w-]+)"\)', script) if not name.startswith("consent")}
    assert len(wanted) >= 8 and all(f'id="{name}"' in page for name in wanted) and "/ui/static/sites.js" in page


def test_the_command_line(capsys, web) -> None:
    def run(*words: str) -> tuple[int, str]:
        code = cli.main(["site", *words])
        said = capsys.readouterr()
        return code, said.out + said.err

    code, said = run("allow", "recheck.example", "--daily-tokens", "50")
    key = re.search(r"apex-site-\S+", said)[0]
    assert code == 0 and "http://127.0.0.1:8088/v1" in said and web.get(MODELS, headers=site(key)).status_code == 200
    code, said = run("list")
    assert code == 0 and SITE in said and "0 of 50" in said and key not in said
    assert run("remove", SITE)[0] == 0 and run("remove", SITE)[0] == 1 and run("allow", "http://recheck.example")[0] == 1
    assert run("allow", SITE, "--daily-tokens", "-1")[0] == 1
    assert "No website" in run("list")[1]


node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def in_node(program: str) -> str:
    module = (WEB / "apex-connect.js").as_uri()
    source = f"""
    import {{ webcrypto }} from "node:crypto";
    const kept = {{}}, went = [], asked = [];
    const set = (name, value) => Object.defineProperty(globalThis, name, {{ value, configurable: true, writable: true }});
    set("isSecureContext", true); set("top", globalThis); set("self", globalThis); if (!globalThis.crypto) set("crypto", webcrypto);
    set("sessionStorage", {{ getItem: (k) => kept[k] ?? null, setItem: (k, v) => {{ kept[k] = v; }}, removeItem: (k) => {{ delete kept[k]; }} }});
    set("location", {{ origin: "{SITE}", pathname: "/start", search: "?lang=en", hash: "", assign: (url) => went.push(url) }});
    set("history", {{ replaceState: (_a, _b, url) => went.push(url) }});
    let state = null;
    set("navigator", {{ permissions: {{ query: async ({{ name }}) => {{ if (!state || name !== "local-network-access") throw new TypeError("unknown name"); return {{ state }}; }} }} }});
    const {{ connect, finish, explain, permission }} = await import("{module}");
    {program}"""
    out = subprocess.run([shutil.which("node"), "--input-type=module", "-"], input=source, capture_output=True, text=True, encoding="utf-8", timeout=30, check=False)
    assert out.returncode == 0, out.stderr
    return out.stdout


@node
def test_the_browser_module_speaks_the_flow_of_apex(web, signed) -> None:
    """The real module makes the request, Apex answers it, and the module takes the key."""
    started = json.loads(in_node("await connect(); console.log(JSON.stringify({ url: went[0], pending: kept['apex-connect-pending'] }));"))
    url = urlsplit(started["url"])
    assert f"{url.scheme}://{url.netloc}{url.path}" == "http://127.0.0.1:8088/connect" and json.loads(started["pending"])["verifier"] not in started["url"]
    page = signed.get("/connect", params=parse_qs(url.query))
    back = urlsplit(yes(signed, re.search(r'data-ask="([^"]+)"', page.text)[1]))
    prepared = f"kept['apex-connect-pending'] = {json.dumps(started['pending'])}; location.search = {json.dumps('?' + back.query)};"
    sent = json.loads(in_node(prepared + """
    set("fetch", async (url, init) => { asked.push({ url, body: JSON.parse(init.body) }); return { ok: true, status: 200, json: async () => ({ access_token: "k", model: "apex-local" }) }; });
    const done = await finish(); console.log(JSON.stringify({ done, asked, went, left: Object.keys(kept) }));"""))
    assert sent["done"] == {"status": "connected", "baseUrl": "http://127.0.0.1:8088/v1", "key": "k", "model": "apex-local"}
    assert sent["went"] == ["/start?lang=en"] and sent["left"] == [] and sent["asked"][0]["url"] == f"http://127.0.0.1:8088{TOKEN}"
    body = sent["asked"][0]["body"]
    assert swap(web, body["code"], body["code_verifier"]).status_code == 200


@node
def test_the_browser_module_refuses_an_answer_that_is_not_for_it() -> None:
    said = in_node("""
    set("fetch", async () => { asked.push(1); throw new TypeError("Failed to fetch"); });
    const pending = { port: 8088, verifier: "v", state: "s", back: "/", started: Date.now() };
    const ask = async (search, change) => { kept["apex-connect-pending"] = JSON.stringify({ ...pending, ...change }); location.search = search; return (await finish())?.status || "none"; };
    console.log(await finish() === null, await ask("?code=c&state=other&iss=http://127.0.0.1:8088"), await ask("?code=c&state=s&iss=https://evil.example"),
      await ask("?code=c&state=s&iss=http://127.0.0.1:8088", { started: 0 }), await ask(""), asked.length);""")
    assert said.split() == ["true", "failed", "failed", "failed", "none", "0"]


@node
def test_a_failed_call_says_which_cause_it_has() -> None:
    said = in_node("""
    const failed = new TypeError("Failed to fetch");
    for (state of ["denied", "prompt", "granted", null]) console.log(await permission(), await explain(failed));
    set("navigator", {});
    console.log(await permission(), await explain(failed));
    console.log(await explain(new Error("HTTP 429")));""").splitlines()
    assert said[0].startswith("denied") and "Local network access" in said[0] and "does not answer" not in said[0]
    assert "choose Allow" in said[1] and all("Open Apex on this computer" in line for line in said[1:5]) and "choose Allow" not in said[2]
    assert said[3].startswith("unknown") and said[4].startswith("unknown") and said[5] == "HTTP 429"
    assert not any("Failed to fetch" in line for line in said)


@node
def test_yes_works_only_after_a_moment() -> None:
    from tests.test_shell import run_page

    said = run_page(["control.js", "app.js", "sites.js"], """
      const asked = []; location.assign = (url) => asked.push(url);
      server((url, body) => (url.endsWith("/answer") ? (asked.push(body.yes), { body: { ok: true, location: body.yes ? "https://recheck.example/?code=c" : null } }) : { body: {} }));
      byid("consent").dataset.ask = "a"; initConsent();
      console.log(byid("consent-yes").disabled); await tick(); console.log(byid("consent-yes").disabled);
      window.fire("focus"); console.log(byid("consent-yes").disabled); await tick();
      await byid("consent-yes").fire("click"); await flush(); console.log(asked.join("|"));
    """)
    assert said == ["true", "false", "true", "true|https://recheck.example/?code=c"]


def test_the_module_is_free_to_copy_and_has_no_other_address() -> None:
    text = (WEB / "apex-connect.js").read_text("utf-8")
    assert text.startswith("// SPDX-License-Identifier: Apache-2.0") and "import " not in re.sub(r"(?m)^//.*$", "", text)
    assert set(re.findall(r"https?://[\w.]+", text)) == {"http://127.0.0.1"} and "console." not in text


def test_the_lock_is_not_held_by_a_thread() -> None:
    """Settings, the command line and an answer change the files at the same time."""
    sites.allow(SITE)
    threads = [threading.Thread(target=sites.charge, args=(SITE, 1)) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert sites.used(SITE)["tokens"] == 20


# --- a real server, and a real browser with APEX_TEST_BROWSER=1 -----------------------------------------------------------------------


@pytest.fixture
def served(engine):
    """Apex on a free port of this computer, with the engine that stands in."""
    import uvicorn

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(gateway.app, lifespan="off", log_config=None, access_log=False))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    for _ in range(500):
        if server.started:
            break
        time.sleep(0.01)
    yield sock.getsockname()[1]
    server.should_exit = server.force_exit = True
    thread.join(10)


def test_over_a_real_connection(served, engine) -> None:
    _, key = sites.allow(SITE)
    with httpx.Client(base_url=f"http://127.0.0.1:{served}", trust_env=False) as real:
        asked = real.options(CHAT, headers={"Origin": SITE, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization"})
        assert asked.status_code == 204 and asked.headers["access-control-allow-origin"] == SITE
        with real.stream("POST", CHAT, json={**ASK, "stream": True}, headers=site(key)) as reply:
            assert reply.status_code == 200 and "[DONE]" in "".join(reply.iter_text())
        assert real.post(CHAT, json=ASK, headers=site(key)).json()["choices"]
        assert learned_nothing(real.get(MODELS, headers=site(key, "https://evil.example"))) and sites.used(SITE)["tokens"] == 14


SITE_PAGE = """<!doctype html><meta charset="utf-8"><title>Site</title><button id="go">Use my own computer</button><pre id="out"></pre>
<script type="module">
import { connect, finish, explain, permission } from "/apex-connect.js";
const port = PORT, out = document.getElementById("out");
document.getElementById("go").onclick = () => connect({ port });
window.explained = (error) => explain(error, { port });
const done = await finish();
if (done?.status === "connected") {
  const headers = { Authorization: "Bearer " + done.key, "Content-Type": "application/json" };
  const models = await (await fetch(done.baseUrl + "/models", { headers })).json();
  const reply = await fetch(done.baseUrl + "/chat/completions", { method: "POST", headers, body: JSON.stringify({ model: done.model, stream: true, messages: [{ role: "user", content: "x" }] }) });
  out.textContent = JSON.stringify({ models: models.data.map((m) => m.id), text: await reply.text(), key: done.key, where: location.href });
} else out.textContent = "ready " + (done ? done.message : "nothing") + " " + await permission();
</script>"""
PROBE = """async ({ port, key }) => {
  const seen = {}, base = `http://127.0.0.1:${port}`, closed = "http://127.0.0.1:9";
  const ask = async (name, url, init) => { try { const r = await fetch(url, init); seen[name] = "answer " + r.type; } catch (e) { seen[name] = String(e); } };
  await ask("nobody", closed + "/health", { mode: "no-cors" });
  await ask("health", base + "/health", { mode: "no-cors" });
  await ask("static", base + "/ui/static/theme.js", { mode: "no-cors" });
  await ask("models", base + "/v1/models", { headers: { Authorization: "Bearer " + key } });
  await ask("chat", base + "/v1/chat/completions", { method: "POST", mode: "no-cors", body: "{}" });
  seen.script = await new Promise((done) => { const s = document.createElement("script"); s.onload = () => done("loaded"); s.onerror = () => done("error"); s.src = base + "/ui/static/theme.js"; document.head.append(s); });
  return seen;
}"""


@pytest.fixture
def web_sites(served, home: Path):
    """https://recheck.example and https://evil.example for the browser: one TLS server on this computer."""
    cert, key, _ = remote.certificate("192.168.1.5")
    pages = {"/apex-connect.js": ("text/javascript", (WEB / "apex-connect.js").read_bytes())}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            kind, body = pages.get(self.path, ("text/html", SITE_PAGE.replace("PORT", str(served)).encode()))
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()


@pytest.mark.skipif(not real_browser(), reason="set APEX_TEST_BROWSER=1 to start a real browser")
def test_the_flow_in_a_real_browser(served, web_sites, tmp_path: Path) -> None:
    from playwright.sync_api import Error, sync_playwright

    with sync_playwright() as play:
        rules = f"--host-resolver-rules=MAP recheck.example 127.0.0.1:{web_sites}, MAP evil.example 127.0.0.1:{web_sites}"
        for channel in (None, "chrome", "msedge"):
            try:
                browser = play.chromium.launch(headless=True, args=[rules], **({"channel": channel} if channel else {}))
                break
            except Error:
                browser = None
        assert browser, "no browser starts"
        context = browser.new_context(ignore_https_errors=True, viewport={"width": 1200, "height": 800})
        page = context.new_page()
        page.goto(f"http://127.0.0.1:{served}/login?code={auth.new_code(served)}")
        # the website opens the question of Apex, and the cookie is there although the way in was a website
        page.goto(f"{SITE}/start?lang=en")
        page.click("#go")
        page.wait_for_selector("#consent-origin")
        assert page.inner_text("#consent-origin") == SITE and page.evaluate("document.activeElement.id") == "consent-no"
        assert page.is_disabled("#consent-yes")
        page.screenshot(path=tmp_path / "consent.png")
        # Enter is No: the page stays, and the website gets nothing
        page.keyboard.press("Enter")
        page.wait_for_function("document.getElementById('consent-status').textContent.startsWith('Not allowed')")
        assert page.url.startswith(f"http://127.0.0.1:{served}/connect") and not sites.listing()
        # the second time the person says yes
        page.goto(f"{SITE}/start?lang=en")
        page.click("#go")
        page.wait_for_selector("#consent-yes:enabled")
        page.click("#consent-yes")
        page.wait_for_function("document.getElementById('out')?.textContent.startsWith('{')")
        got = json.loads(page.inner_text("#out"))
        assert got["models"] == [sites.MODEL] and "[DONE]" in got["text"] and got["where"] == f"{SITE}/start?lang=en"
        # another website, with the stolen key, sees the same as on a computer without Apex
        page.goto("https://evil.example/")
        page.wait_for_function("document.getElementById('out')?.textContent.startsWith('ready')")
        seen = page.evaluate(PROBE, {"port": served, "key": got["key"]})
        assert seen["nobody"].startswith("TypeError") and {seen[n] for n in ("health", "static", "models", "chat")} == {seen["nobody"]} and seen["script"] == "error", seen
        page.evaluate("(url) => { const f = document.createElement('iframe'); f.src = url; document.body.append(f); }", f"http://127.0.0.1:{served}/connect?client_id=x")
        page.wait_for_timeout(500)
        assert all(not frame.query_selector("#consent") for frame in page.frames[1:])
        page.goto(f"http://127.0.0.1:{served}/app/settings")
        page.wait_for_selector("#site-list li")
        page.locator("#sites").scroll_into_view_if_needed()
        page.screenshot(path=tmp_path / "settings.png")
        assert SITE in page.inner_text("#site-list")
        page.click("#site-list button")
        page.wait_for_timeout(500)
        page.click("#site-list button")
        page.wait_for_selector("#site-none:not([hidden])")
        assert not sites.listing()
        browser.close()


# --- found by the security review (25 Dec 2026) ---------------------------------------------------------------------------------


def test_a_request_with_tools_is_read_from_the_start(web, engine) -> None:
    """The template puts the tools before the first line of the website, so a reused prompt would show which tools the person has."""
    _, key = sites.allow(SITE)
    tools = [{"type": "function", "function": {"name": "guess", "parameters": {}}}]
    assert web.post(CHAT, json={**ASK, "tools": tools}, headers=site(key)).status_code == 200
    assert web.post(CHAT, json=ASK, headers=site(key)).status_code == 200
    assert engine.seen[0]["body"]["cache_prompt"] is False and "cache_prompt" not in engine.seen[1]["body"]


def test_a_cut_off_tool_call_still_counts(web, monkeypatch) -> None:
    bad = [{"id": "1", "type": "function", "function": {"name": "f", "arguments": '{"a": "unterminated'}}]

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": None, "tool_calls": bad}}],
                                         "usage": {"prompt_tokens": 5, "completion_tokens": 100}})

    real = httpx.AsyncClient
    monkeypatch.setattr(gateway, "BACKEND_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **options: real(transport=httpx.MockTransport(answer), headers=options.get("headers")))
    _, key = sites.allow(SITE, daily=100, answer=100)
    body = {**ASK, "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]}
    reply = web.post(CHAT, json=body, headers=site(key))
    assert reply.status_code >= 500 and "could not read" in reply.text      # not "no model runs": the model did answer
    assert sites.used(SITE)["tokens"] == 100


@pytest.mark.parametrize("how", ["new main key", "new site key"])
def test_a_new_key_ends_an_answer_on_its_way(engine, how: str) -> None:
    async def go() -> None:
        _, key = sites.allow(SITE)
        free = asyncio.Event()
        engine.pause = free.wait
        first = Call(site(key), {**ASK, "stream": True})
        await until(lambda: engine.seen)
        auth.rotate() if how == "new main key" else sites.allow(SITE)
        free.set()
        await asyncio.wait_for(first.task, 5)
        assert not first.text and not sites._running

    asyncio.run(go())


def test_a_page_with_the_same_origin_is_not_a_website(web) -> None:
    """A browser says so itself, also when a proxy changed the Host header. Such a request goes to the sign-in check."""
    reply = web.get("/v1/models", headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"})
    assert reply.status_code != 403 or reply.content
