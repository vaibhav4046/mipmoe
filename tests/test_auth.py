"""Sign-in: the token file, the check in front of every route, one-use links, cookies, and where our clients send the token."""
from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from apex_harness import auth, cli, connectors
from apex_harness.server import app as gateway

ORIGIN = {"Origin": "http://127.0.0.1:8088"}


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("APEX_HOME", str(tmp_path))
    monkeypatch.delenv("APEX_AUTH")
    monkeypatch.delenv("APEX_API_KEY", raising=False)
    auth._sessions.clear()
    for seen in auth._failures.values():
        seen.clear()
    return tmp_path


@pytest.fixture
def client() -> TestClient:
    return TestClient(gateway.app, base_url="http://127.0.0.1:8088", follow_redirects=False)


def bearer(key: str | None = None) -> dict:
    return {"Authorization": f"Bearer {key or auth.token()}"}


def sign_in(client: TestClient) -> str:
    reply = client.get("/login", params={"code": auth.new_code()})
    assert reply.status_code == 303
    return reply.headers["set-cookie"]


# --- the token file --------------------------------------------------------------------------------------------------


def test_the_token_is_made_once_and_is_long_and_random(home: Path) -> None:
    first = auth.token()
    assert auth.TOKEN_RE.fullmatch(first) and auth.token() == first
    assert (home / ".apex" / "auth" / "token").read_bytes() == first.encode()     # no newline: tools read the file as it is


def test_only_the_owner_can_read_the_token(home: Path) -> None:
    auth.token()
    if os.name == "nt":
        listing = subprocess.run(["icacls", str(auth.token_path())], capture_output=True, text=True, check=True).stdout
        entries = re.findall(r"([^\s\\]+):(?:\([A-Z,]+\))+", listing)
        assert [e.lower() for e in entries] == [os.environ["USERNAME"].lower()], listing
    else:
        assert auth.token_path().stat().st_mode & 0o777 == 0o600 and auth.folder().stat().st_mode & 0o777 == 0o700


@pytest.mark.skipif(os.name != "nt", reason="Windows access lists")
def test_entries_set_on_the_folder_itself_are_removed_too(tmp_path: Path) -> None:
    """Some machines set SYSTEM, Administrators and OWNER RIGHTS directly on a new folder, not by inheritance."""
    folder = tmp_path / "private"
    folder.mkdir()
    for sid in ("*S-1-5-18", "*S-1-5-32-544", "*S-1-3-4"):
        subprocess.run(["icacls", str(folder), "/grant", f"{sid}:(OI)(CI)F"], capture_output=True, check=True)
    auth._restrict(folder)
    (folder / "f").write_text("x", "utf-8")
    listing = subprocess.run(["icacls", str(folder / "f")], capture_output=True, text=True, check=True).stdout
    assert [e.lower() for e in re.findall(r"([^\s\\]+):(?:\([A-Z,]+\))+", listing)] == [os.environ["USERNAME"].lower()], listing


@pytest.mark.skipif(os.name != "nt", reason="pretends to be Windows, which a Linux Python cannot")
def test_an_acl_that_cannot_be_set_does_not_stop_the_server(monkeypatch, caplog) -> None:
    monkeypatch.setattr(auth.os, "name", "nt")
    monkeypatch.setenv("USERNAME", "someone")
    monkeypatch.setattr(auth.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no icacls")))
    auth._restrict(Path("x"))
    assert "could not limit access" in caplog.text


def test_servers_that_start_together_agree_on_one_token() -> None:
    with ThreadPoolExecutor(8) as pool:
        assert len(set(pool.map(lambda _: auth.token(), range(16)))) == 1
    assert not list(auth.folder().glob("*.tmp"))


@pytest.mark.skipif(os.name != "nt", reason="only Windows locks a file that another process puts in place")
def test_a_token_file_that_is_locked_for_a_moment_is_read(monkeypatch) -> None:
    made, real, tries = auth.token(), Path.read_text, []

    def locked_twice(self, *args, **kwargs):
        tries.append(1)
        if len(tries) < 3:
            raise PermissionError(13, "Permission denied")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", locked_twice)
    assert auth.token() == made and len(tries) == 3


@pytest.mark.parametrize("content", ["", "short", "apex-local"])
def test_a_damaged_token_file_is_an_error_and_never_a_weak_key(client, content: str) -> None:
    auth.token()
    auth.token_path().write_text(content)
    with pytest.raises(auth.AuthError, match="auth rotate"):
        auth.token()
    with pytest.raises(auth.AuthError):
        client.get("/v1/models", headers=bearer(content or "x"))


# --- the check in front of every route ----------------------------------------------------------------------------------


@pytest.mark.parametrize(("method", "path"), [
    ("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("POST", "/v1/messages"), ("POST", "/v1/responses"), ("POST", "/api/chat"),
    ("GET", "/api/tags"), ("GET", "/metrics/tokenomics"), ("GET", "/metrics/middleware"), ("GET", "/openapi.json"), ("GET", "/docs"),
    ("GET", "/ui/"), ("GET", "/ui/api/telemetry"), ("GET", "/ui/api/swarm"), ("POST", "/ui/api/swarm/start"),
    ("POST", "/ui/api/apps/opencode/connect"), ("POST", "/health"), ("GET", "/ui/static/../api/swarm"), ("GET", "/nothing"),
    ("OPTIONS", "/v1/models"),
])
def test_every_route_needs_a_key(client, method: str, path: str) -> None:
    reply = client.request(method, path)
    assert reply.status_code == 401
    assert reply.json()["error"]["type"] == "authentication_error"
    assert reply.headers["www-authenticate"] == auth.REALM and "access-control-allow-origin" not in reply.headers


def test_every_registered_route_is_closed(client) -> None:
    """A route that somebody adds later is covered too."""
    open_routes, checked = set(), 0
    for full, route in _routes(gateway.app.routes):
        for method in getattr(route, "methods", None) or []:
            path = re.sub(r"\{[^}]+\}", "1", full)
            checked += 1
            if client.request(method, path).status_code != 401:
                open_routes.add((method, full))
    assert checked >= 35        # a change in how routes are listed must not shrink what is checked
    assert open_routes == {("GET", "/health"), ("GET", "/ui/static/{name}")}


def _routes(routes, prefix: str = ""):
    """Every route with its full path. FastAPI 0.13x and later keeps the routes of an included router nested."""
    for route in routes:
        if inner := getattr(route, "original_router", None):
            yield from _routes(inner.routes, prefix + (getattr(route.include_context, "prefix", "") or ""))
        elif hasattr(route, "path"):
            yield prefix + route.path, route


def test_health_and_static_files_stay_open(client) -> None:
    assert client.get("/health").status_code == 200
    assert client.get("/ui/static/control.css").status_code == 200


@pytest.mark.parametrize("header", ["Authorization", "authorization", "x-api-key"])
def test_the_right_key_opens_the_api(client, header: str) -> None:
    value = auth.token() if header == "x-api-key" else f"bearer {auth.token()}"
    assert client.get("/v1/models", headers={header: value}).status_code == 200


@pytest.mark.parametrize("value", ["", "Bearer", "Bearer ", "Bearer apex-local", "Basic abc", "Bearer \u00e9".encode("latin-1")])
def test_a_wrong_key_does_not(client, value) -> None:
    assert client.get("/v1/models", headers={"Authorization": value}).status_code == 401


def test_a_part_of_the_token_or_the_token_in_the_url_does_not(client) -> None:
    key = auth.token()
    assert client.get("/v1/models", headers=bearer(key[:-1])).status_code == 401
    assert client.get("/v1/models", params={"api_key": key, "token": key}).status_code == 401


def test_a_rotated_token_and_its_sessions_and_links_stop_at_once(client) -> None:
    old, link = auth.token(), auth.new_code()
    sign_in(client)
    assert client.get("/ui/api/models").status_code == 200
    new = auth.rotate()
    assert new != old
    assert client.get("/v1/models", headers=bearer(old)).status_code == 401
    assert client.get("/ui/api/models").status_code == 401
    assert client.get("/login", params={"code": link}).status_code == 401
    assert client.get("/v1/models", headers=bearer(new)).status_code == 200


def test_the_host_check_comes_first_and_nothing_reads_the_body_before_sign_in(client) -> None:
    assert client.get("/v1/models", headers={**bearer(), "Host": "evil.example"}).status_code == 400
    names = [m.cls.__name__ for m in gateway.app.user_middleware]
    assert names[:2] == ["TrustedHostMiddleware", "AuthMiddleware"] and "GovernanceMiddleware" in names[2:]

    async def call() -> int:
        sent = []

        async def receive():
            raise AssertionError("the body was read")

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "POST", "path": "/v1/messages", "scheme": "http", "query_string": b"", "headers": [(b"host", b"127.0.0.1")],
                 "server": ("127.0.0.1", 8081), "client": ("127.0.0.1", 5), "root_path": ""}
        await gateway.app(scope, receive, send)
        return sent[0]["status"]

    assert asyncio.run(call()) == 401


def test_wrong_keys_are_limited_but_the_right_one_still_works(client) -> None:
    codes = [client.get("/v1/models", headers=bearer("wrong")).status_code for _ in range(12)]
    assert codes == [401] * 10 + [429] * 2
    assert client.get("/v1/models", headers=bearer()).status_code == 200
    assert client.get("/v1/models").status_code == 401      # no key is not an attempt


def test_the_limit_ends(client, monkeypatch) -> None:
    for _ in range(11):
        client.get("/v1/models", headers=bearer("wrong"))
    now = time.monotonic()
    monkeypatch.setattr(auth.time, "monotonic", lambda: now + auth.FAILURE_WINDOW_S + 1)
    assert client.get("/v1/models", headers=bearer("wrong")).status_code == 401


def test_a_websocket_without_a_key_is_closed() -> None:
    async def call(headers: list) -> list:
        sent = []

        async def send(message):
            sent.append(message)

        async def inner(_scope, _receive, send):
            await send({"type": "websocket.accept"})

        await auth.AuthMiddleware(inner)({"type": "websocket", "path": "/ws", "scheme": "ws", "headers": headers, "server": ("127.0.0.1", 8088)}, None, send)
        return [m["type"] for m in sent]

    assert asyncio.run(call([])) == ["websocket.close"]
    cookie = f"apex_session_8088={auth.new_session()}".encode()
    assert asyncio.run(call([(b"cookie", cookie), (b"host", b"127.0.0.1:8088"), (b"origin", b"http://evil.example")])) == ["websocket.close"]
    assert asyncio.run(call([(b"cookie", cookie), (b"host", b"127.0.0.1:8088"), (b"origin", b"http://127.0.0.1:8088")])) == ["websocket.accept"]


@pytest.mark.parametrize(("value", "on"), [("off", False), ("OFF", False), ("0", True), ("false", True), ("offf", True), ("", True)])
def test_only_the_word_off_turns_sign_in_off(client, monkeypatch, value: str, on: bool) -> None:
    monkeypatch.setenv("APEX_AUTH", value)
    assert client.get("/v1/models").status_code == (401 if on else 200)


def test_sign_in_off_gives_a_warning_at_the_start(monkeypatch, caplog) -> None:
    monkeypatch.setenv("APEX_AUTH", "off")
    auth.AuthMiddleware(None)
    assert "sign-in is off" in caplog.text


# --- browser: link, cookie, origin ---------------------------------------------------------------------------------------


def test_a_browser_without_a_session_gets_a_page_with_the_command(client) -> None:
    reply = client.get("/ui/", headers={"Accept": "text/html,*/*"})
    assert reply.status_code == 401 and reply.headers["content-type"].startswith("text/html")
    assert auth.LINK_COMMAND in reply.text and auth.token() not in reply.text
    other = TestClient(gateway.app, base_url="http://127.0.0.1:9999").get("/ui/", headers={"Accept": "text/html"})
    assert f"{auth.LINK_COMMAND} --port 9999" in other.text and "--port" not in reply.text
    assert "frame-ancestors 'none'" in reply.headers["content-security-policy"]


def test_the_link_becomes_a_strict_cookie_and_leaves_the_address_bar(client) -> None:
    code = auth.new_code()
    reply = client.get("/login", params={"code": code})
    assert reply.status_code == 303 and reply.headers["location"] == "/app" and reply.headers["cache-control"] == "no-store"
    cookie = reply.headers["set-cookie"]
    assert cookie.startswith("apex_session_8088=") and "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Max-Age=43200" in cookie
    assert auth.token() not in cookie and code not in cookie
    assert client.get("/ui/").status_code == 200


def test_a_link_works_once(client) -> None:
    code = auth.new_code()
    assert client.get("/login", params={"code": code}).status_code == 303
    client.cookies.clear()
    again = client.get("/login", params={"code": code})
    assert again.status_code == 401 and "set-cookie" not in again.headers


def test_a_link_works_once_also_when_many_ask_at_the_same_moment() -> None:
    code = auth.new_code()
    with ThreadPoolExecutor(16) as pool:
        assert sum(pool.map(lambda _: auth.use_code(code), range(64))) == 1


def test_a_link_ends_after_five_minutes(client, monkeypatch) -> None:
    code, now = auth.new_code(), time.time()
    monkeypatch.setattr(auth.time, "time", lambda: now + 301)
    assert client.get("/login", params={"code": code}).status_code == 401


def test_the_code_is_not_saved_and_not_in_the_access_log(client) -> None:
    code = auth.new_code()
    assert not any(code in p.name or code in p.read_text() for p in auth.folder().iterdir())
    scope = {"type": "http", "method": "GET", "path": "/login", "scheme": "http", "query_string": f"code={code}".encode(), "headers": [], "server": ("127.0.0.1", 1)}

    async def send(_message):
        assert scope["query_string"] == b""     # uvicorn logs the request when the reply starts

    asyncio.run(auth.AuthMiddleware(None)(scope, None, send))


@pytest.mark.parametrize("code", ["", "../token", "..\\token", "x" * 5000, "\x00"])
def test_a_wrong_code_does_not_sign_in(client, code: str) -> None:
    assert client.get("/login", params={"code": code}).status_code == 401


def test_wrong_links_are_limited_and_do_not_lock_out_the_api(client) -> None:
    codes = [client.get("/login", params={"code": "wrong"}).status_code for _ in range(11)]
    assert codes[-1] == 429
    assert client.get("/v1/models", headers=bearer()).status_code == 200
    assert client.get("/login", params={"code": auth.new_code()}).status_code == 303


@pytest.mark.parametrize(("headers", "status"), [
    (ORIGIN, 409),                                                              # reaches the route: "no team has run yet"
    ({}, 403), ({"Origin": "null"}, 403), ({"Origin": "https://evil.example"}, 403),
    ({"Origin": "http://127.0.0.1:3000"}, 403),                                 # another program on this computer: the same site for a browser
    ({"Origin": "http://localhost:8088"}, 403), ({"Origin": "http://127.0.0.1:8088.evil.example"}, 403),
])
def test_a_cookie_counts_only_from_our_own_page(client, headers: dict, status: int) -> None:
    sign_in(client)
    site = {"Sec-Fetch-Site": "same-origin"} if headers == ORIGIN else {"Sec-Fetch-Site": "same-site"}
    assert client.post("/ui/api/swarm/stop", json={}, headers={**headers, **site}).status_code == status


def test_another_page_cannot_read_or_frame_the_ui_with_the_cookie(client) -> None:
    sign_in(client)
    get = lambda **h: client.get("/ui/", headers={k.replace("_", "-"): v for k, v in h.items()}).status_code  # noqa: E731
    assert get(sec_fetch_site="none", sec_fetch_mode="navigate", sec_fetch_dest="document") == 200
    assert get(sec_fetch_site="same-site", sec_fetch_mode="navigate", sec_fetch_dest="document") == 200     # a link to the UI
    assert get(sec_fetch_site="same-site", sec_fetch_mode="navigate", sec_fetch_dest="iframe") == 403
    assert get(sec_fetch_site="same-site", sec_fetch_mode="cors", sec_fetch_dest="empty") == 403


def test_a_session_ends_and_a_made_up_or_foreign_cookie_is_nothing(client, monkeypatch) -> None:
    cookie = sign_in(client).split(";")[0].partition("=")[2]
    client.cookies.clear()
    ask = lambda name, value: client.get("/ui/api/models", headers={"Cookie": f"other=1; {name}={value}"}).status_code  # noqa: E731
    assert ask("apex_session_8088", cookie) == 200
    assert ask("apex_session_8081", cookie) == 401 and ask("apex_session_8088", "made-up") == 401
    now = time.monotonic()
    monkeypatch.setattr(auth.time, "monotonic", lambda: now + auth.SESSION_TTL_S + 1)
    assert ask("apex_session_8088", cookie) == 401


# --- our clients: the token stays on this computer ----------------------------------------------------------------------


LOCAL = ["http://127.0.0.1:8080", "http://127.0.0.9/v1", "http://localhost:8081/v1", "http://[::1]:8080", "http://LOCALHOST"]
FOREIGN = [
    "https://api.example.com/v1", "http://192.168.1.4:8081", "http://0.0.0.0:8080", "http://127.0.0.1@evil.example/", "http://127.0.0.1:80@evil.example",
    "http://127.0.0.1.evil.example", "http://evil.example/#@127.0.0.1", "http://evil.example\\@127.0.0.1", "http://localhost.evil.example", "http://127.1",
    "http://evil.example?http://127.0.0.1", "ftp://127.0.0.1", "127.0.0.1:8080", "http://127.0.0.1:99999999", "http://[::1", "", "http://127.0.0.1\n.evil.example",
]


@pytest.mark.parametrize("url", LOCAL)
def test_a_local_address_gets_the_token_and_no_proxy(url: str) -> None:
    auth.token()
    assert auth.client_options(url) == {"headers": bearer(), "trust_env": False}


@pytest.mark.parametrize("url", FOREIGN)
def test_no_other_host_gets_it(url: str, monkeypatch) -> None:
    auth.token()
    assert auth.client_options(url) == {} and auth.chat_options(url) == {}
    monkeypatch.setenv("APEX_API_KEY", auth.token())      # exported for a tool
    assert auth.chat_options(url) == {}


def test_a_key_that_the_user_set_goes_to_the_users_endpoint(monkeypatch) -> None:
    auth.token()
    monkeypatch.setenv("APEX_API_KEY", "sk-mine")
    assert auth.chat_options("https://api.example.com/v1")["headers"] == bearer("sk-mine")
    assert auth.chat_options("http://127.0.0.1:9000/v1")["headers"] == bearer("sk-mine")
    monkeypatch.setenv("APEX_API_KEY", auth.TOKEN_PREFIX + "o" * 43)      # an old token, from before `auth rotate`
    assert auth.chat_options("http://127.0.0.1:8081/v1")["headers"] == bearer()


class Recorder(BaseHTTPRequestHandler):
    seen: list = []

    def _reply(self) -> None:
        self.rfile.read(int(self.headers.get("content-length") or 0))
        self.seen.append((self.path, self.headers.get("Authorization")))
        data = json.dumps({"total_slots": 1, "default_generation_settings": {"n_ctx": 4096}, "usage": {"completion_tokens": 1},
                           "choices": [{"message": {"content": "ready"}, "finish_reason": "stop"}]} if self.path != "/slots" else []).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _reply

    def log_message(self, *_args) -> None:
        pass


@pytest.fixture
def engine():
    Recorder.seen = []
    server = HTTPServer(("127.0.0.1", 0), Recorder)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_our_clients_send_the_token_to_the_engine(engine: str, monkeypatch, client) -> None:
    from apex_harness.agent.client import HttpChatClient, ask
    from apex_harness.context_pager.slots import backend_context_tokens
    from apex_harness.daemon import shrink_idle_slots
    from apex_harness.swarm.cli import run_swarm
    from apex_harness.workflows.adapters import _urllib_http

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")      # a proxy must not see the token
    monkeypatch.delenv("NO_PROXY", raising=False)
    auth.token()
    assert asyncio.run(ask(HttpChatClient(f"{engine}/v1"), [{"role": "user", "content": "x"}])) == "ready"
    assert backend_context_tokens(engine) == 4096
    assert shrink_idle_slots(engine) == 0
    assert run_swarm(["a"], engine)["aggregate"]["n"] == 1
    _urllib_http("GET", f"{engine}/lora-adapters", None)
    monkeypatch.setattr(gateway, "BACKEND_URL", engine)
    assert client.post("/v1/chat/completions", json={"messages": []}, headers=bearer()).status_code == 200
    assert client.get("/api/ps", headers=bearer()).status_code == 200
    assert {path for path, _ in Recorder.seen} >= {"/v1/chat/completions", "/props", "/slots", "/lora-adapters", "/v1/models"}
    assert {key for _, key in Recorder.seen} == {f"Bearer {auth.token()}"}


def test_the_gateway_does_not_pass_the_token_to_a_remote_engine(monkeypatch, client) -> None:
    seen = []
    real = httpx.AsyncClient

    def fake(**options):
        seen.append(options)
        return real(transport=httpx.MockTransport(lambda r: seen.append(r.headers) or httpx.Response(200, json={"choices": []})), **options)

    monkeypatch.setattr(gateway, "BACKEND_URL", "https://engine.example")
    monkeypatch.setattr(gateway.httpx, "AsyncClient", fake)
    client.post("/v1/chat/completions", json={"messages": []}, headers=bearer())
    assert len(seen) == 2 and "headers" not in seen[0] and "authorization" not in seen[1]


def test_an_engine_with_an_old_token_gives_a_clear_error(monkeypatch, client) -> None:
    real = httpx.AsyncClient
    monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **o: real(transport=httpx.MockTransport(lambda r: httpx.Response(401, json={})), **o))
    reply = client.post("/v1/chat/completions", json={"messages": []}, headers=bearer())
    assert reply.status_code == 503 and "stop the engine and start it again" in reply.json()["error"]["message"]


def test_the_browser_tool_still_recognises_apex(client) -> None:
    from apex_harness.browser.tool import serves_apex

    status = {"with": httpx.Response(401, headers={"www-authenticate": auth.REALM}), "other": httpx.Response(401, json={})}
    assert serves_apex("http://127.0.0.1:8088", httpx.MockTransport(lambda r: status["with"])) is True
    assert serves_apex("http://127.0.0.1:8088", httpx.MockTransport(lambda r: status["other"])) is False
    assert client.get("/openapi.json").headers["www-authenticate"] == auth.REALM


# --- the engine's key ------------------------------------------------------------------------------------------------


def test_serve_gives_the_engine_the_key_file_and_shows_no_key(monkeypatch, tmp_path: Path, capsys) -> None:
    binary = tmp_path / "llama-server.exe"
    binary.write_bytes(b"")
    monkeypatch.setenv("APEX_LLAMA_BIN", str(binary))
    auth.token()    # its folder is locked with icacls, which needs the real Popen
    started = {}
    monkeypatch.setattr(cli.subprocess, "Popen", lambda argv, env, **_: started.update(argv=argv, env=env) or type("P", (), {"pid": 1})())
    assert cli.main(["serve", "--backend", "llama", "--ctx", "4096", "--run"]) == 0
    assert Path(started["env"]["LLAMA_ARG_API_KEY_FILE"]) == auth.token_path()
    out = capsys.readouterr()
    assert auth.token() not in " ".join(started["argv"]) + out.out + out.err


def test_a_preset_carries_the_key_too_so_the_team_gets_it(monkeypatch) -> None:
    from apex_harness.backends.base import LaunchCommand
    from apex_harness.daemon import profiles

    assert "LLAMA_ARG_API_KEY_FILE" in cli._apply_profile(LaunchCommand(["x"]), profiles.get("fast")).env
    monkeypatch.setenv("APEX_AUTH", "off")
    assert "LLAMA_ARG_API_KEY_FILE" not in cli._apply_profile(LaunchCommand(["x"]), profiles.get("fast")).env


@pytest.mark.skipif(os.name != "nt", reason="only the Windows engine cannot open such a path")
def test_a_path_that_the_engine_cannot_open_uses_the_other_variable(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("APEX_HOME", str(tmp_path / "\u0928\u093e\u092e"))
    assert auth.engine_env() == {"LLAMA_API_KEY": auth.token()}


# --- connect -----------------------------------------------------------------------------------------------------------


KEYED = [("claude", "base-url", ".claude/settings.json"), ("openclaw", "provider", ".openclaw/openclaw.json"), ("pi", "provider", ".pi/agent/models.json"),
         ("openai", "env-file", ".config/apex/openai-ide.env")]


@pytest.mark.parametrize(("app", "mode", "file"), KEYED)
def test_connect_writes_the_token_and_shows_it_nowhere(home: Path, app: str, mode: str, file: str) -> None:
    result = connectors.connect_app(app, mode, home)
    assert auth.token() in (home / file).read_text()
    assert auth.token() not in json.dumps(result) + json.dumps(connectors.connect_app(app, mode, home, dry_run=True))
    assert connectors.status_app(app, mode, home)["connected"] is True
    if os.name != "nt":
        assert (home / file).stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(("app", "mode", "file"), KEYED)
def test_connect_again_after_rotate_and_disconnect_with_an_old_token(home: Path, app: str, mode: str, file: str) -> None:
    connectors.connect_app(app, mode, home)
    old = auth.token()
    new = auth.rotate()
    assert connectors.status_app(app, mode, home)["connected"] is False
    connectors.connect_app(app, mode, home)
    text = (home / file).read_text()
    assert new in text and old not in text
    auth.rotate()
    connectors.disconnect_app(app, mode, home)
    assert not (home / file).exists() or "apex" not in (home / file).read_text()


def test_the_placeholder_from_an_older_version_is_replaced(home: Path, monkeypatch) -> None:
    monkeypatch.setenv("APEX_AUTH", "off")
    connectors.connect_app("claude", "base-url", home)
    monkeypatch.delenv("APEX_AUTH")
    connectors.connect_app("claude", "base-url", home)
    assert json.loads((home / ".claude/settings.json").read_text())["env"]["ANTHROPIC_AUTH_TOKEN"] == auth.token()


def test_a_real_credential_of_the_user_is_never_overwritten(home: Path) -> None:
    path = home / ".claude" / "settings.json"
    path.parent.mkdir()
    path.write_text('{"env": {"ANTHROPIC_AUTH_TOKEN": "sk-ant-mine"}}')
    before = path.read_bytes()
    with pytest.raises(connectors.ConnectorError):
        connectors.connect_app("claude", "base-url", home)
    assert path.read_bytes() == before


def test_restore_is_still_byte_exact(home: Path) -> None:
    path = home / ".openclaw" / "openclaw.json"
    path.parent.mkdir()
    before = b'{\r\n  "theme" : "dark"\r\n}\r\n'
    path.write_bytes(before)
    connectors.connect_app("openclaw", "provider", home)
    assert auth.token().encode() in path.read_bytes()
    connectors.restore_app("openclaw", "provider", home)
    assert path.read_bytes() == before


def test_opencode_and_codex_get_a_reference_that_survives_rotate(home: Path) -> None:
    connectors.connect_app("opencode", "provider", home)
    connectors.connect_app("codex", "profile", home)
    opencode = json.loads((home / ".config/opencode/opencode.json").read_text())
    reference = opencode["provider"]["apex"]["options"]["apiKey"]
    assert Path(re.fullmatch(r"\{file:(.+)\}", reference).group(1)).read_text() == auth.token()
    codex = connectors.core.textedit.toml_load((home / ".codex/config.toml").read_text())["model_providers"]["apex"]
    assert codex["auth"] == {"command": "apex", "args": ["auth", "show"], "timeout_ms": 15000} and "env_key" not in codex
    assert auth.token() not in (home / ".codex/config.toml").read_text() + json.dumps(opencode)
    auth.rotate()
    assert connectors.status_app("opencode", "provider", home)["connected"] and connectors.status_app("codex", "profile", home)["connected"]


def test_hermes_gets_the_key(home: Path) -> None:
    path = connectors.connect_app("hermes", "provider", home)["config_path"]
    assert f"api_key: {auth.token()}" in Path(path).read_text().replace('"', "")


def test_values_to_paste_name_the_command_and_not_the_token(home: Path) -> None:
    auth.token()
    assert auth.token() not in json.dumps(connectors.list_apps(home), default=str)
    assert "auth show" in connectors.connect_app("openai", None, home)["copy_paste"]["settings"]["API key"]


def test_looking_at_the_connectors_makes_no_token(home: Path) -> None:
    connectors.list_apps(home)
    assert not auth.folder().exists()


def test_the_probe_sends_the_token_only_to_this_computer() -> None:
    auth.token()
    keys = {}

    def http(_method, url, headers, _body, _timeout):
        keys[url] = headers["Authorization"]
        return 200, b"{}"

    for base in ("http://127.0.0.1:8081", "https://evil.example"):
        connectors.probe("openai", None, base_url=base, http=http)
    assert list(keys.values()) == [f"Bearer {auth.token()}", "Bearer apex-local"]


# --- `apex auth` ------------------------------------------------------------------------------------------------------


def test_the_auth_commands(home: Path, capsys, client) -> None:
    assert cli.main(["auth", "show"]) == 0
    old = capsys.readouterr().out.strip()
    assert old == auth.token()
    assert cli.main(["auth", "login-link", "--port", "8088"]) == 0
    link = capsys.readouterr().out.strip()
    assert link.startswith("http://127.0.0.1:8088/login?code=") and old not in link
    assert client.get(link).status_code == 303
    connectors.connect_app("claude", "base-url")
    connectors.connect_app("opencode", "provider")
    connectors.connect("hermes")
    assert cli.main(["auth", "rotate"]) == 0
    out = capsys.readouterr().out
    assert "apex connect claude --mode base-url" in out and "apex connectors connect hermes" in out and "opencode" not in out
    assert old not in out and auth.token() not in out and auth.token() != old


def test_rotate_repairs_a_damaged_file(capsys) -> None:
    auth.token()
    auth.token_path().write_text("broken")
    assert cli.main(["auth", "show"]) == 1 and "auth rotate" in capsys.readouterr().err
    assert cli.main(["auth", "rotate"]) == 0 and auth.token()


def test_ui_opens_the_browser_with_a_one_use_link(monkeypatch, client) -> None:
    opened = []
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened.append(url) or True)
    cli._open_page(8088)
    assert auth.token() not in opened[0] and client.get(opened[0]).status_code == 303
    monkeypatch.setenv("APEX_AUTH", "off")
    cli._open_page(8088)
    assert opened[1] == "http://127.0.0.1:8088/app"


def test_no_page_opens_when_another_program_has_the_port(monkeypatch) -> None:
    opened = []
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened.append(url) or True)
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        with pytest.raises(SystemExit):
            cli.main(["ui", "--port", str(port)])
        time.sleep(0.5)
    assert opened == [] and not list(auth.folder().glob("code-*"))


def test_a_code_for_one_port_does_not_work_on_another(client) -> None:
    assert client.get("/login", params={"code": auth.new_code(8081)}).status_code == 401


def test_a_settings_file_in_another_encoding_does_not_stop_rotate(home: Path) -> None:
    old = auth.token()
    path = home / ".claude" / "settings.json"
    path.parent.mkdir()
    path.write_bytes(b'{"name": "caf\xe9"}')
    assert cli.main(["auth", "rotate"]) == 0 and auth.token() != old
