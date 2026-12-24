"""Phone access: pairing, what a phone may do, the listener of its own, and Tailscale. No test opens a port on the network."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import socket
import ssl
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from apex_harness import auth, remote
from apex_harness.server import agent_api, remote_api
from apex_harness.server import app as gateway
from tests.test_auth import _routes

HOST = "192.168.1.5:8447"
PAGE = {"Origin": f"https://{HOST}", "Sec-Fetch-Site": "same-origin"}
LOCAL = {"Origin": "http://127.0.0.1:8088", "Sec-Fetch-Site": "same-origin"}
REAL_COMMAND = remote._tailscale
REFUSED_BODY = {"id": "x", "variant": "x", "way": "wifi", "folder": ".", "goal": "x", "check": "x"}


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("APEX_HOME", str(tmp_path))
    monkeypatch.delenv("APEX_AUTH")
    monkeypatch.setattr(agent_api, "_chat", agent_api.Chat())
    monkeypatch.setattr(remote, "PORT", 8447)
    monkeypatch.setattr(remote, "private_address", lambda: "192.168.1.5")
    monkeypatch.setattr(remote, "_tailscale", lambda *_: pytest.fail("no test runs the real tailscale command"))
    monkeypatch.setattr(remote, "_tailscale_path", lambda: None)
    auth._sessions.clear()
    for seen in auth._failures.values():
        seen.clear()
    return tmp_path


@pytest.fixture
def phones(monkeypatch) -> remote.Phones:
    """Phone access that is on, as if its listener had started."""
    made = ready(remote.Phones())
    monkeypatch.setattr(remote_api, "phones", made)
    return made


def ready(made: remote.Phones) -> remote.Phones:
    made.app, made.port, made.address, made.way = gateway.app, 8088, f"https://{HOST}", "wifi"
    return made


def phone(phones: remote.Phones, host: str = HOST) -> TestClient:
    return TestClient(remote.Gate(phones, gateway.app, host), base_url=f"https://{host}", follow_redirects=False)


def pair(phones: remote.Phones, name: str = "My phone") -> TestClient:
    client, code = phone(phones), phones.pair()["code"]
    reply = client.post("/pair", data={"code": code, "name": name}, headers=PAGE)
    assert reply.status_code == 303 and reply.headers["location"] == "/app"
    return client


def computer() -> TestClient:
    client = TestClient(gateway.app, base_url="http://127.0.0.1:8088", headers=LOCAL, follow_redirects=False)
    assert client.get("/login", params={"code": auth.new_code()}).status_code == 303
    return client


# --- pairing ---------------------------------------------------------------------------------------------------------


def test_a_code_pairs_one_phone_and_works_once(phones) -> None:
    offer = phones.pair()
    assert len(offer["code"]) >= 22 and offer["link"] == f"https://{HOST}/pair?code={offer['code']}"
    assert offer["qr_svg"].startswith("<svg") and "<script" not in offer["qr_svg"] and 290 < offer["expires_s"] <= 300
    client = phone(phones)
    form = client.get("/pair", params={"code": offer["code"]})
    assert form.status_code == 200 and offer["code"] in form.text and phones.view()["pairing"]     # a look does not use it
    reply = client.post("/pair", data={"code": offer["code"], "name": " My <b>phone\n"}, headers=PAGE)
    cookie = reply.headers["set-cookie"]
    assert cookie.startswith("__Host-") and all(part in cookie for part in ("Path=/;", "HttpOnly", "Secure", "SameSite=Strict"))
    assert client.get("/ui/api/agent").status_code == 200
    assert [d["name"] for d in phones.view()["devices"]] == ["My <b>phone"] and phones.view()["pairing"] is None
    assert phone(phones).post("/pair", data={"code": offer["code"]}, headers=PAGE).status_code == 401


def test_an_old_or_cancelled_code_is_refused(phones, monkeypatch) -> None:
    code = phones.pair()["code"]
    now = remote.time.time()
    with monkeypatch.context() as later:
        later.setattr(remote.time, "time", lambda: now + 301)
        assert phones.view()["pairing"] is None and phones.redeem(code, "x") is None
    code = phones.pair()["code"]
    phones.cancel()
    assert phones.redeem(code, "x") is None and phones.view()["devices"] == []


def test_only_the_newest_code_works(phones) -> None:
    first = phones.pair()["code"]
    assert phones.pair()["code"] != first and phones.redeem(first, "x") is None


def test_wrong_codes_are_limited(phones) -> None:
    client, code = phone(phones), phones.pair()["code"]
    seen = [client.post("/pair", data={"code": "wrong"}, headers=PAGE).status_code for _ in range(11)]
    assert seen == [401] * 10 + [429]
    assert client.post("/pair", data={"code": code}, headers=PAGE).status_code == 303     # nobody can lock the owner out


def test_pairing_needs_our_own_form_and_a_small_body(phones) -> None:
    client, code = phone(phones), phones.pair()["code"]
    for headers in ({}, {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}, {"Origin": "null"}):
        assert client.post("/pair", data={"code": code}, headers=headers).status_code == 403
    assert client.post("/pair", content=b"x" * 5000, headers=PAGE).status_code == 413
    assert "&lt;script" in client.get("/pair", params={"code": "<script>"}).text
    assert client.put("/pair", headers=PAGE).status_code == 405


def test_the_files_hold_no_key_and_no_code(phones, home) -> None:
    client, _ = pair(phones), phones.pair()
    saved = "".join(p.read_text("utf-8") for p in (home / ".apex" / "auth" / "phones").glob("*.json"))
    assert saved and client.cookies[remote.COOKIE].partition(".")[2] not in saved and phones.pairing["code"] not in saved


def test_only_the_owner_can_read_the_private_key(home) -> None:
    _, key, _ = remote.certificate("192.168.1.5")
    if os.name == "nt":
        listed = subprocess.run(["icacls", str(key)], capture_output=True, text=True, check=True).stdout
        entries = re.findall(r"([^\s\\]+):(?:\([A-Z,]+\))+", listed)
        assert [e.lower() for e in entries] == [os.environ["USERNAME"].lower()], listed
    else:
        assert key.stat().st_mode & 0o077 == 0


# --- a paired phone ----------------------------------------------------------------------------------------------------


def test_a_phone_that_is_not_paired_gets_the_pairing_page_or_an_error(phones) -> None:
    client = phone(phones)
    page = client.get("/app/chat", headers={"Accept": "text/html"})
    assert page.status_code == 401 and "<form" in page.text
    assert client.get("/ui/api/agent").status_code == 401
    for value in ("", "x", "../../token.x", "0" * 16 + ".x"):
        client.cookies.set(remote.COOKIE, value)
        assert client.get("/ui/api/agent").status_code == 401
    assert client.get("/ui/static/app.css").status_code == 200


def test_the_token_of_this_computer_does_not_work_from_a_phone(phones) -> None:
    client = phone(phones)
    assert client.get("/ui/api/agent", headers={"Authorization": f"Bearer {auth.token()}"}).status_code == 401
    assert client.get("/v1/models", headers={"x-api-key": auth.token()}).status_code == 401


def test_a_removed_phone_has_no_access(phones) -> None:
    client, other = pair(phones), pair(phones, "Other")
    ident = client.cookies[remote.COOKIE].partition(".")[0]
    phones.remove(ident)
    assert client.get("/ui/api/agent").status_code == 401 and other.get("/ui/api/agent").status_code == 200
    with pytest.raises(remote.RemoteError):
        phones.remove("../token")


def test_removing_a_phone_cuts_an_answer_that_is_on_its_way(phones) -> None:
    client = pair(phones)
    ident, sent = client.cookies[remote.COOKIE].partition(".")[0], []

    async def slow(scope, receive, send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        phones.remove(ident)
        await send({"type": "http.response.body", "body": b"private"})

    async def send(message) -> None:
        sent.append(message["type"])

    scope = {"type": "http", "method": "GET", "path": "/ui/api/agent", "scheme": "https", "query_string": b"",
             "headers": [(b"host", HOST.encode()), (b"cookie", f"{remote.COOKIE}={client.cookies[remote.COOKIE]}".encode())]}
    asyncio.run(remote.Gate(phones, slow, HOST)(scope, None, send))
    assert sent == ["http.response.start"]


def test_phones_stay_paired_after_a_restart_and_end_with_a_new_token(phones) -> None:
    client = pair(phones)
    again = phone(ready(remote.Phones()))
    again.cookies = client.cookies
    assert again.get("/ui/api/agent").status_code == 200
    auth.rotate()
    assert again.get("/ui/api/agent").status_code == 401 and phones.view()["devices"] == []


def test_rename(phones) -> None:
    client = pair(phones)
    ident = phones.view()["devices"][0]["id"]
    phones.rename(ident, "  Kitchen \x00 tablet " + "x" * 99)
    name = phones.view()["devices"][0]["name"]
    assert name.startswith("Kitchen tablet x") and len(name) == 40 and client.get("/ui/api/agent").status_code == 200
    with pytest.raises(remote.RemoteError):
        phones.rename(ident, "  ")


def test_a_wrong_host_or_a_foreign_page_is_refused(phones) -> None:
    client = pair(phones)
    for host in ("evil.example", "127.0.0.1:8088", "192.168.1.5", "192.168.1.5:8448", HOST + ".evil.example"):
        assert client.get("/ui/api/agent", headers={"Host": host}).status_code == 421
        assert client.get("/pair", headers={"Host": host}).status_code == 421
    for headers in ({"Origin": "https://evil.example"}, {"Origin": "http://127.0.0.1:8088"}, {"Sec-Fetch-Site": "cross-site"}, {}):
        assert client.post("/ui/api/agent/stop", headers=headers, json={}).status_code == 403
    assert client.post("/ui/api/agent/stop", headers=PAGE, json={}).status_code == 200


# --- what a phone may do -------------------------------------------------------------------------------------------------


def test_a_phone_uses_chats_and_answers_approvals(phones) -> None:
    client, chat = pair(phones), agent_api._chat
    chat.pending = {"id": "q1", "kind": "approve", "tool": "bash", "reason": "", "text": "dir"}
    assert client.get("/ui/api/agent").json()["pending"]["id"] == "q1"
    assert client.post("/ui/api/agent/answer", headers=PAGE, json={"id": "q1", "approve": True}).status_code == 200
    assert chat.approved and chat.answered.is_set()
    assert client.post("/ui/api/agent/mode", headers=PAGE, json={"mode": "auto"}).status_code == 200
    for path in ("/app/chat", "/app/code", "/app/scheduled", "/app/models", "/ui/api/agent/chats", "/ui/api/schedule"):
        assert client.get(path).status_code == 200, path


def test_a_message_from_a_phone_uses_the_port_of_the_main_server(phones, monkeypatch, tmp_path) -> None:
    sent = []
    monkeypatch.setenv("APEX_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(agent_api.Chat, "send", lambda self, text, port, check="": sent.append((text, port)))
    assert pair(phones).post("/ui/api/agent/send", headers=PAGE, json={"text": "hello"}).status_code == 200
    assert sent == [("hello", 8088)]


def test_yolo_is_refused_from_a_phone_only(phones) -> None:
    ask = {"headers": PAGE, "json": {"mode": "yolo", "sure": True}}
    reply = pair(phones).post("/ui/api/agent/mode", **ask)
    assert reply.status_code == 403 and "computer" in reply.json()["error"] and agent_api._chat.mode == "default"
    assert computer().post("/ui/api/agent/mode", json={"mode": "yolo", "sure": True}).status_code == 200


def test_every_other_route_is_refused(phones) -> None:
    """All routes of the app, so that a new one is closed until somebody adds it to the list."""
    client, checked = pair(phones), 0
    actions = {"agent": ("attach",), "swarm": ("start", "apply", "check"), "models": ("get", "cancel", "use"),
               "schedule": ("add", "pause", "resume", "delete", "run"), "remote": ("on", "off", "pair", "cancel", "rename", "remove")}
    paths = {("POST", f"/ui/api/{group}/{action}") for group, names in actions.items() for action in names}
    for full, route in _routes(gateway.app.routes):
        path = re.sub(r"\{.*?\}", "1", full)
        paths |= {(method, path) for method in getattr(route, "methods", None) or ()}
    for method, path in sorted(paths):
        if (method, path) in remote.PHONE_MAY or path.startswith(auth.PUBLIC_PREFIX):
            continue
        reply = client.request(method, path, headers=PAGE, **({"json": REFUSED_BODY} if method == "POST" else {}))
        assert reply.status_code == 403, (method, path)
        checked += 1
    assert checked > 40 and len(phones.view()["devices"]) == 1
    assert client.get("/ui/api/remote").json()["phone"] is True      # the page hides what a phone cannot use


# --- the mark cannot be forged, and a proxy in front of the main server is not local --------------------------------------


def test_a_header_cannot_set_or_clear_the_mark(phones) -> None:
    forged = {"apex.phone": "", "x-apex-phone": "", "x-forwarded-for": "127.0.0.1"}
    assert pair(phones).post("/ui/api/agent/mode", headers={**PAGE, **forged}, json={"mode": "yolo", "sure": True}).status_code == 403
    assert TestClient(gateway.app, base_url="http://127.0.0.1:8088").get("/ui/api/agent", headers={"apex.phone": "x"}).status_code == 401


@pytest.mark.parametrize("name", ["X-Forwarded-For", "X-Forwarded-Host", "Forwarded", "Tailscale-User-Login", "Tailscale-Funnel-Request"])
def test_the_main_server_refuses_what_came_through_a_proxy(name) -> None:
    """`tailscale serve 8088` by hand: the request comes from 127.0.0.1, but Tailscale always adds these headers."""
    client = computer()
    assert client.get("/ui/api/agent").status_code == 200
    assert client.get("/ui/api/agent", headers={name: "127.0.0.1"}).status_code == 403
    assert client.get("/login", params={"code": auth.new_code()}, headers={name: "x"}).status_code == 403
    assert client.get("/ui/api/agent", headers={"Host": "pc.tail1.ts.net"}).status_code == 400


def test_funnel_is_refused(phones) -> None:
    assert pair(phones).get("/ui/api/agent", headers={"Tailscale-Funnel-Request": "?1"}).status_code == 403


# --- the page on this computer ---------------------------------------------------------------------------------------------


def test_the_page_gets_the_state_and_pairs(phones) -> None:
    client = computer()
    state = client.get("/ui/api/remote")
    assert state.headers["cache-control"] == "no-store" and state.json()["on"] is False
    assert set(state.json()) == {"on", "way", "address", "problems", "tailscale", "devices", "pairing", "fingerprint"}
    reply = client.post("/ui/api/remote/pair", json={})
    assert reply.status_code == 200 and set(reply.json()["pairing"]) == {"qr_svg", "link", "code", "expires_s"}
    phones.redeem(reply.json()["pairing"]["code"], "A")
    device = client.get("/ui/api/remote").json()["devices"][0]
    assert set(device) == {"id", "name", "added", "seen"}
    assert client.post("/ui/api/remote/rename", json={"id": device["id"], "name": "B"}).json()["devices"][0]["name"] == "B"
    assert client.post("/ui/api/remote/remove", json={"id": device["id"]}).json()["devices"] == []
    assert client.post("/ui/api/remote/remove", json={"id": device["id"]}).status_code == 409
    assert client.post("/ui/api/remote/on", json={"way": "funnel"}).status_code == 409
    assert client.post("/ui/api/remote/unknown", json={}).status_code == 404


def test_the_page_must_be_ours_and_the_key_check_on(phones, monkeypatch) -> None:
    client = computer()
    assert client.post("/ui/api/remote/pair", headers={"Sec-Fetch-Site": "cross-site"}, json={}).status_code == 403
    monkeypatch.setenv("APEX_AUTH", "off")
    assert client.post("/ui/api/remote/pair", json={}).status_code == 403 and client.get("/ui/api/remote").status_code == 403
    phones.tick()
    assert phones.address is None


# --- the listener ----------------------------------------------------------------------------------------------------------


@pytest.fixture
def loopback(monkeypatch):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setattr(remote, "PORT", port)
    monkeypatch.setattr(remote, "private_address", lambda: "127.0.0.1")
    made = remote.Phones()
    made.app, made.port = gateway.app, 8088
    yield made
    made.close()


def test_https_listener_on_one_address(loopback, caplog, capfd) -> None:
    view = loopback.turn_on("wifi")
    assert view["on"] and view["way"] == "wifi" and view["address"] == f"https://127.0.0.1:{remote.PORT}" and not view["problems"]
    offer = loopback.pair()
    pem = remote._folder() / "cert.pem"
    der = ssl.PEM_cert_to_DER_cert(pem.read_text())
    assert view["fingerprint"].replace(":", "").lower() == hashlib.sha256(der).hexdigest()
    with httpx.Client(verify=ssl.create_default_context(cafile=str(pem)), trust_env=False) as client:
        page = client.get(offer["link"])
        assert page.status_code == 200 and "server" not in page.headers
        headers = {"Origin": view["address"], "Sec-Fetch-Site": "same-origin"}
        assert client.post(view["address"] + "/pair", data={"code": offer["code"]}, headers=headers).status_code == 303
        assert client.get(view["address"] + "/ui/api/agent").status_code == 200
        with pytest.raises(httpx.HTTPError):
            httpx.get(view["address"].replace("https", "http"), trust_env=False)
        loopback.turn_off()
        with pytest.raises(httpx.HTTPError):
            client.get(view["address"] + "/ui/api/agent")
    assert offer["code"] not in caplog.text and offer["code"] not in capfd.readouterr().err
    assert loopback.view()["on"] is False and len(loopback.view()["devices"]) == 1


def test_it_starts_again_after_a_restart_and_when_the_listener_died(loopback) -> None:
    loopback.turn_on("wifi")
    first = loopback.view()["fingerprint"]
    loopback.server.stop()
    loopback.tick()
    assert remote._answers("127.0.0.1") and loopback.view()["fingerprint"] == first
    loopback.close()
    assert not remote._answers("127.0.0.1")
    again = remote.Phones()
    again.app, again.port = gateway.app, 8088
    again.tick()
    assert again.view()["address"] and remote._answers("127.0.0.1")
    again.close()


def test_a_port_in_use_is_a_clear_error_and_stays_off(loopback) -> None:
    with socket.socket() as other:
        other.bind(("127.0.0.1", remote.PORT))
        other.listen()
        with pytest.raises(remote.RemoteError, match="port"):
            loopback.turn_on("wifi")
    assert loopback.view()["on"] is False


class FakeServer:
    made: list = []

    def __init__(self, gate, address, tls) -> None:
        self.host, self.address, self.tls, self.open = gate.host, address, tls, True
        self.made.append(self)

    def stop(self) -> None:
        self.open = False


@pytest.fixture
def fake(monkeypatch) -> list:
    monkeypatch.setattr(FakeServer, "made", [])
    monkeypatch.setattr(remote, "Listener", FakeServer)
    monkeypatch.setattr(remote, "_answers", lambda address: True)
    return FakeServer.made


def started() -> remote.Phones:
    made = remote.Phones()
    made.app, made.port = gateway.app, 8088
    return made


def test_a_new_wifi_address_is_bound_and_reported(fake, monkeypatch) -> None:
    phones = started()
    phones.turn_on("wifi")
    old = phones.view()["fingerprint"]
    phones.redeem(phones.pair()["code"], "A")
    phones.pair()
    monkeypatch.setattr(remote, "private_address", lambda: None)      # asleep, or no Wi-Fi
    phones.tick()
    assert phones.view()["address"] is None and phones.view()["problems"] and phones.view()["on"] and not fake[0].open
    monkeypatch.setattr(remote, "private_address", lambda: "192.168.1.9")
    phones.tick()
    view = phones.view()
    assert [s.host for s in fake] == [HOST, "192.168.1.9:8447"] and view["address"] == "https://192.168.1.9:8447"
    assert "192.168.1.5" in view["problems"][0] and view["pairing"] is None and view["fingerprint"] != old
    assert started().view()["problems"] == view["problems"]      # also after a restart
    phones.redeem(phones.pair()["code"], "A")
    assert phones.view()["problems"] == []


def test_only_a_home_address_is_used() -> None:
    for address, good in (("192.168.0.2", True), ("10.0.0.2", True), ("172.20.1.1", True), ("0.0.0.0", False), ("8.8.8.8", False),
                          ("127.0.0.1", False), ("169.254.1.1", False), ("100.64.0.1", False), ("172.32.0.1", False)):
        assert remote._is_home(address) is good, address


# --- Tailscale: a stand-in for the command ----------------------------------------------------------------------------------


class Tailscale:
    def __init__(self) -> None:
        self.calls, self.serve, self.fail = [], {}, ""
        self.status = {"BackendState": "Running", "Self": {"DNSName": "pc.tail1.ts.net."}, "CertDomains": ["pc.tail1.ts.net"]}

    def __call__(self, *args: str) -> str:
        self.calls.append(args)
        if args == ("status", "--json"):
            return json.dumps(self.status)
        if args == ("serve", "status", "--json"):
            return json.dumps(self.serve)
        if self.fail:
            raise remote.RemoteError(self.fail)
        self.serve = {} if args[-1] == "off" else {
            "TCP": {"8447": {"HTTPS": True}}, "Web": {"pc.tail1.ts.net:8447": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:8447"}}}}}
        return ""


@pytest.fixture
def tailscale(monkeypatch, fake) -> Tailscale:
    made = Tailscale()
    monkeypatch.setattr(remote, "_tailscale", made)
    monkeypatch.setattr(remote, "_tailscale_path", lambda: Path("tailscale"))
    return made


def test_tailscale_serves_the_phone_listener_and_is_undone(tailscale, fake) -> None:
    phones = started()
    view = phones.turn_on("tailscale")
    assert view["address"] == "https://pc.tail1.ts.net:8447" and view["tailscale"] == "ready" and view["fingerprint"] is None
    assert fake[0].address == "127.0.0.1" and fake[0].host == "pc.tail1.ts.net:8447" and fake[0].tls is None
    assert ("serve", "--bg", "--https=8447", "http://127.0.0.1:8447") in tailscale.calls
    phones.turn_off()
    assert tailscale.calls[-1] == ("serve", "--https=8447", "off") and not fake[0].open
    assert not any("funnel" in arg or arg in ("up", "login") for call in tailscale.calls for arg in call)


def test_tailscale_settings_of_the_person_are_left_alone(tailscale) -> None:
    tailscale.serve = {"TCP": {"8447": {"HTTPS": True}}, "Web": {"pc.tail1.ts.net:8447": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:3000"}}}}}
    before = json.dumps(tailscale.serve)
    with pytest.raises(remote.RemoteError, match="8447"):
        started().turn_on("tailscale")
    assert json.dumps(tailscale.serve) == before and all(c[-1] == "--json" for c in tailscale.calls)


@pytest.mark.parametrize("state, status", [("signed-out", {"BackendState": "NeedsLogin"}), ("signed-out", {"BackendState": "Stopped"}),
                                           ("ready", {"BackendState": "Running", "Self": {"DNSName": "pc.tail1.ts.net."}, "CertDomains": None})])
def test_tailscale_that_is_not_ready_is_a_problem(tailscale, state, status) -> None:
    tailscale.status = status
    phones = started()
    with pytest.raises(remote.RemoteError, match="Tailscale"):
        phones.turn_on("tailscale")
    assert phones.view()["tailscale"] == state and phones.view()["on"] is False


def test_tailscale_errors(tailscale, monkeypatch) -> None:
    tailscale.fail = "Serve is not enabled on your tailnet."
    phones = started()
    with pytest.raises(remote.RemoteError, match="not enabled"):
        phones.turn_on("tailscale")
    monkeypatch.setattr(remote, "_tailscale_path", lambda: None)
    phones = started()
    assert phones.view()["tailscale"] == "missing"
    with pytest.raises(remote.RemoteError, match="not installed"):
        phones.turn_on("tailscale")


def test_the_command_gets_a_fixed_list_and_a_waiting_command_is_ended(monkeypatch) -> None:
    seen = {}

    def run(command, **options):
        seen.update(options, command=command)
        raise subprocess.TimeoutExpired(command, 1, output=b"To enable, visit:\n https://login.tailscale.com/f/serve?node=x\n")

    monkeypatch.setattr(remote, "_tailscale_path", lambda: Path("tailscale"))
    monkeypatch.setattr(remote.subprocess, "run", run)
    with pytest.raises(remote.RemoteError, match="login.tailscale.com/f/serve"):
        REAL_COMMAND("serve", "status", "--json")
    assert seen["command"] == ["tailscale", "serve", "status", "--json"] and not seen.get("shell") and seen["stdin"] == subprocess.DEVNULL
