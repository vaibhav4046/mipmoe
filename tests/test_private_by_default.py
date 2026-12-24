"""The claim "your data stays on this computer", checked: in normal use the app opens no connection to another computer."""
import socket

import pytest

from apex_harness.server import agent_api
from tests.test_chat_agent import LEARN, reply, web  # noqa: F401

LOCAL = ("127.", "::1", "localhost", "0.0.0.0")


@pytest.fixture
def outside(monkeypatch):
    """Every attempt to reach another computer is written down and refused."""
    tried = []

    def check(host):
        if host and not str(host).startswith(LOCAL):
            tried.append(str(host))
            raise OSError(f"this test allows no outside connection: {host}")

    connect, connect_ex, lookup = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo
    monkeypatch.setattr(socket.socket, "connect", lambda self, address: (check(address[0] if isinstance(address, tuple) else None), connect(self, address))[1])
    monkeypatch.setattr(socket.socket, "connect_ex", lambda self, address: (check(address[0] if isinstance(address, tuple) else None), connect_ex(self, address))[1])
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: (check(host), lookup(host, *a, **k))[1])
    return tried


def test_the_guard_itself_stops_an_outside_connection(outside):
    with pytest.raises(OSError, match="no outside connection"):
        socket.create_connection(("example.com", 80), timeout=1)
    assert outside == ["example.com"]


def test_pages_chat_code_and_memory_reach_no_other_computer(web, outside):  # noqa: F811
    for view in ("chat", "code", "library", "memory", "phone", "models", "scheduled", "settings", "setup"):
        page = web.client.get(f"/app/{view}")
        assert page.status_code == 200 and "default-src 'none'" in page.text, view      # the browser loads nothing from outside
    for path in ("models", "library", "memory", "schedule", "machine", "usage", "remote", "telemetry", "agent/chats", "instructions"):
        assert web.client.get(f"/ui/api/{path}", headers={"sec-fetch-site": "same-origin"}).status_code == 200, path

    (web.folder / "private.txt").write_text("Salary: 41000\n", "utf-8")
    web.model(reply("Hello."))
    web.post("send", text="My salary is in private.txt. Say hello.", kind="chat")
    web.done()
    web.post("new", kind="code")
    web.model(reply(name="read_file", args={"path": "private.txt"}), reply("It says 41000."))
    web.post("send", text="Read private.txt.", kind="code")
    web.done()

    web.monkeypatch.setattr(agent_api, "_learn_left_chats", LEARN)
    web.model(reply("[]"), reply("[]"))
    web.post("new", kind="chat")
    agent_api._learner.join(15)
    assert outside == []
