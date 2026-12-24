"""Chat and Code share one sealed history. Chat talks and changes no file. Usage counts tokens only."""
import json
from datetime import date

from apex_harness import auth, sealed, usage
from tests.test_chat_agent import reply, web, writes  # noqa: F401


def chats(web):  # noqa: F811
    return web.client.get("/ui/api/agent/chats", headers=web.headers).json()["chats"] if hasattr(web, "headers") else web.client.get("/ui/api/agent/chats").json()["chats"]


def test_chat_has_no_tool_that_changes_a_file(web):  # noqa: F811
    web.model(writes("a.txt"), reply("done"))
    web.post("send", text="write it", kind="chat")
    state = web.done()
    assert state["kind"] == "chat" and not (web.folder / "a.txt").exists() and state["pending"] is None


def test_the_mode_of_the_page_decides_and_both_are_in_the_list(web):  # noqa: F811
    web.model(reply("hello"))
    web.post("send", text="talk", kind="chat")
    first = web.done()["chat"]
    web.model(reply("worked"))
    web.post("send", text="work", kind="code")
    second = web.done()
    assert second["chat"] != first and second["kind"] == "code"
    assert {c["title"]: c["kind"] for c in chats(web)} == {"talk": "chat", "work": "code"}
    web.post("open", id=first)
    assert web.state()["kind"] == "chat"


def test_usage_adds_up_and_holds_no_text(web):  # noqa: F811
    for _ in range(2):
        usage.add({"prompt_n": 100, "cache_n": 50, "predicted_n": 40, "prompt_ms": 500, "predicted_ms": 1000})
    said = usage.report()
    assert said["today"] == {"replies": 2, "read": 200, "reused": 100, "written": 80, "read_s": 1.0, "write_s": 2.0, "tok_s": 40.0}
    assert said["days"][-1]["day"] == date.today().isoformat() and len(said["days"]) == 30
    assert set(json.loads(usage._path().read_text())[date.today().isoformat()]) == set(usage.FIELDS)


def test_own_instructions_reach_the_model_and_are_sealed(web):  # noqa: F811
    saved = web.client.post("/ui/api/instructions/save", json={"text": "Answer in French."}, headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"})
    assert saved.status_code == 200, saved.text
    path = auth.folder().parent / "instructions.json"
    assert not sealed.SEALED or b"French" not in path.read_bytes()
    asked = web.model(reply("oui"))
    web.post("send", text="hello", kind="chat")
    web.done()
    assert "Answer in French." in str(web.client.get("/ui/api/instructions").json()) and "Answer in French." in str(vars(asked))


def test_a_message_does_not_go_into_a_chat_that_another_window_opened(web):  # noqa: F811
    web.model(reply("one"), reply("two"), reply("three"))
    web.post("send", text="first", kind="code")
    first = web.done()["chat"]
    web.post("new", kind="code")
    late = web.post("send", text="for the first chat", kind="code", chat=first)
    assert late.status_code == 409 and late.json()["moved"] is True and web.state()["events"] == []
    assert web.post("open", id=first).status_code == 200 and web.post("open", id=first).status_code == 200
    assert web.post("send", text="for the first chat", chat=first).status_code == 200
    assert [e["text"] for e in web.done()["events"] if e["type"] == "user"] == ["first", "for the first chat"]


def test_the_swarm_needs_an_open_folder(web, monkeypatch):  # noqa: F811
    monkeypatch.delenv("APEX_WORKSPACE")
    answer = web.client.post("/ui/api/swarm/start", json={"goal": "x"}, headers={"Origin": "http://127.0.0.1:8088", "Sec-Fetch-Site": "same-origin"})
    assert answer.status_code in (403, 409)


def test_the_swarm_uses_the_engine_that_runs_and_never_stops_it(monkeypatch):
    from apex_harness.daemon.engine import RunningEngine
    from apex_harness.server import swarm_api

    class Reply:
        def json(self):
            return {"total_slots": 2}

    monkeypatch.setattr(swarm_api.httpx, "get", lambda *_a, **_k: Reply())
    monkeypatch.setattr(swarm_api, "backend_context_tokens", lambda _url: 65536)
    shared = swarm_api._shared_engine()
    assert shared["slots"] == 2 and shared["context_tokens"] == {"planner": 65536, "worker": 65536}
    engine = shared["engine"]
    engine.use("fast")
    engine.stop()
    assert isinstance(engine, RunningEngine) and engine._proc is None
    monkeypatch.setattr(swarm_api, "backend_context_tokens", lambda _url: None)
    assert swarm_api._shared_engine() == {}      # none runs: the team starts its own
