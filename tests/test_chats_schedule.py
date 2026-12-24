"""Sealed files, past chats (search, pin, rename, delete) and scheduled tasks. A stand-in model; no engine, no port."""
# ruff: noqa: F811 - `web` is the fixture of test_chat_agent
import json
from datetime import datetime, timedelta

import pytest

from apex_harness import auth, schedule, sealed
from apex_harness.server import agent_api, schedule_api
from tests.test_chat_agent import PAGE, URL, reply, texts, web, writes  # noqa: F401 - web is a fixture

SECRET = "the zebra password"


def saved(web):
    return auth.folder().parent / "web_chats"


def chat(web, text, answer="ok"):
    web.model(reply(answer))
    web.post("new")
    web.post("send", text=text)
    return web.done()["chat"]


def change(web, ident, action, **more):
    return web.client.post(f"{URL}/chat", json={"id": ident, "action": action, **more}, headers=PAGE)


def listed(web, **params):
    return web.client.get(f"{URL}/chats", params=params).json()


# -- sealing ------------------------------------------------------------------------------------------------------------


@pytest.mark.skipif(not sealed.SEALED, reason="the Data Protection API is in Windows only")
def test_seal_round_trip_on_windows(tmp_path):
    for data in (b"", b"x", SECRET.encode() * 1000):
        closed = sealed.seal(data)
        assert closed.startswith(sealed.MARK) and (len(data) < 9 or data not in closed) and sealed.unseal(closed) == data
    closed = bytearray(sealed.seal(b"abc"))
    closed[-1] ^= 1
    with pytest.raises(sealed.SealError):
        sealed.unseal(bytes(closed))


def test_without_a_cipher_the_file_is_plain_and_says_so(web, monkeypatch, tmp_path):
    monkeypatch.setattr(sealed, "SEALED", False)
    sealed.store(tmp_path / "a.json", {"a": 1})
    assert json.loads((tmp_path / "a.json").read_bytes()) == {"a": 1} == sealed.load(tmp_path / "a.json")
    assert listed(web)["sealed"] is False


def test_the_chat_and_the_checkpoint_are_sealed(web):
    ident = chat(web, SECRET, SECRET)
    files = sorted(saved(web).iterdir())
    assert [f.name for f in files] == [f"{ident}.json", f"web-{ident}.checkpoint.json"]
    for path in files:
        assert path.read_bytes().startswith(sealed.MARK) == sealed.SEALED
        assert (SECRET.encode() in path.read_bytes()) != sealed.SEALED


def test_old_plain_files_open_and_are_sealed_at_the_next_save(web):
    saved(web).mkdir(parents=True)
    ident = "0123456789ab"
    old = {"folder": str(web.folder), "title": "old", "events": [{"type": "user", "text": "old question"}], "todos": []}
    (saved(web) / f"{ident}.json").write_text(json.dumps(old), "ascii")
    state = {"run_id": f"web-{ident}", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "old question"}]}
    (saved(web) / f"web-{ident}.checkpoint.json").write_text(json.dumps(state), "utf-8")
    assert [c["title"] for c in listed(web)["chats"]] == ["old"]
    model = web.model(reply("new answer"))
    assert web.post("open", id=ident).status_code == 200
    web.post("send", text="more")
    web.done()
    assert [m["content"] for m in model.seen[0] if m["role"] == "user"] == ["old question", "more"]
    assert all(p.read_bytes().startswith(sealed.MARK) == sealed.SEALED for p in saved(web).iterdir())


def test_a_damaged_file_is_reported_and_left_alone(web):
    ident = chat(web, "hello")
    checkpoint, record = saved(web) / f"web-{ident}.checkpoint.json", saved(web) / f"{ident}.json"
    checkpoint.write_bytes(sealed.MARK + b"broken")
    web.post("new")
    model = web.model(reply("never"))
    web.post("open", id=ident)
    web.post("send", text="go on")
    state = web.done()
    assert "cannot be opened" in texts(state, "note")[-1] and model.seen == []
    assert checkpoint.read_bytes() == sealed.MARK + b"broken"
    web.post("new")
    record.write_bytes(b"{torn")
    got = listed(web)
    assert got["chats"] == [] and record.name in got["problems"][0]
    assert web.post("open", id=ident).status_code == 409
    for action in ("pin", "delete"):
        assert change(web, ident, action).status_code == 409
    assert record.read_bytes() == b"{torn" and checkpoint.exists()


# -- past chats ----------------------------------------------------------------------------------------------------------


def test_search_looks_in_titles_and_in_what_was_said(web):
    one, two = chat(web, "About Zebras", "stripes"), chat(web, "lease", "the Deposit is high")
    assert [c["id"] for c in listed(web, q="zEbRa")["chats"]] == [one]
    assert [c["id"] for c in listed(web, q="deposit")["chats"]] == [two]
    assert listed(web, q="giraffe")["chats"] == [] and len(listed(web, q="  ")["chats"]) == 2


def test_pin_and_rename_stay_after_the_next_save(web):
    one, two = chat(web, "one"), chat(web, "two")
    assert [c["id"] for c in listed(web)["chats"]] == [two, one]
    assert change(web, one, "pin").status_code == 200
    assert change(web, one, "rename", title="  My   lease ").status_code == 200
    assert [(c["title"], c["pinned"]) for c in listed(web)["chats"]] == [("My lease", True), ("two", False)]
    web.post("open", id=one)
    web.model(reply("again"))
    web.post("send", text="more")
    web.done()
    assert listed(web)["chats"][0]["title"] == "My lease" and listed(web)["chats"][0]["pinned"]
    assert change(web, one, "rename", title="open now").status_code == 200 and change(web, one, "unpin").status_code == 200
    agent_api._chat.save()
    assert ("open now", False) in [(c["title"], c["pinned"]) for c in listed(web)["chats"]]
    assert change(web, one, "rename", title=" ").status_code == 400 and change(web, one, "burn").status_code == 400
    assert change(web, "../x", "delete").status_code == 404


def test_delete_removes_one_chat_and_its_checkpoint(web):
    one, two = chat(web, "one"), chat(web, "two")
    assert change(web, two, "delete").status_code == 200           # the open chat
    assert web.state()["events"] == [] and web.state()["chat"] != two
    assert sorted(p.name for p in saved(web).iterdir()) == [f"{one}.json", f"web-{one}.checkpoint.json"]


# -- the schedule --------------------------------------------------------------------------------------------------------


class Clock:
    def __init__(self, *when):
        self.now = datetime(*when)

    def __call__(self):
        return self.now


@pytest.fixture
def plan(tmp_path):
    clock = Clock(2026, 12, 24, 8, 0)      # a Thursday
    made = schedule.Schedule(lambda: tmp_path / "schedule.json", clock)
    made.clock, made.ran = clock, []
    made.due = lambda: made.tick("f", lambda t: made.ran.append(clock.now) or True)
    return made


def run_for(plan, days, step=timedelta(minutes=30)):
    end = plan.clock.now + timedelta(days=days)
    while plan.clock.now < end:
        plan.due()
        plan.clock.now += step
    return [(m.day, m.hour, m.minute) for m in plan.ran]


@pytest.mark.parametrize("every, day, days", [
    ("daily", "", [24, 25, 26, 27, 28, 29, 30]), ("weekdays", "", [24, 25, 28, 29, 30]), ("weekly", "mon", [28]), ("once", "", [24]),
    ("once", "2026-12-26", [26]),
])
def test_each_schedule_type(plan, every, day, days):
    plan.add("f", "t", "do it", every, "09:00", day)
    assert run_for(plan, 7) == [(d, 9, 0) for d in days]
    assert plan.tasks("f")[0]["next"] == "" if every == "once" else plan.tasks("f")[0]["next"] > "2026-12-31"


def test_a_missed_task_runs_once_at_the_next_start(plan):
    plan.add("f", "t", "do it", "daily", "09:00")
    plan.clock.now = datetime(2027, 1, 3, 15, 0)      # Apex was closed for ten days
    assert plan.due() and not plan.due()
    assert plan.tasks("f")[0]["next"] == "2027-01-04T09:00" and len(plan.ran) == 1


def test_clock_changes(plan):
    plan.clock.now = datetime(2027, 3, 28, 0, 0)
    plan.add("f", "t", "do it", "daily", "02:30")
    plan.clock.now = datetime(2027, 3, 28, 3, 0)      # the clocks jumped from 02:00 to 03:00
    assert plan.due() and plan.tasks("f")[0]["next"] == "2027-03-29T02:30"
    plan.clock.now = datetime(2027, 3, 29, 2, 30)
    assert plan.due()
    plan.clock.now = datetime(2027, 3, 29, 2, 0)      # the hour comes again
    assert not plan.due()
    plan.clock.now = datetime(2027, 3, 29, 2, 30)
    assert not plan.due()


def test_a_busy_agent_makes_the_task_wait(plan):
    plan.add("f", "t", "do it", "once", "09:00")
    plan.clock.now = datetime(2026, 12, 24, 9, 0)
    assert not plan.tick("f", lambda t: False) and plan.tasks("f")[0]["next"] == "2026-12-24T09:00"
    assert not plan.tick("other folder", lambda t: True)
    assert plan.due() and not plan.due()


def test_pause_resume_run_delete_and_bad_input(plan):
    ident = plan.add("f", "", "  do it  ", "daily", "09:00")["id"]
    plan.change("f", ident, "pause")
    plan.clock.now = datetime(2026, 12, 26, 12, 0)
    assert not plan.due()
    plan.change("f", ident, "resume")                 # the paused days are not missed runs
    assert not plan.due() and plan.tasks("f")[0]["next"] == "2026-12-27T09:00"
    plan.change("f", ident, "run")
    assert plan.due() and plan.tasks("f")[0]["next"] == "2026-12-27T09:00"
    assert not plan.change("g", ident, "delete") and plan.change("f", ident, "delete") and plan.tasks("f") == []
    for every, at, day in (("hourly", "09:00", ""), ("daily", "9:00", ""), ("daily", "25:00", ""), ("weekly", "09:00", ""),
                           ("once", "09:00", "2020-01-01"), ("once", "09:00", "soon")):
        with pytest.raises(ValueError):
            plan.add("f", "t", "p", every, at, day)
    with pytest.raises(ValueError):
        plan.add("f", "t", " ", "daily", "09:00")


# -- the schedule on the page -----------------------------------------------------------------------------------------------

NEW = {"title": "morning", "prompt": "write the file", "every": "daily", "at": "09:00"}


def post(web, action, **body):
    return web.client.post(f"/ui/api/schedule/{action}", json=body, headers=PAGE)


def test_a_scheduled_run_waits_for_approval_and_for_a_free_agent(web, monkeypatch):
    ident = post(web, "add", **NEW).json()["id"]
    shown = web.client.get("/ui/api/schedule").json()["tasks"]
    assert [t["title"] for t in shown] == ["morning"] and "folder" not in shown[0]
    assert (auth.folder().parent / "schedule.json").read_bytes().startswith(sealed.MARK) == sealed.SEALED
    monkeypatch.setattr(agent_api, "APPROVAL_WAIT_S", 0.3)
    web.model(writes(), reply("refused"), writes(), reply("refused"))
    assert post(web, "run", id=ident).json() == {"ok": True, "started": True}
    assert web.asked()["tool"] == "write_file"
    assert post(web, "run", id=ident).json() == {"ok": True, "started": False}      # one run at a time
    state = web.done()
    assert not (web.folder / "out.txt").exists() and "Refused: write_file (no answer)" in texts(state, "note")
    assert listed(web)["chats"][0]["title"] == "morning"
    assert schedule_api.tick(8088)                    # it waited, and starts now as a new chat
    assert web.done()["chat"] != state["chat"] and not (web.folder / "out.txt").exists()
    assert post(web, "pause", id=ident).status_code == post(web, "resume", id=ident).status_code == 200
    assert post(web, "delete", id=ident).status_code == 200 and post(web, "delete", id=ident).status_code == 404
    assert post(web, "add", **{**NEW, "at": "soon"}).status_code == 400


def test_a_damaged_schedule_is_reported_and_left_alone(web):
    path = auth.folder().parent / "schedule.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"{torn")
    assert web.client.get("/ui/api/schedule").status_code == 409 and post(web, "add", **NEW).status_code == 400
    assert path.read_bytes() == b"{torn"


def test_every_new_route_refuses(web, monkeypatch):
    model = web.model()
    routes = [("GET", "/ui/api/schedule"), ("POST", f"{URL}/chat")]
    routes += [("POST", f"/ui/api/schedule/{a}") for a in ("add", "pause", "resume", "delete", "run")]
    body = {**NEW, "id": "0" * 12, "action": "pin"}
    key = dict(web.client.headers)
    del web.client.headers["authorization"]
    for method, path in routes:
        assert web.client.request(method, path, json=body, headers=PAGE).status_code == 401, path
    web.client.headers.update(key)
    for method, path in routes[1:]:
        for other in ({}, {"sec-fetch-site": "cross-site"}, {**PAGE, "x-apex-agent-id": "bot"}):
            assert web.client.request(method, path, json=body, headers=other).status_code == 403, path
    monkeypatch.setenv("APEX_AUTH", "off")
    for method, path in routes:
        assert web.client.request(method, path, json=body, headers=PAGE).status_code == 403, path
    assert not schedule_api.tick(8088) and model.seen == []
    assert not (auth.folder().parent / "schedule.json").exists()
