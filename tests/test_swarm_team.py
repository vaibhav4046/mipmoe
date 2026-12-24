"""The planner and worker team, with scripted models and real Git in temporary folders."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys

import pytest

from apex_harness.agent.tools import ToolError
from apex_harness.daemon.engine import EngineError, EngineSwitch
from apex_harness.swarm.team import Part, Team, check_plan, default_check, read_parts
from apex_harness.swarm.workspace import TeamWorkspace, WorkspaceError

PASS, FAIL = f'"{sys.executable}" -c "import a, b; assert a.x == 2 and b.y == 2"', f'"{sys.executable}" -c "raise SystemExit(3)"'


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def say(text):
    return {"role": "assistant", "content": text}


def part(path, new, **extra):
    return {"title": f"change {path}", "prompt": f"EDIT {path} so that it reads {new}", "files": [path], **extra}


class Engine:
    url = "http://127.0.0.1:1"

    def __init__(self):
        self.mode, self.used = None, []

    def use(self, mode):
        if mode != self.mode:
            self.used.append(mode)
        self.mode = mode

    def stop(self):
        self.used.append("stop")
        self.mode = None


class Model:
    """The planner answers from a script. A worker does what its instruction says: write the file, then report."""

    def __init__(self, *planner, worker=None):
        self.planner, self.worker, self.live, self.peak, self.payloads = list(planner), worker, 0, 0, []

    def __call__(self, role):
        async def planner(payload):
            self.payloads.append(payload)
            # A run stops as soon as its answer is taken, so it can end with or without asking for the "ok" that follows.
            if payload["messages"][-1]["role"] != "tool" and self.planner[0] == say("ok"):
                self.planner.pop(0)
            return {"choices": [{"message": self.planner.pop(0)}], "usage": {"completion_tokens": 5}}

        async def worker(payload):
            self.live += 1
            self.peak = max(self.peak, self.live)
            await asyncio.sleep(0.3)      # longer than it takes Git to make the next copy
            self.live -= 1
            # the file tools want a file read before it is replaced; the script below does not see that first read
            sent = payload["messages"]
            messages = [m for m in sent if m.get("tool_call_id") != "first" and not any(c["id"] == "first" for c in m.get("tool_calls") or [])]
            if self.worker:
                message = self.worker(messages)
            elif messages[-1]["role"] == "tool":
                message = say("done")
            else:
                words = messages[-1]["content"].split("\n")[0].split(" ", 6)
                message = call("write_file", path=words[1], content=words[6] + "\n")
            wanted = (message.get("tool_calls") or [{}])[0].get("function", {})
            if wanted.get("name") == "write_file" and not any(m.get("tool_call_id") == "first" for m in sent):
                message = call("read_file", path=json.loads(wanted["arguments"])["path"])
                message["tool_calls"][0]["id"] = "first"
            return {"choices": [{"message": message}], "usage": {"completion_tokens": 10}}

        return planner if role == "planner" else worker


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "a.py").write_text("x = 1\n")
    (folder / "b.py").write_text("y = 1\n")
    return folder


def team(project, model, **kw):
    kw.setdefault("check", PASS)
    return Team("make both 2", project, run_root=project.parent / "runs", worker="fast", slots=kw.pop("slots", 4), engine=Engine(), client=model, **kw)


PLAN = call("submit_plan", parts=[part("a.py", "x = 2"), part("b.py", "y = 2")])
GOOD = call("submit_review", ok=True, summary="both are 2")


def test_a_team_plans_works_in_parallel_checks_reviews_and_waits_for_apply(project):
    model = Model(PLAN, say("ok"), GOOD, say("ok"))
    run = team(project, model)
    state = asyncio.run(run.run())
    assert state["state"] == "done" and state["check_ok"] is True, state
    assert model.peak == 2 and state["tok_s"] > 0
    assert [t["state"] for t in state["tasks"]] == ["done", "done"]
    assert "+x = 2" in run.snapshot(diff=True)["diff"] and "2 files changed" in state["report"]
    assert (project / "a.py").read_text() == "x = 1\n"                      # nothing yet
    assert sorted(run.apply()) == ["a.py", "b.py"]
    assert (project / "a.py").read_text() == "x = 2\n" and (project / "b.py").read_text() == "y = 2\n"
    assert json.loads((run.run_dir / "state.json").read_text("utf-8"))["applied"] is True
    assert not (project / ".git").exists() and run.engine.used[-1] == "stop"


def test_apply_refuses_when_the_user_changed_a_file_meanwhile(project):
    run = team(project, Model(PLAN, say("ok"), GOOD, say("ok")))
    asyncio.run(run.run())
    (project / "b.py").write_text("y = 'mine'\n")
    with pytest.raises(WorkspaceError, match="b.py changed in your folder"):
        run.apply()
    assert (project / "a.py").read_text() == "x = 1\n"                      # all or nothing


def test_a_worker_cannot_change_files_of_another_part(project):
    def worker(messages):
        if messages[-1]["role"] == "tool":
            return say("done: " + messages[-1]["content"])
        return call("write_file", path="b.py" if "EDIT a.py" in messages[-1]["content"] else "./b.py", content="y = 2\n")

    verdict = call("submit_review", ok=False, summary="a.py is unchanged")      # the first one is sent back: it names no fix
    run = team(project, Model(PLAN, say("ok"), verdict, verdict, say("ok"), worker=worker))
    state = asyncio.run(run.run())
    assert "your part may change only: a.py" in state["tasks"][0]["summary"]
    assert run.space.changes() == ["b.py"] and state["state"] == "failed" and "did not accept" in state["report"]


def test_a_failed_check_cannot_be_called_ok_and_leads_to_fixes(project):
    half = call("submit_plan", parts=[part("a.py", "x = 2")])
    fix = call("submit_review", ok=False, summary="b is still 1", fixes=[part("b.py", "y = 2")])
    model = Model(half, say("ok"), GOOD, fix, say("ok"), GOOD, say("ok"))
    state = asyncio.run(team(project, model).run())
    assert "the check fails, so ok cannot be true" in json.dumps(model.payloads)
    assert state["state"] == "done" and [t["id"] for t in state["tasks"]] == ["p1", "f1_1"]


def test_a_part_waits_for_the_part_it_needs_and_sees_its_result(project):
    seen = {}

    def worker(messages):
        text = next(m["content"] for m in messages if m["role"] == "user")
        if "EDIT b.py" in text and messages[-1]["role"] == "user":
            return call("read_file", path="a.py")
        if "EDIT b.py" in text and "1\tx" in messages[-1]["content"]:
            seen["a.py"] = messages[-1]["content"]
            return call("write_file", path="b.py", content="y = 2\n")
        return say("done") if messages[-1]["role"] == "tool" else call("write_file", path="a.py", content="x = 2\n")

    plan = call("submit_plan", parts=[part("a.py", "x = 2"), part("b.py", "y = 2", after=[1])])
    state = asyncio.run(team(project, Model(plan, say("ok"), GOOD, say("ok"), worker=worker)).run())
    assert state["state"] == "done" and "x = 2" in seen["a.py"]


def test_stop_leaves_the_folder_alone_and_stops_the_engine(project):
    async def scenario():
        run = team(project, Model(PLAN, say("ok"), worker=lambda m: call("read_file", path="a.py", limit=len(m))))
        task = asyncio.create_task(run.run())
        while run.state != "working":
            await asyncio.sleep(0.01)
        run.stop()
        return run, await task

    run, state = asyncio.run(scenario())
    assert state["state"] == "stopped" and run.engine.used[-1] == "stop" and (project / "a.py").read_text() == "x = 1\n"
    with pytest.raises(WorkspaceError):      # nothing was finished, so there is nothing to apply
        run.apply()
    with pytest.raises(WorkspaceError):
        run.apply()


def test_a_missing_model_is_reported_not_raised(project):
    run = team(project, Model())
    run.engine.use = lambda mode: (_ for _ in ()).throw(EngineError("the model of `fast` is missing"))
    state = asyncio.run(run.run())
    assert state["state"] == "failed" and "is missing" in state["report"] and "not changed" in state["report"]


@pytest.mark.parametrize("raw, message", [
    ([], "at least one"), ([{"prompt": "short", "files": ["a"]}], "complete instruction"),
    ([part("a.py", "x"), part("A.py", "x")], "put that work into one part"), ([part("../a.py", "x")], "not a relative path"),
    ([part("C:/a.py", "x")], "not a relative path"), ([part(".git/config", "x")], "not a relative path"), ([part("a.py", "x", after=[1])], "earlier parts"),
    ([part(f"{i}.py", "x") for i in range(9)], "at most 8"), ([{**part("a.py", "x"), "files": []}], "name the files")])
def test_a_bad_plan_is_sent_back_with_the_reason(raw, message):
    with pytest.raises(ToolError, match=message):
        read_parts(raw, "p")


def test_ignored_and_secret_files_are_not_copied(tmp_path):
    folder = tmp_path / "repo"
    (folder / "node_modules").mkdir(parents=True)
    for name in ("app.py", ".env", "secret.txt", "node_modules/x.js"):
        (folder / name).write_text("1")
    (folder / ".gitignore").write_text("secret.txt\n.env\n")
    plain = TeamWorkspace(folder, tmp_path / "r1")
    assert set(plain.create()) == {".gitignore", "app.py", "secret.txt"}     # not a repository: .env and node_modules stay out
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
    assert set(TeamWorkspace(folder, tmp_path / "r2").create()) == {".gitignore", "app.py"}


def test_whole_drives_and_the_home_folder_are_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("USERPROFILE" if os.name == "nt" else "HOME", str(tmp_path))
    for folder in (tmp_path, tmp_path.anchor, tmp_path / "missing"):
        with pytest.raises(WorkspaceError):
            TeamWorkspace(folder, tmp_path / "run")


def test_default_check_knows_common_projects(tmp_path):
    assert default_check(tmp_path) == ""
    (tmp_path / "package.json").write_text('{"scripts": {"test": "vitest"}}')
    assert default_check(tmp_path) == "npm test"
    (tmp_path / "test_a.py").write_text("")
    assert default_check(tmp_path) == "python -m pytest -q"


def test_the_engine_switch_never_touches_a_foreign_engine(monkeypatch, tmp_path):
    from apex_harness import backends, cli

    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    monkeypatch.setattr(cli, "resolve_path", lambda p: model)
    monkeypatch.setattr(backends.LlamaBackend, "health", lambda *a, **k: {"ok": True})
    started = []
    switch = EngineSwitch(popen=lambda *a, **k: started.append(a))
    with pytest.raises(EngineError, match="another engine already answers"):
        switch.use("fast")
    assert not started


def test_the_page_api_runs_one_team_and_needs_the_person_at_the_browser(project, monkeypatch, tmp_path):
    import time

    from fastapi.testclient import TestClient

    from apex_harness.server import app as api
    from apex_harness.server import swarm_api

    human = {"Sec-Fetch-Site": "same-origin"}
    monkeypatch.setenv("APEX_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setattr(swarm_api, "_team", None)
    model = Model(PLAN, say("ok"), GOOD, say("ok"))
    monkeypatch.setattr(swarm_api, "Team", lambda goal, folder, **kw: Team(goal, folder, **kw, slots=2, engine=Engine(), client=model))
    client = TestClient(api.app, base_url="http://127.0.0.1")
    body = {"goal": "make both 2", "folder": str(project), "check": PASS}
    assert client.get("/ui/api/swarm").json()["state"] == "idle"
    assert client.post("/ui/api/swarm/start", json=body).status_code == 403                     # another site or a script
    assert client.post("/ui/api/swarm/start", json={**body, "folder": "nowhere"}, headers=human).status_code == 400
    assert client.post("/ui/api/swarm/start", json=body, headers=human).status_code == 200
    assert client.post("/ui/api/swarm/start", json=body, headers=human).status_code == 409
    for _ in range(200):
        state = client.get("/ui/api/swarm").json()
        if state["state"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert state["state"] == "done" and "+x = 2" in state["diff"], state
    assert (project / "a.py").read_text() == "x = 1\n"
    assert client.post("/ui/api/swarm/apply", json={}, headers=human).json()["files"] == ["a.py", "b.py"]
    assert (project / "a.py").read_text() == "x = 2\n"


def test_the_adapter_for_apex_control_runs_in_the_background_and_keeps_the_whole_log(project, monkeypatch, tmp_path):
    import time

    from apex_harness import control

    monkeypatch.setenv("APEX_WORK_DIR", str(tmp_path / "work"))
    model = Model(PLAN, say("ok"), GOOD, say("ok"))
    monkeypatch.setattr(control, "Team", lambda goal, folder, **kw: Team(goal, folder, **kw, slots=2, engine=Engine(), client=model))
    remote = control.make_team(project, "make both 2", PASS)
    remote.start()
    lengths = []
    while remote.snapshot()["state"] not in ("done", "failed"):
        lengths.append(len(remote.snapshot()["log"]))
        time.sleep(0.05)
    state = remote.snapshot()
    assert state["state"] == "done" and "+x = 2" in state["diff"] and lengths == sorted(lengths)
    assert any("change a.py writes a.py" in line["text"] for line in state["log"])
    remote.apply()
    assert (project / "a.py").read_text() == "x = 2\n"


def test_a_reviewer_that_only_talks_is_held_to_the_tool_and_the_work_is_never_lost(project):
    model = Model(PLAN, say("ok"), say("all is well, I think"), GOOD, say("ok"))
    state = asyncio.run(team(project, model).run())
    forced = [p.get("tool_choice") for p in model.payloads]
    assert state["state"] == "done" and forced[-1] == {"type": "function", "function": {"name": "submit_review"}}
    model = Model(PLAN, say("ok"), say("fine"), say("fine"))
    run = team(project, model)
    state = asyncio.run(run.run())
    assert state["state"] == "failed" and "gave no verdict" in state["report"] and state["check_ok"] is True
    assert sorted(run.apply()) == ["a.py", "b.py"]


def test_a_plan_must_cover_every_new_file_that_the_goal_names():
    goal = "Part 1: temperature.py and test_temperature.py. Part 2: src/textstats.py. Keep calc.py, version 3.5 and e.g. this."
    half = [Part("p1", "a", "x", ["temperature.py", "test_temperature.py"])]
    with pytest.raises(ToolError, match="textstats.py"):
        check_plan(goal, half, ["calc.py"])
    check_plan(goal, [*half, Part("p2", "b", "x", ["src/textstats.py"])], ["calc.py"])
