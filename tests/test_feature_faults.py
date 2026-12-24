"""Faults that a hostile first run found in schedules, the library, models, the swarm and the browser tool.

No engine, no model, no network and no real browser.
"""
# ruff: noqa: F811 - `project` is the fixture of test_swarm_team
from __future__ import annotations

import argparse
import asyncio
import os
import socket
import stat
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from apex_harness import library, library_learn, library_scout, library_sources, registry, schedule, setup_wizard
from apex_harness.agent import web
from apex_harness.browser import BrowserTool, Element, FakeDriver, FakePage, mcp, safety
from apex_harness.browser.driver import PlaywrightDriver
from apex_harness.governance import PolicyStore, ProvenanceLog
from apex_harness.swarm.workspace import TeamWorkspace, WorkspaceError
from tests.test_swarm_team import GOOD, PLAN, Model, call, project, say, team  # noqa: F401 - project is a fixture

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("APEX_HOME", str(tmp_path / "home"))


# -- install ------------------------------------------------------------------------------------------------------------


def test_the_app_imports_without_tomllib_as_on_python_3_10():
    code = ("import sys\ntry:\n    import tomllib as reader\nexcept ImportError:\n    import tomli as reader\n"      # the child may be 3.10
            "sys.modules['tomli'] = reader\nsys.modules['tomllib'] = None\nimport apex_harness.server.app")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-600:]


def test_setup_counts_the_part_of_a_download_that_is_here(tmp_path, monkeypatch):
    from huggingface_hub._local_folder import get_local_download_paths

    monkeypatch.setattr(setup_wizard, "SPARE_DISK_GIB", 0.0)
    part = get_local_download_paths(tmp_path, "m.gguf").incomplete_path("abc")
    part.write_bytes(b"x" * 60)
    choice = setup_wizard.Choice("m", "M", "q", 100 / setup_wizard.GIB, None, False, tmp_path / "m.gguf")
    machine = setup_wizard.Machine(16.0, 50 / setup_wizard.GIB)
    setup_wizard._get_model(choice, machine, argparse.Namespace(dry_run=True, yes=False))      # 40 bytes are still to come


# -- scheduled tasks ----------------------------------------------------------------------------------------------------


def test_a_task_that_cannot_start_is_not_lost(tmp_path):
    now = [datetime(2026, 12, 24, 8, 0)]
    plan = schedule.Schedule(lambda: tmp_path / "s.json", lambda: now[0])
    plan.add("f", "t", "do it", "once", "09:00")
    now[0] = datetime(2026, 12, 24, 9, 0)

    def fails(_task):
        raise OSError("disk full")

    with pytest.raises(OSError):
        plan.tick("f", fails)
    assert plan.tasks("f")[0]["next"] == "2026-12-24T09:00"


# -- library ------------------------------------------------------------------------------------------------------------


def test_a_web_error_is_not_reported_as_a_missing_file(monkeypatch):
    def busy(url):
        raise web.WebError("raw.githubusercontent.com: HTTP 429")

    monkeypatch.setattr(library_sources, "commit_of", lambda repo, ref: "a" * 40)
    monkeypatch.setattr(library_sources, "get", busy)
    with pytest.raises(ValueError, match="429"):
        library_learn.read_source("https://github.com/o/r")


def test_a_manifest_with_null_does_not_break_the_search_words(tmp_path):
    (tmp_path / "package.json").write_text('{"dependencies": null}', encoding="utf-8")
    (tmp_path / "main.py").write_text("", encoding="utf-8")
    assert library_scout.topics([tmp_path]) == ["python"]


def test_the_main_skill_file_comes_before_a_nested_one(tmp_path):
    (tmp_path / "Examples").mkdir()
    (tmp_path / "Examples" / "SKILL.md").write_text("nested", encoding="utf-8")
    (tmp_path / "SKILL.md").write_text("main", encoding="utf-8")
    assert library._local_files(tmp_path)[0][0] == ("SKILL.md", "main")


# -- models -------------------------------------------------------------------------------------------------------------


def test_two_files_of_one_repository_stay_two_models(monkeypatch):
    from fastapi.responses import JSONResponse

    from apex_harness.server import models_api

    names = ["Q4/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf", "Q8/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
             "Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf"]
    facts = {"revision": "a" * 40, "licence": "mit", "arch": "qwen3moe", "context": 4096, "params_b": 30.0,
             "files": [{"file": n, "files": [{"path": n, "size_bytes": 10, "sha256": "b" * 64}]} for n in names]}
    monkeypatch.setattr(models_api.hf, "look", lambda repo, revision: facts)
    monkeypatch.setattr(models_api.setup_wizard, "look", lambda *a: setup_wizard.Machine(16.0, 100.0))
    monkeypatch.setattr(models_api, "_get", lambda *a: JSONResponse({"ok": True}))
    body = {"address": "https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "revision": "a" * 40}
    for name in [*names, names[0]]:      # the first one again: it replaces itself only
        assert models_api._add({**body, "file": name}).status_code == 200
    added = registry.added()
    assert sorted(e["variants"][0]["files"][0]["path"] for e in added) == sorted(names)
    assert len({e["id"] for e in added}) == 3


# -- swarm --------------------------------------------------------------------------------------------------------------


def test_work_on_a_file_that_the_plan_spells_in_another_case_is_kept(tmp_path):
    folder = tmp_path / "p"
    folder.mkdir()
    (folder / "README.md").write_text("old\n", encoding="utf-8")
    space = TeamWorkspace(folder, tmp_path / "run")
    space.create()
    copy = space.part("p1")
    (copy / "README.md").write_text("new\n", encoding="utf-8")
    assert space.collect(copy, ["readme.md"]) == (["README.md"], [])


def test_apply_changes_all_files_or_none(tmp_path):
    folder = tmp_path / "p"
    folder.mkdir()
    for name in ("a.txt", "b.txt"):
        (folder / name).write_text("old\n", encoding="utf-8")
    space = TeamWorkspace(folder, tmp_path / "run")
    space.create()
    copy = space.part("p1")
    for name in ("a.txt", "b.txt"):
        (copy / name).write_text("new\n", encoding="utf-8")
    space.collect(copy, ["a.txt", "b.txt"])
    os.chmod(folder / "b.txt", stat.S_IREAD)      # another program holds it
    try:
        with pytest.raises(WorkspaceError, match="nothing was applied"):
            space.apply()
        assert (folder / "a.txt").read_text(encoding="utf-8") == "old\n"
    finally:
        os.chmod(folder / "b.txt", stat.S_IREAD | stat.S_IWRITE)
    assert space.apply() == ["a.txt", "b.txt"]


def test_an_unknown_error_in_a_worker_fails_its_part_only(project):
    def worker(messages):
        if "a.py" in messages[1]["content"]:
            raise RuntimeError("boom")
        return say("done") if messages[-1]["role"] == "tool" else call("write_file", path="b.py", content="y = 2\n")

    run = team(project, Model(PLAN, say("ok"), GOOD, say("ok"), worker=worker), check="")
    state = asyncio.run(run.run())
    assert [t["state"] for t in state["tasks"]] == ["failed", "done"] and state["state"] == "done"


def test_an_unknown_error_never_leaves_the_team_at_work(project):
    def broken(_role):
        raise RuntimeError("boom")

    run = team(project, Model())
    run._client = broken
    state = asyncio.run(run.run())
    assert state["state"] == "failed" and "boom" in state["report"] and run.engine.used[-1] == "stop"


def test_stop_before_the_run_begins_is_not_ignored(project):
    run = team(project, Model(PLAN, say("ok"), GOOD, say("ok")))
    run.stop()
    assert asyncio.run(run.run())["state"] == "stopped"


# -- browser tool -------------------------------------------------------------------------------------------------------


def _tool(tmp_path, approver=None):
    page = "http://localhost:3000/"
    driver = FakeDriver(pages={page: FakePage(page, "t", "", (
        Element("e1", "textbox", "Zip", input_type="text"),
        Element("e2", "button", "Continue", text="Continue Place order"),
        Element("e3", "button", "Place​ order"),
    ))})
    tool = BrowserTool(driver, store=PolicyStore(tmp_path / "gov"), log=ProvenanceLog(tmp_path / "gov" / "p.jsonl"),
                       approver=approver, probe=lambda origin: False)
    assert tool.navigate(page)["ok"]
    return tool, driver


@pytest.mark.parametrize("name,arguments", [("browser_type", {"ref": "e1", "text": 94103}), ("browser_type", ["e1", "x"]),
                                            ("browser_click", 5)])
def test_a_wrong_argument_type_is_an_error_not_a_crash(tmp_path, name, arguments):
    tool, driver = _tool(tmp_path)
    assert mcp.call_tool(tool, name, arguments)["isError"]
    assert not [c for c in driver.calls if c[0] in ("type", "click")]


@pytest.mark.parametrize("ref", ["e2", "e3"])
def test_a_payment_button_is_refused_whatever_its_label(tmp_path, ref):
    asked = []
    tool, driver = _tool(tmp_path, approver=lambda *a: asked.append(a) or True)
    result = tool.click(ref)
    assert result["refused"] and "payment" in result["reason"] and not asked and ("click", ref) not in driver.calls


def test_a_download_never_writes_over_a_file_or_to_a_device(tmp_path):
    driver = object.__new__(PlaywrightDriver)
    bodies = iter([b"first", b"second", b"third"])
    reply = lambda url, **kw: SimpleNamespace(status=200, headers={}, body=lambda: next(bodies))  # noqa: E731
    driver._context, driver._allow, driver._proxy = SimpleNamespace(request=SimpleNamespace(get=reply)), lambda url: True, None
    one = driver.download("https://a.example/report.pdf", tmp_path)
    two = driver.download("https://b.example/report.pdf", tmp_path)
    three = driver.download("https://c.example/nul", tmp_path)
    assert one != two and one.read_bytes() == b"first" and two.read_bytes() == b"second"
    assert three.is_file() and three.read_bytes() == b"third"


# -- reported by another tester ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("python", [sys.executable.replace("\\", "/"), sys.executable])
@pytest.mark.parametrize("code", ["print('R'+'AN')", "print('R'+'AN', [0, 1][1:])"])      # a rule reads [1:] as a set
def test_a_worker_may_run_the_check_and_nothing_added_to_it(project, python, code):
    check = f'"{python}" -c "{code}"'
    commands, results = [check + " --pastebin=all", check], []

    def worker(messages):
        if messages[-1]["role"] == "tool":
            results.append(messages[-1]["content"])
        return call("bash", command=commands[len(results)]) if len(results) < 2 else say("done")

    plan = call("submit_plan", parts=[{"title": "one", "prompt": "run the check of the project now", "files": ["a.py"]}])
    asyncio.run(team(project, Model(plan, say("ok"), GOOD, say("ok"), worker=worker), check=check).run())
    assert "RAN" not in results[0] and "RAN" in results[1], results


@pytest.mark.parametrize("address", ["2001:4860:1:2::5", "2001:4860:1:2::99"])      # this computer, then a device beside it
def test_the_browser_refuses_a_public_address_of_the_own_network(monkeypatch, address):
    mine = SimpleNamespace(address="2001:4860:1:2::5")
    monkeypatch.setattr(psutil, "net_if_addrs", lambda: {"eth": [mine]})
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, port, *a, **k: [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (address, 0, 0, 0))])
    with pytest.raises(safety.SafetyRefusal):
        safety.public_addresses("router.example")
