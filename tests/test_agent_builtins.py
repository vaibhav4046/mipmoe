"""Built-in subagents, the shell classifier's format rule, the chart tool and the --browser switch."""
from __future__ import annotations

import argparse
import asyncio
import json
import xml.etree.ElementTree as ET

import pytest

from apex_harness.agent import Agent, ApprovalRequired, PermissionDenied, PermissionEngine, ToolError, ToolRefused, ToolRegistry, load_subagents
from apex_harness.agent import entry
from apex_harness.agent.chart import chart_tool, render_svg
from apex_harness.agent.permissions import DESTRUCTIVE, READ
from apex_harness.agent.tools import classify_bash

SVG = "{http://www.w3.org/2000/svg}"


def call(name: str, **args) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


class Scripted:
    def __init__(self, *replies) -> None:
        self.replies, self.payloads = list(replies), []

    async def __call__(self, payload: dict) -> dict:
        self.payloads.append(json.loads(json.dumps(payload)))
        return {"choices": [{"message": self.replies.pop(0)}]}


async def silent(_payload):
    raise AssertionError("the model must not be called")


def say(text: str) -> dict:
    return {"role": "assistant", "content": text}


# -- built-in subagents ------------------------------------------------------

def test_task_tool_exists_without_project_files(tmp_path):
    agent = Agent(silent, tmp_path)
    assert {"explore", "review"} <= set(agent.subagents) and "task" in agent.registry.names()
    assert "explore" in agent.system_prompt()


def test_project_file_with_the_same_name_wins(tmp_path):
    folder = tmp_path / ".apex" / "agents"
    folder.mkdir(parents=True)
    (folder / "x.md").write_text("---\nname: explore\ndescription: mine\ntools: glob\n---\nMy explorer.\n", encoding="utf-8")
    specs = load_subagents(tmp_path)
    assert specs["explore"].description == "mine" and specs["explore"].tools == {"glob"}
    assert specs["review"].mode == "plan"


@pytest.mark.parametrize("name", ["explore", "review"])
def test_builtin_subagents_cannot_write_or_run_even_when_the_parent_can(tmp_path, name):
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    parent = Agent(silent, tmp_path, mode="acceptEdits", allow=("bash", "write_file", "edit_file"), approver=lambda _r: True)
    spec = parent.subagents[name]
    child = parent.registry.child(parent.engine.child(spec.mode), spec.tools, spec.disallowed)
    assert "alpha" in child.call("read_file", {"path": "a.txt"})
    for tool, args in (("write_file", {"path": "b.txt", "content": "x"}), ("edit_file", {"path": "a.txt", "old": "alpha", "new": "b"}),
                       ("bash", {"command": "python -c 1"}), ("bash", {"command": "rm a.txt"})):
        with pytest.raises(ToolRefused):
            child.call(tool, args)
    assert (tmp_path / "a.txt").read_text() == "alpha" and not (tmp_path / "b.txt").exists()


def test_builtin_explore_runs_end_to_end(tmp_path):
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    model = Scripted(call("task", subagent="explore", prompt="read a.txt"), call("read_file", path="a.txt"), say("a.txt:1 alpha"), say("done"))
    result = asyncio.run(Agent(model, tmp_path, mode="dontAsk").run("go"))
    assert result["result"] == "done"
    assert {t["function"]["name"] for t in model.payloads[1]["tools"]} == {"read_file", "glob", "grep"}


def test_a_deny_rule_covers_the_task_tool(tmp_path):
    model = Scripted(call("task", subagent="explore", prompt="look"), say("stopped"))
    result = asyncio.run(Agent(model, tmp_path, deny=("task(explore)",)).run("go"))
    assert result["result"] == "stopped" and "deny rule" in result["permission_denials"][0]["reason"]


@pytest.mark.parametrize("arguments", ["[1]", '"x"', "3", "null", "true"])
def test_task_with_arguments_that_are_not_an_object_is_a_tool_error(tmp_path, arguments):
    agent = Agent(silent, tmp_path)
    text, failed = asyncio.run(agent._execute({"function": {"name": "task", "arguments": arguments}}))
    assert failed and "must be an object" in text


# -- shell classifier ------------------------------------------------------------

@pytest.mark.parametrize("command", [
    "ruff format", "ruff format .", "python -m ruff format apex", "npm run format", "npm run format -- --check", "git log --format=%H",
    "git log --format=%h -5", "dart format lib", "Get-Date | Format-Table", "cargo run --bin format-check"])
def test_code_formatters_are_not_destructive(command):
    assert classify_bash(command).level != DESTRUCTIVE


@pytest.mark.parametrize("command", [
    "format D:", "format d: /q /y", "FORMAT E: /FS:NTFS", "format.com d:", "echo y | format d:", "echo y|format d: /q", "cd x && format d:",
    "cd x; format d:", "cmd /c format d:", 'cmd /c "format d: /q"', r"C:\Windows\System32\format.com d:", "start /wait format d:", "call format d:",
    "format /q d:", r"format \\?\Volume{1234}", "Format-Volume -DriveLetter D", "echo a\nformat d:", "(format d:)", "format d:/q",
    "ruff format . && format d:", "rm x", "mkfs.ext4 /dev/sda1"])
def test_the_disk_format_command_is_still_destructive(command):
    assert classify_bash(command).level == DESTRUCTIVE


def test_git_log_format_does_not_ask():
    assert classify_bash("git log --oneline").level == READ


# -- chart ------------------------------------------------------------------------

BARS = {"type": "bar", "title": "Speed", "labels": ["a", "b"], "series": [{"name": "s1", "values": [1, -2.5]}, {"name": "s2", "values": [3, 4]}]}


def test_chart_kinds_are_valid_svg():
    bars = ET.fromstring(render_svg(BARS))
    assert len(bars.findall(f".//{SVG}path[@class='bar']")) == 4
    line = ET.fromstring(render_svg({"type": "line", "title": "T", "series": [{"name": "x", "points": [[0, 1], [1, 5], [2, 3]]}]}))
    assert len(line.findall(f".//{SVG}path[@class='line']")) == 1
    dots = ET.fromstring(render_svg({"type": "scatter", "title": "T", "series": [{"name": "x", "points": [[0, 1], [1, 1]]}]}))
    assert len(dots.findall(f".//{SVG}circle")) == 2
    flat = render_svg({"type": "line", "title": "T", "labels": ["a"], "series": [{"name": "x", "values": [0]}]})
    assert "nan" not in flat.lower() and "inf" not in flat.lower()


def test_chart_escapes_every_text():
    evil = '</text><script>alert(1)</script>"\'&\x00'
    svg = render_svg({"type": "bar", "title": evil, "x_label": evil, "y_label": evil, "labels": [evil],
                      "series": [{"name": evil, "values": [1]}, {"name": evil, "values": [2]}]})
    root = ET.fromstring(svg)
    assert "<script" not in svg and not [e for e in root.iter() if e.tag.endswith("script")]


@pytest.mark.parametrize("bad", [
    {"type": "pie"}, {"series": []}, {"series": "x"}, {"series": [{"name": "a", "values": ["x"]}]}, {"series": [{"name": "a", "values": [float("nan")]}]},
    {"series": [{"name": "a", "values": [True]}]}, {"series": [{"name": "a", "values": [1, 2, 3]}]}, {"series": [{"name": "a", "values": [1, 2]}] * 9},
    {"series": [{"name": "a", "values": [10**400, 1]}]}, {"series": [None]}, {"labels": None}])
def test_chart_rejects_bad_data(bad):
    with pytest.raises(ToolError):
        render_svg({**BARS, **bad})


def _charts(tmp_path, mode="acceptEdits", **kw):
    registry = ToolRegistry(tmp_path, PermissionEngine(mode, **kw))
    registry.register(chart_tool(registry))
    return registry


def test_chart_writes_inside_the_workspace_and_rewinds(tmp_path):
    registry = _charts(tmp_path)
    assert "out/a.svg" in registry.call("chart", {**BARS, "path": "out/a.svg"})
    assert (tmp_path / "out" / "a.svg").read_text(encoding="utf-8").startswith("<svg")
    registry.rewind()
    assert not (tmp_path / "out" / "a.svg").exists()


def test_chart_has_the_same_permission_class_as_write(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    with pytest.raises(ApprovalRequired):
        _charts(root, "default").call("chart", {**BARS, "path": "a.svg"})
    with pytest.raises(PermissionDenied, match="plan mode"):
        _charts(root, "plan").call("chart", {**BARS, "path": "a.svg"})
    for path in (str(tmp_path / "out.svg"), ".git/a.svg"):       # outside, protected: a human must approve
        with pytest.raises(ApprovalRequired):
            _charts(root, allow=("chart",)).call("chart", {**BARS, "path": path})
    for path in ("../a.svg", "a.py", "a.svg:x", ""):
        with pytest.raises(ToolError):
            _charts(root).call("chart", {**BARS, "path": path})
    assert not (tmp_path / "out.svg").exists() and not (tmp_path / "a.svg").exists()


# -- wiring -----------------------------------------------------------------------

def test_build_agent_has_web_and_chart_tools_but_no_browser(tmp_path):
    agent, servers = entry.build_agent(silent, tmp_path, home=tmp_path)
    assert {"web_fetch", "web_search", "chart", "task"} <= set(agent.registry.names())
    assert servers == [] and not [n for n in agent.registry.names() if "browser" in n]


def test_browser_flag_without_playwright_names_both_install_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("apex_harness.browser.driver.playwright_available", lambda: False)
    monkeypatch.setattr(entry, "backend_context_tokens", lambda _url: None)
    root = argparse.ArgumentParser()
    entry.register(root.add_subparsers(dest="command"))
    args = root.parse_args(["agent", "-p", "hi", "--browser", "--base-url", "http://127.0.0.1:9/v1", "--workspace", str(tmp_path)])
    assert args.func(args) == 1
    err = capsys.readouterr().err
    assert "pip install -e .[browser]" in err and "playwright install chromium" in err


def test_browser_setting_counts_only_from_a_trusted_file(tmp_path):
    from apex_harness.agent import load_settings
    (tmp_path / ".apex").mkdir()
    (tmp_path / ".apex" / "settings.json").write_text('{"browser": true}', encoding="utf-8")
    assert load_settings(tmp_path).browser is False
    assert load_settings(tmp_path, trust_project=True).browser is True


def test_browser_flag_attaches_the_server_and_ignores_workspace_modules(tmp_path, monkeypatch):
    monkeypatch.setattr("apex_harness.browser.driver.playwright_available", lambda: True)
    monkeypatch.setenv("APEX_WORK_DIR", str(tmp_path / "work"))
    (tmp_path / "json.py").write_text("raise SystemExit('workspace code ran')", encoding="utf-8")
    agent, servers = entry.build_agent(silent, tmp_path, home=tmp_path / "nohome", browser=True, mode="dontAsk")
    try:
        assert "mcp__browser__browser_click" in agent.registry.names()
        with pytest.raises(PermissionDenied):
            agent.registry.call("mcp__browser__browser_click", {"ref": "e1"})
        with pytest.raises(ToolError, match="Apex"):       # refused by the server before any browser starts
            agent.registry.call("mcp__browser__browser_navigate", {"url": "http://localhost:8088/ui/"})
    finally:
        for server in servers:
            server.close()
