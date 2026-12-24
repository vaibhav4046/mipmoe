"""Faults found by the security review of 24 December: each test failed before its fix."""
import asyncio

import pytest

from apex_harness.agent.loop import Agent
from apex_harness.agent.permissions import PermissionEngine
from apex_harness.agent.terminal import printable
from apex_harness.agent.tools import ToolError, ToolRegistry
from tests.test_agent_live import Model, reply
from tests.test_chat_agent import web  # noqa: F401


@pytest.mark.parametrize("pattern", ["../*", "**/../../*", "C:/*", "/etc/*"])
def test_grep_cannot_read_outside_the_folder(tmp_path, pattern):
    folder = tmp_path / "work"
    folder.mkdir()
    (tmp_path / "token").write_text("secret-token\n", "utf-8")
    registry = ToolRegistry(folder, PermissionEngine("default"))
    with pytest.raises(ToolError, match="relative"):
        registry.call("grep", {"pattern": "secret", "glob": pattern})


def test_a_command_that_the_person_refused_is_not_done_another_way(tmp_path):
    command = "cat > x.txt << 'EOF'\nhi\nEOF"
    model = Model(reply(name="bash", args={"command": command}), reply("stopped"))
    agent = Agent(model, tmp_path, approver=lambda request: False, allow=("write_file",))
    model.agent = agent
    asyncio.run(agent.run("write it"))
    assert not (tmp_path / "x.txt").exists() and model.seen[1][-1]["content"].startswith("REFUSED")


def test_the_page_cannot_start_the_agent_when_the_key_is_off(web, monkeypatch):  # noqa: F811
    monkeypatch.setenv("APEX_AUTH", "off")
    assert web.client.post("/ui/api/agent/send", json={"text": "do it"}, headers={"sec-fetch-site": "same-origin"}).status_code == 403


def test_pages_cannot_be_framed(web):  # noqa: F811
    assert web.client.get("/ui/chat").headers["x-frame-options"] == "DENY"


def test_invisible_characters_are_shown_in_what_you_approve():
    for mark in "\u200c\u200d\ufe0f\u3164\u180e":
        assert mark not in printable(f"rm{mark}x")
