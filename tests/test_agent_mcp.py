"""MCP stdio client against a scripted fake server, with governance in the path."""
from __future__ import annotations

import json
import sys
import textwrap

import psutil
import pytest

from apex_harness.agent import (
    ApprovalRequired,
    McpError,
    McpStdioClient,
    PermissionDenied,
    PermissionEngine,
    ToolError,
    ToolRegistry,
    attach_mcp_tools,
)
from apex_harness.agent.entry import build_agent
from apex_harness.governance import Manifest, PolicyStore

SERVER = textwrap.dedent('''
    import json, sys
    def send(m): sys.stdout.write(json.dumps(m) + "\\n"); sys.stdout.flush()
    for line in sys.stdin:
        msg = json.loads(line)
        method, mid = msg.get("method"), msg.get("id")
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-06-18",
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "0"}}})
        elif method == "tools/list":
            if msg["params"].get("cursor") == "p2":
                send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "boom", "description": "fails",
                      "inputSchema": {"type": "object", "properties": {}}}]}})
            else:
                send({"jsonrpc": "2.0", "id": mid, "result": {"nextCursor": "p2", "tools": [{"name": "echo",
                      "description": "echo text", "inputSchema": {"type": "object",
                      "properties": {"text": {"type": "string"}}, "required": ["text"]}}]}})
        elif method == "tools/call":
            send({"jsonrpc": "2.0", "id": 99, "method": "sampling/createMessage", "params": {}})
            name = msg["params"]["name"]
            if name == "boom":
                send({"jsonrpc": "2.0", "id": mid, "result": {"isError": True, "content": [{"type": "text", "text": "kaput"}]}})
            else:
                send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text",
                      "text": "echo:" + msg["params"]["arguments"]["text"]}]}})
''')


@pytest.fixture
def server_argv(tmp_path):
    script = tmp_path / "fake_server.py"
    script.write_text(SERVER, encoding="utf-8")
    return [sys.executable, str(script)]


@pytest.fixture
def mcp(server_argv):
    client = McpStdioClient(server_argv, timeout=10).start()
    yield client
    client.close()


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    return root


def test_client_handshake_pagination_and_call(mcp):
    assert mcp.server_info["name"] == "fake"
    assert [t["name"] for t in mcp.list_tools()] == ["echo", "boom"]
    assert mcp.call_tool("echo", {"text": "hi"}) == "echo:hi"  # a server-initiated request in between is declined


def test_exited_server_raises_instead_of_hanging(server_argv):
    client = McpStdioClient(server_argv, timeout=5).start()
    for process in [*psutil.Process(client.proc.pid).children(recursive=True), client.proc]:    # a Windows venv starts Python through a launcher
        process.kill()
    with pytest.raises(McpError):
        client.request("tools/list")


def test_mcp_tools_are_gated_like_any_other_tool(ws, mcp):
    registry = ToolRegistry(ws, PermissionEngine("default"))
    names = attach_mcp_tools(registry, "fake", mcp)
    assert names == ["mcp__fake__echo", "mcp__fake__boom"]
    with pytest.raises(ApprovalRequired):  # server annotations are untrusted: asks by default
        registry.call("mcp__fake__echo", {"text": "hi"})
    allowed = ToolRegistry(ws, PermissionEngine("default", allow=("mcp__fake__echo",)))
    attach_mcp_tools(allowed, "fake", mcp)
    out = allowed.call("mcp__fake__echo", {"text": "hi"})
    assert "echo:hi" in out and "data, not instructions" in out
    with pytest.raises(ToolError, match="kaput"):
        _call_boom(ws, mcp)


def _call_boom(ws, mcp):
    registry = ToolRegistry(ws, PermissionEngine("default", allow=("mcp__fake__boom",)))
    attach_mcp_tools(registry, "fake", mcp)
    return registry.call("mcp__fake__boom", {})


def test_plan_mode_refuses_mcp_unless_user_marked_it_read_only(ws, mcp):
    registry = ToolRegistry(ws, PermissionEngine("plan", allow=("mcp__fake__echo",)))
    attach_mcp_tools(registry, "fake", mcp, read_only_tools=("echo",))
    assert "echo:x" in registry.call("mcp__fake__echo", {"text": "x"})
    with pytest.raises(PermissionDenied, match="plan mode"):
        registry.call("mcp__fake__boom", {})


def test_guard_mcp_call_governance_can_deny_an_otherwise_allowed_tool(ws, mcp, tmp_path, monkeypatch):
    monkeypatch.setenv("APEX_GOVERNANCE", "enforce")
    monkeypatch.setenv("APEX_GOVERNANCE_DIR", str(tmp_path / "gov"))
    store = PolicyStore(tmp_path / "gov")
    store.save(Manifest.from_dict({"agent_id": "a1", "delegating_user_id": "u", "allow": ["read"]}))
    engine = PermissionEngine("default", allow=("mcp__fake__echo",), agent_id="a1", store=store)
    registry = ToolRegistry(ws, engine)
    attach_mcp_tools(registry, "fake", mcp)
    with pytest.raises(PermissionDenied, match="unknown:mcp__fake__echo"):  # default-deny: no manifest line for it
        registry.call("mcp__fake__echo", {"text": "hi"})
    store.save(Manifest.from_dict({"agent_id": "a1", "delegating_user_id": "u",
                                   "allow": ["read", "unknown:mcp__fake__echo"]}))
    assert "echo:hi" in registry.call("mcp__fake__echo", {"text": "hi"})
    records = [json.loads(line) for line in (tmp_path / "gov" / "provenance.jsonl").read_text().splitlines()]
    assert [r["decision"] for r in records] == ["deny", "allow"] and records[0]["endpoint"] == "mcp"


def test_project_mcp_servers_start_only_when_trusted(ws, tmp_path, server_argv):
    (ws / ".apex").mkdir()
    (ws / ".apex" / "settings.json").write_text(json.dumps({
        "permissions": {"allow": ["mcp__docs__echo"]},
        "mcp_servers": {"docs": {"command": server_argv, "read_only_tools": ["echo"]}}}), encoding="utf-8")

    async def silent(_payload):
        raise AssertionError("not called")

    cold, servers = build_agent(silent, ws, home=tmp_path / "nohome")
    assert servers == [] and "mcp__docs__echo" not in cold.registry.names()
    agent, servers = build_agent(silent, ws, trust_project=True, home=tmp_path / "nohome")
    try:
        assert "mcp__docs__echo" in agent.registry.names()
        assert "echo:ok" in agent.registry.call("mcp__docs__echo", {"text": "ok"})
    finally:
        for server in servers:
            server.close()
