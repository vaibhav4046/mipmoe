"""MCP stdio surface for the browser tool, driven by FakeDriver."""
import io
import json

import pytest

from apex_harness.browser import BrowserTool, Element, FakeDriver, FakePage
from apex_harness.browser import mcp as browser_mcp
from apex_harness.governance import PolicyStore, ProvenanceLog

HOME = "http://127.0.0.1:3000/"


@pytest.fixture
def tool(tmp_path):
    driver = FakeDriver(pages={HOME: FakePage(HOME, "T", "hi", (Element("e1", "textbox", "Password", input_type="password"),))})
    return BrowserTool(driver, store=PolicyStore(tmp_path / "g"), log=ProvenanceLog(tmp_path / "g" / "p.jsonl"))


def _call(tool, name, **arguments):
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    result = browser_mcp.dispatch(tool, msg)["result"]
    return result["isError"], json.loads(result["content"][0]["text"])


def test_tools_list_names():
    names = {t["name"] for t in browser_mcp.tool_specs()}
    assert names == {f"browser_{n}" for n in ("navigate", "read", "snapshot", "find", "click", "type", "screenshot", "tabs", "download")}
    assert all(t["inputSchema"]["additionalProperties"] is False for t in browser_mcp.tool_specs())


def test_navigate_read_and_refusals_over_mcp(tool):
    assert _call(tool, "browser_navigate", url=HOME)[0] is False
    err, payload = _call(tool, "browser_read")
    assert not err and payload["untrusted"] is True
    err, payload = _call(tool, "browser_type", ref="e1", text="pw")
    assert err and payload["refused"] and "password" in payload["reason"]
    err, payload = _call(tool, "browser_navigate", url="file:///etc/passwd")
    assert err and payload["refused"]


def test_bad_arguments_and_unknown_tool(tool):
    assert _call(tool, "browser_navigate")[0] is True
    assert _call(tool, "browser_navigate", url=HOME, extra=1)[0] is True
    assert "unknown tool" in _call(tool, "browser_rm")[1]["reason"]


def test_stdio_roundtrip(tool):
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "nope"},
    ]
    out = io.StringIO()
    browser_mcp.serve_stdio(tool, io.StringIO("\n".join(json.dumps(m) for m in lines) + "\nnot json\n"), out)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [r.get("id") for r in replies] == [1, 2, 3, None]  # notification gets no reply
    assert replies[1]["result"]["tools"] and replies[2]["error"]["code"] == -32601 and replies[3]["error"]["code"] == -32700
