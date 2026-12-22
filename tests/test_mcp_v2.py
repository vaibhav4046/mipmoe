"""MCP server v2: tool names and aliases, validation, confinement, stdio and HTTP."""
from __future__ import annotations

import base64
import http.client
import io
import json
import re
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from mipmoe import mcp_server as mcp
from mipmoe.agent.research import ANSWER_SYSTEM, PLAN_SYSTEM
from mipmoe.agent.skills import DISTIL_SYSTEM
from mipmoe.mcp_server import (
    HEADER_MISMATCH,
    INVALID_PARAMS,
    META_CAPABILITIES,
    META_SERVER,
    META_VERSION,
    METHOD_NOT_FOUND,
    MODERN_VERSION,
    PARSE_ERROR,
    UNSUPPORTED_VERSION,
    McpServer,
    make_http_server,
    serve_stdio,
    validate_arguments,
)

REPO = Path(__file__).resolve().parents[1]
V2_TOOLS = [
    "mipmoe_model_status", "mipmoe_spawn_swarm", "mipmoe_pager_1m_query",
    "mipmoe_code_verify", "mipmoe_deep_research", "mipmoe_skill_evolve",
]
LEGACY_TOOLS = ["models", "spawn_swarm", "pager_1m", "verify_edit"]
MODERN_META = {META_VERSION: MODERN_VERSION, META_CAPABILITIES: {}}
PASSING = [sys.executable, "-c", "raise SystemExit(0)"]
FAILING = [sys.executable, "-c", "raise SystemExit(2)"]
SKILL_REPLY = json.dumps(
    {"name": "verify-before-learning", "description": "Run the check before keeping a pattern.",
     "instructions": "1. Run the check.\n2. Keep the pattern only if it passes."}
)


def completion(content: str) -> dict:
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]}


class FakeClient:
    """Scripted chat client keyed on the system prompt; records every request."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def __call__(self, payload: dict) -> dict:
        self.calls.append(payload)
        system = payload["messages"][0]["content"]
        if system.startswith(PLAN_SYSTEM):
            return completion("How is the index written?")
        if system.startswith(ANSWER_SYSTEM):
            claims = [
                {"claim": "The index is written atomically.", "source": "S1",
                 "quote": "written atomically with a temporary file"},
                {"claim": "The index is compressed.", "source": "S1",
                 "quote": "compressed with zstd level 19"},
            ]
            return completion(json.dumps(claims))
        if system.startswith(DISTIL_SYSTEM):
            return completion(SKILL_REPLY)
        return completion("ok")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    files = {
        "alpha.py": "def parse(value):\n    return value\n",
        "dup.py": "x = 1\ny = 2\nx = 1\n",
        "docs/storage.md": "# Storage\n\nThe index is written atomically with a temporary file.\n",
    }
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    (tmp_path / "secret.txt").write_text("outside the workspace\n", encoding="utf-8")
    return root


@pytest.fixture
def client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def server(workspace: Path, client: FakeClient) -> McpServer:
    def swarm(prompts: list[str], max_tokens: int | None) -> dict:
        return {"results": [{"index": i, "text": p.upper()} for i, p in enumerate(prompts)],
                "max_tokens": max_tokens}

    return McpServer(workspace, chat_client=client, swarm=swarm, allow_check_commands=True)


def stdio(server: McpServer, messages: list) -> list[dict]:
    """Run messages through the stdio transport; every output line must be one JSON object."""
    lines = [m if isinstance(m, str) else json.dumps(m) for m in messages]
    out = io.StringIO()
    serve_stdio(server, io.StringIO("\n".join(lines) + "\n"), out)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def call(server: McpServer, name: str, arguments: dict | None = None) -> dict:
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": name, "arguments": arguments or {}}}
    (response,) = stdio(server, [request])
    assert response["id"] == 1 and "result" in response, response
    return response["result"]


def text_of(result: dict) -> str:
    return result["content"][0]["text"]


# --- tool list --------------------------------------------------------------


def test_stdio_handshake_and_paginated_tool_list(server: McpServer) -> None:
    responses = stdio(
        server,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-11-25", "capabilities": {}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {"cursor": "mipmoe-v2"}},
            {"jsonrpc": "2.0", "id": 4, "method": "ping"},
        ],
    )

    assert [r["id"] for r in responses] == [1, 2, 3, 4]  # the notification got no reply
    init = responses[0]["result"]
    assert init["protocolVersion"] == "2025-11-25"
    assert init["serverInfo"]["name"] == "mipmoe" and "tools" in init["capabilities"]
    first, second = responses[1]["result"], responses[2]["result"]
    assert [t["name"] for t in first["tools"]] == LEGACY_TOOLS
    assert first["nextCursor"] == "mipmoe-v2"
    assert [t["name"] for t in second["tools"]] == V2_TOOLS
    assert "nextCursor" not in second
    assert responses[3]["result"] == {}


def test_v2_listing_shows_only_the_new_names(workspace: Path) -> None:
    server = McpServer(workspace, tool_listing="v2")
    (listed, bad_cursor) = stdio(
        server,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"cursor": "zzz"}},
        ],
    )

    assert [t["name"] for t in listed["result"]["tools"]] == V2_TOOLS
    assert "nextCursor" not in listed["result"]
    assert bad_cursor["error"]["code"] == INVALID_PARAMS
    with pytest.raises(ValueError):
        McpServer(workspace, tool_listing="everything")


def test_every_tool_has_a_valid_name_description_and_schema(server: McpServer) -> None:
    pages = stdio(
        server,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"cursor": "mipmoe-v2"}},
        ],
    )
    tools = pages[0]["result"]["tools"] + pages[1]["result"]["tools"]

    assert len(tools) == 10
    for tool in tools:
        assert re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", tool["name"])
        assert tool["description"]
        assert tool["inputSchema"]["type"] == "object"
        assert tool["inputSchema"]["additionalProperties"] is False
    aliases = {t["name"]: t["description"] for t in pages[0]["result"]["tools"]}
    assert aliases["pager_1m"].endswith("(alias of mipmoe_pager_1m_query)")


# --- one call per tool, over stdio framing ----------------------------------


@pytest.mark.parametrize("name", ["mipmoe_model_status", "models"])
def test_model_status(server: McpServer, name: str) -> None:
    result = call(server, name)

    assert "isError" not in result
    assert "qwen4-35b-a3b" in text_of(result) and "ctx=" in text_of(result)


@pytest.mark.parametrize("name", ["mipmoe_spawn_swarm", "spawn_swarm"])
def test_spawn_swarm_uses_the_injected_scheduler(server: McpServer, name: str) -> None:
    result = call(server, name, {"prompts": ["one", "two"], "max_tokens": 8})

    assert json.loads(text_of(result)) == {
        "results": [{"index": 0, "text": "ONE"}, {"index": 1, "text": "TWO"}], "max_tokens": 8,
    }


def test_spawn_swarm_failure_is_a_tool_error(workspace: Path) -> None:
    def down(prompts: list[str], max_tokens: int | None) -> dict:
        raise RuntimeError("backend http://127.0.0.1:1 unreachable")

    result = call(McpServer(workspace, swarm=down), "mipmoe_spawn_swarm", {"prompts": ["x"]})

    assert result["isError"] is True
    assert text_of(result) == "RuntimeError: backend http://127.0.0.1:1 unreachable"


@pytest.mark.parametrize("name", ["mipmoe_pager_1m_query", "pager_1m"])
def test_pager_query_returns_plan_and_source(server: McpServer, workspace: Path, name: str) -> None:
    result = call(server, name, {"repo": ".", "query": "parse"})
    summary, plan_json, context = text_of(result).split("\n", 2)
    plan = json.loads(plan_json)

    assert summary.startswith("pager_1m: mode virtual-1m, 1 symbols in 1 files")
    assert plan["mode"] == "virtual-1m" and plan["hot_window_tokens"] == 32768
    assert plan["files"] == [
        {"path": "alpha.py", "tokens": plan["files"][0]["tokens"], "symbols": 1,
         "reasons": ["query hit"]}
    ]
    assert "alpha.py:1-2" in context and "def parse(value):" in context
    assert context.rstrip().endswith("(empty)")  # ledger block is last
    assert (workspace / ".mipmoe" / "context_index.json").is_file()


def test_pager_raw_mode_reports_backend_fit_without_sending_text(server: McpServer) -> None:
    result = call(
        server, "mipmoe_pager_1m_query",
        {"repo": ".", "query": "anything", "mode": "raw-1m", "backend_ctx_tokens": 5},
    )
    summary, plan_json = text_of(result).split("\n")
    plan = json.loads(plan_json)

    assert "mode raw-1m" in summary
    assert plan["fits_backend"] is False and plan["tokens_selected"] > 5
    assert [f["path"] for f in plan["files"]] == ["alpha.py", "docs/storage.md", "dup.py"]


@pytest.mark.parametrize("name", ["mipmoe_code_verify", "verify_edit"])
def test_code_verify_anchor_and_suffix_forms(server: McpServer, name: str) -> None:
    unique = json.loads(text_of(call(server, name, {"path": "dup.py", "anchor": "y = 2"})))
    ambiguous = json.loads(text_of(call(server, name, {"path": "dup.py", "anchor": "x = 1"})))
    inline = json.loads(text_of(call(server, name, {"text": "café", "anchor": "é"})))
    legacy = json.loads(
        text_of(call(server, name, {"context": "a b c d e f g h", "suffix": "e f g h",
                                    "edit": "e f g h"}))
    )

    assert unique == {"ok": True, "count": 1, "offset": 6, "line": 2, "backend": "python",
                      "reason": "anchor matches exactly once"}
    assert (ambiguous["ok"], ambiguous["count"]) == (False, 2)
    assert inline["ok"] is True
    assert set(legacy) == {"accepted", "matched"}


def test_code_verify_needs_a_complete_form(server: McpServer) -> None:
    for arguments in ({}, {"anchor": "x"}, {"anchor": "x", "path": "dup.py", "text": "x"},
                      {"context": "a", "suffix": "a"}):
        assert call(server, "mipmoe_code_verify", arguments)["isError"] is True


def test_deep_research_reports_checked_and_failed_citations(
    server: McpServer, client: FakeClient, workspace: Path
) -> None:
    result = call(server, "mipmoe_deep_research",
                  {"question": "How is the index stored?", "corpus": "docs"})
    report = json.loads(text_of(result))

    assert (report["citations_checked"], report["citations_failed"]) == (2, 1)
    assert report["verified"] is False
    assert "written atomically" in report["answer"] and "zstd" not in report["answer"]
    assert report["passages"][0]["path"] == "storage.md"
    assert len(client.calls) == 2  # plan + answer; no distillation unless asked
    assert not (workspace / ".mipmoe" / "skills").exists()


def test_skill_evolve_learns_only_after_a_passing_check(
    server: McpServer, workspace: Path
) -> None:
    assert json.loads(text_of(call(server, "mipmoe_skill_evolve", {"action": "list"}))) == []

    failed = json.loads(
        text_of(call(server, "mipmoe_skill_evolve",
                     {"action": "learn", "task": "keep patterns", "check_command": FAILING}))
    )
    assert failed["check"]["returncode"] == 2 and failed["skill"]["written"] is False
    assert not (workspace / ".mipmoe" / "skills").exists()

    passed = json.loads(
        text_of(call(server, "mipmoe_skill_evolve",
                     {"action": "learn", "task": "keep patterns", "check_command": PASSING}))
    )
    assert passed["skill"]["written"] is True
    skill_file = workspace / ".mipmoe" / "skills" / "verify-before-learning" / "SKILL.md"
    assert skill_file.read_text(encoding="utf-8").startswith("---\nname: verify-before-learning\n")

    listed = json.loads(text_of(call(server, "mipmoe_skill_evolve", {"action": "list"})))
    found = json.loads(
        text_of(call(server, "mipmoe_skill_evolve", {"action": "search", "query": "run the check"}))
    )
    assert [s["name"] for s in listed] == ["verify-before-learning"]
    assert found[0]["name"] == "verify-before-learning" and "Run the check" in found[0]["body"]


def test_skill_learn_is_disabled_unless_the_server_allows_commands(
    workspace: Path, client: FakeClient
) -> None:
    locked = McpServer(workspace, chat_client=client)

    result = call(locked, "mipmoe_skill_evolve",
                  {"action": "learn", "task": "t", "check_command": PASSING})

    assert result["isError"] is True and "--allow-check-commands" in text_of(result)
    assert client.calls == []
    assert call(locked, "mipmoe_skill_evolve", {"action": "search"})["isError"] is True
    assert call(locked, "mipmoe_skill_evolve", {"action": "learn", "task": "t"})["isError"] is True


# --- validation and confinement ---------------------------------------------


@pytest.mark.parametrize(
    ("name", "arguments", "problem"),
    [
        ("mipmoe_pager_1m_query", {"query": "parse"}, "missing required argument: repo"),
        ("mipmoe_pager_1m_query", {"repo": ".", "query": "p", "depth": 3}, "unknown argument: depth"),
        ("mipmoe_pager_1m_query", {"repo": ".", "query": "p", "budget_tokens": "16"},
         "budget_tokens must be of type integer"),
        ("mipmoe_pager_1m_query", {"repo": ".", "query": "p", "budget_tokens": True},
         "budget_tokens must be of type integer"),
        ("mipmoe_pager_1m_query", {"repo": ".", "query": "p", "budget_tokens": 0},
         "budget_tokens must be between 1 and 131072"),
        ("mipmoe_pager_1m_query", {"repo": ".", "query": "p", "mode": "raw-2m"},
         "mode must be one of ['virtual-1m', 'raw-1m']"),
        ("mipmoe_spawn_swarm", {"prompts": []}, "prompts must have 1-64 items"),
        ("mipmoe_spawn_swarm", {"prompts": ["a", 2]}, "prompts[] must be of type string"),
        ("mipmoe_spawn_swarm", {"prompts": "a"}, "prompts must be of type array"),
        ("mipmoe_deep_research", {"question": "q" * 5000}, "question must be at most 4096 characters"),
        ("mipmoe_skill_evolve", {"action": "delete"}, "action must be one of"),
        ("mipmoe_model_status", {"verbose": True}, "unknown argument: verbose"),
    ],
)
def test_invalid_arguments_are_tool_errors(
    server: McpServer, name: str, arguments: dict, problem: str
) -> None:
    result = call(server, name, arguments)

    assert result["isError"] is True
    assert text_of(result).startswith(f"invalid arguments for {name}: {problem}")


def test_validate_arguments_requires_an_object() -> None:
    schema = {"properties": {"a": {"type": "string"}}, "required": ["a"]}

    assert validate_arguments(["a"], schema) == "arguments must be an object"
    assert validate_arguments({"a": "x"}, schema) is None


def test_unknown_tool_is_a_protocol_error(server: McpServer) -> None:
    (response,) = stdio(
        server,
        [{"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "rm_rf"}}],
    )

    assert response["error"] == {"code": INVALID_PARAMS, "message": "Unknown tool: rm_rf"}


@pytest.mark.parametrize("repo", ["..", "../ws/../..", "sub/../../.."])
def test_pager_repo_is_confined_to_the_workspace(server: McpServer, repo: str) -> None:
    result = call(server, "mipmoe_pager_1m_query", {"repo": repo, "query": "parse"})

    assert result["isError"] is True and text_of(result).startswith("PathEscape")


def test_absolute_paths_outside_the_workspace_are_rejected(
    server: McpServer, workspace: Path
) -> None:
    outside = workspace.parent
    pager = call(server, "pager_1m", {"repo": str(outside), "query": "parse"})
    verify = call(server, "mipmoe_code_verify",
                  {"path": str(outside / "secret.txt"), "anchor": "outside"})
    relative = call(server, "mipmoe_code_verify", {"path": "../secret.txt", "anchor": "outside"})
    research = call(server, "mipmoe_deep_research", {"question": "q", "corpus": ".."})

    for result in (pager, verify, relative, research):
        assert result["isError"] is True and "PathEscape" in text_of(result)
    assert not (outside / ".mipmoe").exists()  # nothing was indexed out there
    # An absolute path that is inside the workspace is fine.
    inside = call(server, "pager_1m", {"repo": str(workspace), "query": "parse"})
    assert "alpha.py:1-2" in text_of(inside)


def test_missing_repo_and_unreadable_file_are_tool_errors(server: McpServer) -> None:
    missing = call(server, "mipmoe_pager_1m_query", {"repo": "nope", "query": "x"})
    unreadable = call(server, "mipmoe_code_verify", {"path": "nope.py", "anchor": "x"})

    assert text_of(missing) == "repo is not a directory: nope"
    assert unreadable["isError"] is True and "cannot read nope.py" in text_of(unreadable)


# --- protocol ---------------------------------------------------------------


def test_stdio_framing_errors(server: McpServer) -> None:
    responses = stdio(
        server,
        [
            "{not json",
            "",
            "[1, 2]",
            {"jsonrpc": "2.0", "id": 5, "method": "nope"},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
             "params": {"name": "mipmoe_code_verify", "arguments": {"text": "a\nb\n", "anchor": "b"}}},
        ],
    )

    assert [r.get("error", {}).get("code") for r in responses[:3]] == [
        PARSE_ERROR, -32600, METHOD_NOT_FOUND,
    ]
    assert "id" not in responses[0]
    assert json.loads(text_of(responses[3]["result"]))["line"] == 2


def test_modern_requests_are_stateless_and_tagged(server: McpServer) -> None:
    discover, listed, called, legacy = stdio(
        server,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": MODERN_META}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"_meta": MODERN_META}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "mipmoe_code_verify", "arguments": {"text": "abc", "anchor": "b"},
                        "_meta": MODERN_META}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/list"},
        ],
    )

    assert discover["result"]["supportedVersions"] == [MODERN_VERSION]
    assert "tools" in discover["result"]["capabilities"]
    for response in (discover, listed, called):
        assert response["result"]["resultType"] == "complete"
        assert response["result"]["_meta"][META_SERVER]["name"] == "mipmoe"
    assert json.loads(text_of(called["result"]))["ok"] is True
    assert "resultType" not in legacy["result"]  # legacy shape is unchanged


def test_modern_meta_is_validated(server: McpServer) -> None:
    no_meta, bad_version, no_caps = stdio(
        server,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "server/discover"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list",
             "params": {"_meta": {**MODERN_META, META_VERSION: "2099-01-01"}}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list",
             "params": {"_meta": {META_VERSION: MODERN_VERSION}}},
        ],
    )

    assert no_meta["error"]["code"] == INVALID_PARAMS
    assert bad_version["error"]["code"] == UNSUPPORTED_VERSION
    assert bad_version["error"]["data"] == {"supported": [MODERN_VERSION], "requested": "2099-01-01"}
    assert no_caps["error"]["code"] == INVALID_PARAMS


def test_legacy_handle_function_keeps_its_contract() -> None:
    listed = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    unknown_tool = mcp.handle({"id": 1, "method": "tools/call", "params": {"name": "nope"}})

    assert [t["name"] for t in listed["tools"]] == LEGACY_TOOLS
    assert unknown_tool["isError"] is True
    assert mcp.handle({"id": 1, "method": "nope"}) is None


def test_stdio_subprocess_speaks_utf8_newline_delimited_json(workspace: Path) -> None:
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": "mipmoe_code_verify", "arguments": {"text": "naïve café", "anchor": "é"}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "mipmoe_pager_1m_query", "arguments": {"repo": "..", "query": "x"}}},
    ]
    stdin = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests).encode("utf-8")

    done = subprocess.run(
        [sys.executable, "-m", "mipmoe.mcp_server", "--workspace", str(workspace), "--tool-list", "v2"],
        input=stdin, capture_output=True, cwd=REPO, timeout=60, check=False,
    )

    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    lines = done.stdout.decode("utf-8").splitlines()
    responses = [json.loads(line) for line in lines]  # nothing but JSON on stdout
    assert [r["id"] for r in responses] == [1, 2, 3]
    assert json.loads(text_of(responses[1]["result"]))["count"] == 1
    assert responses[2]["result"]["isError"] is True


# --- Streamable HTTP --------------------------------------------------------


@pytest.fixture
def http_port(server: McpServer) -> Iterator[int]:
    httpd = make_http_server(server, "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_port
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


def post(port: int, body: object, headers: dict | None = None, path: str = "/mcp",
         method: str = "POST") -> tuple[int, dict, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        payload = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        connection.request(method, path, body=payload,
                           headers={"Content-Type": "application/json", **(headers or {})})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def modern_headers(method: str, name: str | None = None) -> dict:
    headers = {"MCP-Protocol-Version": MODERN_VERSION, "Mcp-Method": method}
    if name:
        headers["Mcp-Name"] = name
    return headers


def test_http_post_answers_one_request_with_json(http_port: int) -> None:
    status, headers, body = post(
        http_port, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    )

    assert status == 200 and headers["Content-Type"] == "application/json"
    assert [t["name"] for t in json.loads(body)["result"]["tools"]] == LEGACY_TOOLS


def test_http_notification_is_accepted_without_a_body(http_port: int) -> None:
    status, _, body = post(http_port, {"jsonrpc": "2.0", "method": "notifications/initialized"})

    assert (status, body) == (202, b"")


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_http_get_and_delete_are_not_allowed(http_port: int, method: str) -> None:
    status, headers, _ = post(http_port, b"", method=method)

    assert status == 405 and headers["Allow"] == "POST"


def test_http_rejects_foreign_origins(http_port: int) -> None:
    request = {"jsonrpc": "2.0", "id": 1, "method": "ping"}

    assert post(http_port, request, {"Origin": "https://evil.example"})[0] == 403
    assert post(http_port, request, {"Origin": "http://127.0.0.1.evil.example"})[0] == 403
    assert post(http_port, request, {"Origin": "http://localhost:3000"})[0] == 200
    assert post(http_port, request)[0] == 200  # non-browser clients send no Origin


def test_http_modern_request_with_matching_headers(http_port: int) -> None:
    request = {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
               "params": {"name": "mipmoe_code_verify", "_meta": MODERN_META,
                          "arguments": {"text": "abc", "anchor": "b"}}}
    encoded = "=?base64?" + base64.b64encode(b"mipmoe_code_verify").decode() + "?="

    for name in ("mipmoe_code_verify", encoded):
        status, _, body = post(http_port, request, modern_headers("tools/call", name))
        result = json.loads(body)["result"]
        assert status == 200 and result["resultType"] == "complete"
        assert json.loads(text_of(result))["ok"] is True


def test_http_modern_header_mismatch_is_rejected(http_port: int) -> None:
    request = {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
               "params": {"name": "mipmoe_code_verify", "_meta": MODERN_META,
                          "arguments": {"text": "abc", "anchor": "b"}}}
    cases = [
        modern_headers("tools/call", "mipmoe_model_status"),   # wrong Mcp-Name
        modern_headers("tools/list", "mipmoe_code_verify"),    # wrong Mcp-Method
        modern_headers("tools/call"),                          # Mcp-Name missing
        {},                                                    # no mirrored headers at all
        modern_headers("tools/call", "=?base64?!!!?="),        # malformed sentinel
    ]

    for headers in cases:
        status, _, body = post(http_port, request, headers)
        assert status == 400
        assert json.loads(body)["error"]["code"] == HEADER_MISMATCH
    # A modern header on a body without modern _meta is a mismatch too.
    status, _, body = post(http_port, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                           modern_headers("tools/list"))
    assert status == 400 and json.loads(body)["error"]["code"] == HEADER_MISMATCH


def test_http_modern_error_statuses(http_port: int) -> None:
    unknown = {"jsonrpc": "2.0", "id": 1, "method": "nope", "params": {"_meta": MODERN_META}}
    status, _, body = post(http_port, unknown, modern_headers("nope"))
    assert status == 404 and json.loads(body)["error"]["code"] == METHOD_NOT_FOUND

    future = {**MODERN_META, META_VERSION: "2099-01-01"}
    request = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"_meta": future}}
    status, _, body = post(http_port, request,
                           {"MCP-Protocol-Version": "2099-01-01", "Mcp-Method": "tools/list"})
    assert status == 400 and json.loads(body)["error"]["code"] == UNSUPPORTED_VERSION

    status, _, body = post(http_port, {"jsonrpc": "2.0", "id": 3, "method": "ping"},
                           {"MCP-Protocol-Version": "1999-01-01"})
    assert status == 400 and json.loads(body)["error"]["code"] == UNSUPPORTED_VERSION


def test_http_sse_response_when_only_event_stream_is_accepted(http_port: int) -> None:
    status, headers, body = post(http_port, {"jsonrpc": "2.0", "id": 1, "method": "ping"},
                                 {"Accept": "text/event-stream"})

    assert status == 200 and headers["Content-Type"] == "text/event-stream"
    text = body.decode("utf-8")
    assert text.startswith("event: message\ndata: ") and text.endswith("\n\n")
    assert json.loads(text.split("data: ", 1)[1]) == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert post(http_port, {"jsonrpc": "2.0", "id": 1, "method": "ping"},
                {"Accept": "text/html"})[0] == 406


def test_http_bad_bodies_and_paths(http_port: int) -> None:
    status, _, body = post(http_port, b"{not json")
    assert status == 400 and json.loads(body)["error"]["code"] == PARSE_ERROR
    assert post(http_port, [{"jsonrpc": "2.0", "id": 1, "method": "ping"}])[0] == 400  # no batches
    assert post(http_port, {"jsonrpc": "2.0", "id": 1, "method": "ping"}, path="/other")[0] == 404


def test_http_bearer_token_and_bind_rules(server: McpServer) -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        make_http_server(server, "0.0.0.0", 0)

    httpd = make_http_server(server, "127.0.0.1", 0, token="test-token")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        request = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
        status, headers, _ = post(httpd.server_port, request)
        assert status == 401 and headers["WWW-Authenticate"] == "Bearer"
        assert post(httpd.server_port, request, {"Authorization": "Bearer wrong"})[0] == 401
        assert post(httpd.server_port, request, {"Authorization": "Bearer test-token"})[0] == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_http_rejection_drains_unread_body_so_client_sees_status(server: McpServer) -> None:
    # Regression: closing after a 401 with the request body unread made Windows
    # RST the socket, surfacing as ConnectionAbortedError [WinError 10053].
    httpd = make_http_server(server, "127.0.0.1", 0, token="test-token")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        statuses = {
            post(httpd.server_port, b"x" * 100)[0] for _ in range(300)
        }
        assert statuses == {401}
        assert post(httpd.server_port, b"x" * 200_000, path="/nope",
                    headers={"Authorization": "Bearer test-token"})[0] == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
