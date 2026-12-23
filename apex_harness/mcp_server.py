"""MCP server for Apex: models, swarm, context pager, research, edit checks, skills.

Transports
  stdio            newline-delimited JSON-RPC on stdin/stdout.
  Streamable HTTP  one MCP endpoint (``POST /mcp``); every request is its own
                   POST and is answered with one JSON object, or with a
                   single-event SSE stream when the client accepts only
                   ``text/event-stream``. GET and DELETE get 405. The
                   standalone HTTP+SSE transport of 2024-11-05 is deprecated
                   by the specification and is not implemented.

Protocol eras (MCP 2026-07-28, "dual-era" server)
  modern   requests carrying ``_meta["io.modelcontextprotocol/protocolVersion"]``
           are served statelessly; ``server/discover`` is implemented, results
           carry ``resultType``, and over HTTP the mirrored headers
           (``MCP-Protocol-Version``, ``Mcp-Method``, ``Mcp-Name``) are checked.
  legacy   an ``initialize`` handshake (2025-11-25 and earlier) keeps working.

Tools are exposed as ``apex_*``; the pre-v2 names stay callable as aliases.
``tools/list`` paginates: in the default ``compat`` listing the first page is
the pre-v2 list unchanged and ``nextCursor`` leads to the ``apex_*`` names;
with ``tool_listing="v2"`` the ``apex_*`` names are the only page.

File paths in tool arguments are confined to the workspace root the server
was started with. Model access goes through an injected chat client.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hmac
import json
import os
import sys
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

from apex_harness.governance import PolicyDenied, guard_mcp_call

PROTOCOL_VERSION = "2025-06-18"  # legacy default when the client asks for an unknown one
LEGACY_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
MODERN_VERSION = "2026-07-28"
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
META_SERVER = "io.modelcontextprotocol/serverInfo"
SERVER_INFO = {"name": "apex", "version": "0.1.0"}
V2_CURSOR = "apex-v2"
TOOL_LISTINGS = ("compat", "v2")
MCP_PATH = "/mcp"
MAX_BODY_BYTES = 8 * 1024 * 1024
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
HEADER_MISMATCH = -32020
UNSUPPORTED_VERSION = -32022
_HTTP_STATUS = {METHOD_NOT_FOUND: 404, INTERNAL_ERROR: 500}


class RpcError(Exception):
    """A JSON-RPC protocol error (as opposed to a tool execution error)."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def _text_result(text: str) -> dict:
    return {"content": [{"type": "text", "text": text}]}


def _error_result(message: str) -> dict:
    return {"content": [{"type": "text", "text": message}], "isError": True}


def _json_result(value: Any) -> dict:
    return _text_result(json.dumps(value, ensure_ascii=True))


def _rpc_error(request_id: Any, code: int, message: str, data: Any = None) -> dict:
    error = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    response: dict = {"jsonrpc": "2.0", "error": error}
    if request_id is not None:
        response["id"] = request_id
    return response


def _models_text() -> str:
    from apex_harness.cli import load_registry

    lines = []
    for e in load_registry():
        speed = e.get("speed") or {}
        if speed.get("measured") and speed.get("tok_s"):
            note = f"{speed['tok_s']} tok/s ({speed.get('source', '')})".strip()
        else:
            note = "no measured speed"
        lines.append(f"{e.get('id')}: {e.get('name', '')} ctx={e.get('context_length')} {note}".rstrip())
    return "\n".join(lines)


def _default_swarm(prompts: list[str], max_tokens: int | None) -> dict:
    """Run prompts concurrently (max 4 in flight) with real timing and tok/s."""
    from apex_harness.swarm import DEFAULT_BACKEND_URL, SwarmScheduler

    url = os.environ.get("APEX_BACKEND_URL", DEFAULT_BACKEND_URL).rstrip("/")
    return SwarmScheduler(backend_url=url, max_tokens=max_tokens).run(prompts)


# ---------------------------------------------------------------------------
# input validation
# ---------------------------------------------------------------------------

_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,), "integer": (int,), "boolean": (bool,), "array": (list,),
}


def _check_value(name: str, value: Any, spec: dict) -> str | None:
    kind = spec["type"]
    if not isinstance(value, _JSON_TYPES[kind]) or (kind == "integer" and isinstance(value, bool)):
        return f"{name} must be of type {kind}"
    if "enum" in spec and value not in spec["enum"]:
        return f"{name} must be one of {spec['enum']}"
    if kind == "integer" and not spec.get("minimum", value) <= value <= spec.get("maximum", value):
        return f"{name} must be between {spec.get('minimum')} and {spec.get('maximum')}"
    if kind == "string" and len(value) > spec.get("maxLength", len(value)):
        return f"{name} must be at most {spec['maxLength']} characters"
    if kind == "array":
        if not spec.get("minItems", 0) <= len(value) <= spec.get("maxItems", len(value)):
            return f"{name} must have {spec.get('minItems', 0)}-{spec.get('maxItems')} items"
        for item in value:
            problem = _check_value(f"{name}[]", item, spec["items"])
            if problem:
                return problem
    return None


def validate_arguments(arguments: Any, schema: dict) -> str | None:
    """First problem with tool arguments against the tool's inputSchema, or None."""
    if not isinstance(arguments, dict):
        return "arguments must be an object"
    properties = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in arguments:
            return f"missing required argument: {name}"
    for name, value in arguments.items():
        if name not in properties:
            return f"unknown argument: {name}"
        problem = _check_value(name, value, properties[name])
        if problem:
            return problem
    return None


def _schema(properties: dict, required: tuple[str, ...] = ()) -> dict:
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False}


_TEXT = {"type": "string", "maxLength": 2_000_000}
_SHORT = {"type": "string", "maxLength": 4096}
_STRINGS = {"type": "array", "items": _SHORT, "minItems": 1, "maxItems": 64}

# (v2 name, pre-v2 alias, handler attribute, description, input schema)
_TOOL_TABLE: tuple[tuple[str, str | None, str, str, dict], ...] = (
    (
        "apex_model_status", "models", "_tool_models",
        "List the Apex model registry with context and measured speed",
        _schema({}),
    ),
    (
        "apex_spawn_swarm", "spawn_swarm", "_tool_spawn_swarm",
        "Run several prompts concurrently against the local OpenAI-compatible "
        "backend (max 4 in flight); reports real wall time and aggregate tok/s",
        _schema(
            {"prompts": {**_STRINGS, "items": _TEXT},
             "max_tokens": {"type": "integer", "minimum": 1, "maximum": 65536}},
            ("prompts",),
        ),
    ),
    (
        "apex_pager_1m_query", "pager_1m", "_tool_pager",
        "Plan context for a query over a repository in the workspace. virtual-1m "
        "selects symbols plus their direct dependencies and dependents into a "
        "32K-128K token hot window; raw-1m reports the whole-corpus token count "
        "and whether backend_ctx_tokens can hold it. Says what was chosen and why",
        _schema(
            {"repo": _SHORT, "query": _SHORT,
             "mode": {"type": "string", "enum": ["virtual-1m", "raw-1m"]},
             "hot_window_tokens": {"type": "integer", "minimum": 1, "maximum": 131072},
             "budget_tokens": {"type": "integer", "minimum": 1, "maximum": 131072},
             "backend_ctx_tokens": {"type": "integer", "minimum": 1, "maximum": 16_777_216},
             "include_text": {"type": "boolean"}},
            ("repo", "query"),
        ),
    ),
    (
        "apex_code_verify", "verify_edit", "_tool_verify",
        "Verify an edit before applying it. With anchor plus path (a workspace "
        "file) or text: the anchor must match exactly once. With context, suffix "
        "and edit: check the edit against the suffix drafter",
        _schema({"anchor": _TEXT, "path": _SHORT, "text": _TEXT,
                 "context": _TEXT, "suffix": _TEXT, "edit": _TEXT}),
    ),
    (
        "apex_deep_research", None, "_tool_research",
        "Research a question over a local corpus in the workspace: plans "
        "sub-questions, retrieves passages, answers with citations and checks "
        "every quoted citation against its source; reports how many failed",
        _schema(
            {"question": _SHORT, "corpus": _SHORT,
             "max_sub_questions": {"type": "integer", "minimum": 1, "maximum": 8},
             "unsupported": {"type": "string", "enum": ["remove", "mark"]},
             "learn": {"type": "boolean"}},
            ("question",),
        ),
    ),
    (
        "apex_skill_evolve", None, "_tool_skill_evolve",
        "Workspace skill store (.apex/skills, SKILL.md layout). list, search "
        "by query, or learn: run check_command and, only if it passes, distil "
        "task into a skill",
        _schema(
            {"action": {"type": "string", "enum": ["list", "search", "learn"]},
             "query": _SHORT, "task": _SHORT, "notes": {"type": "string", "maxLength": 20000},
             "check_command": _STRINGS},
            ("action",),
        ),
    ),
)


class McpServer:
    """Transport-independent MCP request handling.

    ``workspace`` is the root that path arguments are confined to; None means
    unconfined and exists only for the legacy in-process ``handle`` function.
    ``chat_client`` and ``run_many`` are passed to the agent runtime, ``swarm``
    replaces the swarm scheduler call, and ``allow_check_commands`` gates the
    one tool action that executes a caller-supplied command.
    """

    def __init__(
        self,
        workspace: str | Path | None = None,
        *,
        chat_client: Callable | None = None,
        run_many: Callable | None = None,
        swarm: Callable[[list[str], int | None], dict] | None = None,
        allow_check_commands: bool = False,
        tool_listing: str = "compat",
    ) -> None:
        if tool_listing not in TOOL_LISTINGS:
            raise ValueError(f"tool_listing must be one of {TOOL_LISTINGS}")
        self.confined = workspace is not None
        self.root = Path(workspace if workspace is not None else Path.cwd()).resolve()
        self.chat_client = chat_client
        self.run_many = run_many
        self.swarm = swarm or _default_swarm
        self.allow_check_commands = allow_check_commands
        self.tool_listing = tool_listing
        self._tools: dict[str, tuple[Callable[[dict], dict], dict]] = {}
        self._pages: dict[str, list[dict]] = {"legacy": [], "v2": []}
        for name, alias, handler, description, schema in _TOOL_TABLE:
            self._tools[name] = (getattr(self, handler), schema)
            self._pages["v2"].append(
                {"name": name, "description": description, "inputSchema": schema}
            )
            if alias:
                self._tools[alias] = self._tools[name]
                self._pages["legacy"].append(
                    {"name": alias, "description": f"{description} (alias of {name})",
                     "inputSchema": schema}
                )

    # -- helpers ------------------------------------------------------------

    def _path(self, value: str) -> Path:
        from apex_harness.agent.paths import confine

        if self.confined:
            return confine(self.root, value)
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.root / path

    def _runtime(self) -> Any:
        from apex_harness.agent import AgentRuntime, HttpChatClient

        return AgentRuntime(
            self.chat_client or HttpChatClient(), self.root, run_many=self.run_many
        )

    # -- tools --------------------------------------------------------------

    def _tool_models(self, args: dict) -> dict:
        return _text_result(_models_text())

    def _tool_spawn_swarm(self, args: dict) -> dict:
        return _json_result(self.swarm(args["prompts"], args.get("max_tokens")))

    def _tool_pager(self, args: dict) -> dict:
        from apex_harness.context_pager import HOT_WINDOW_MIN_TOKENS, plan_context

        root = self._path(args["repo"])
        if not root.is_dir():
            return _error_result(f"repo is not a directory: {args['repo']}")
        mode = args.get("mode", "virtual-1m")
        plan = plan_context(
            root,
            args["query"],
            mode=mode,
            hot_window_tokens=args.get("hot_window_tokens", HOT_WINDOW_MIN_TOKENS),
            backend_ctx_tokens=args.get("backend_ctx_tokens"),
            budget_tokens=args.get("budget_tokens"),
            include_text=args.get("include_text", mode == "virtual-1m"),
        )
        context = plan.pop("context", "")
        summary = (
            f"pager_1m: mode {mode}, {len(plan['symbols'])} symbols in "
            f"{len(plan['files'])} files, {plan['tokens_selected']} tokens selected"
        )
        return _text_result(
            f"{summary}\n{json.dumps(plan, ensure_ascii=True)}" + (f"\n\n{context}" if context else "")
        )

    def _tool_verify(self, args: dict) -> dict:
        from apex_harness.context_pager import (
            match_newlines,
            verify_anchor,
            verify_suffix_edit,
        )

        if "anchor" in args:
            if ("path" in args) == ("text" in args):
                return _error_result("give exactly one of path or text with anchor")
            if "text" in args:
                text = args["text"]
            else:
                target = self._path(args["path"])
                try:
                    text = target.read_bytes().decode("utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    return _error_result(f"cannot read {args['path']}: {type(exc).__name__}")
            return _json_result(verify_anchor(text, match_newlines(text, args["anchor"])).to_dict())
        if all(key in args for key in ("context", "suffix", "edit")):
            verdict = verify_suffix_edit(args["context"], args["suffix"], args["edit"])
            return _json_result({"accepted": verdict.accepted, "matched": verdict.matched})
        return _error_result("provide anchor with path or text, or context, suffix and edit")

    def _tool_research(self, args: dict) -> dict:
        result = asyncio.run(
            self._runtime().research(
                args["question"],
                args.get("corpus", "."),
                learn=args.get("learn", False),
                max_sub_questions=args.get("max_sub_questions", 4),
                unsupported=args.get("unsupported", "remove"),
            )
        )
        return _json_result(result)

    def _tool_skill_evolve(self, args: dict) -> dict:
        from apex_harness.agent import SkillStore

        action = args["action"]
        store = SkillStore(self.root)
        if action == "list":
            return _json_result(
                [{"name": s.name, "description": s.description} for s in store.list()]
            )
        if action == "search":
            if not args.get("query"):
                return _error_result("search needs a query")
            return _json_result([skill.to_dict() for skill in store.search(args["query"])])
        if not args.get("task") or not args.get("check_command"):
            return _error_result("learn needs task and check_command")
        if not self.allow_check_commands:
            return _error_result(
                "learn runs check_command on this machine and is disabled; start the "
                "server with --allow-check-commands to enable it"
            )
        return _json_result(
            asyncio.run(
                self._runtime().learn_from_check(
                    args["task"], args["check_command"], args.get("notes", "")
                )
            )
        )

    # -- protocol -----------------------------------------------------------

    def _is_modern(self, method: str, params: dict) -> bool:
        meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        version = meta.get(META_VERSION)
        if version is None:
            if method == "server/discover":
                raise RpcError(INVALID_PARAMS, f"missing required _meta field {META_VERSION}")
            return False
        if version != MODERN_VERSION:
            raise RpcError(
                UNSUPPORTED_VERSION, "Unsupported protocol version",
                {"supported": [MODERN_VERSION], "requested": version},
            )
        if not isinstance(meta.get(META_CAPABILITIES), dict):
            raise RpcError(INVALID_PARAMS, f"missing required _meta field {META_CAPABILITIES}")
        return True

    def _list_tools(self, cursor: Any) -> dict:
        if self.tool_listing == "v2":
            if cursor is not None:
                raise RpcError(INVALID_PARAMS, f"invalid cursor: {cursor!r}")
            return {"tools": self._pages["v2"]}
        if cursor is None:
            return {"tools": self._pages["legacy"], "nextCursor": V2_CURSOR}
        if cursor == V2_CURSOR:
            return {"tools": self._pages["v2"]}
        raise RpcError(INVALID_PARAMS, f"invalid cursor: {cursor!r}")

    def _call_tool(self, params: dict) -> dict:
        name = params.get("name")
        if not isinstance(name, str) or name not in self._tools:
            raise RpcError(INVALID_PARAMS, f"Unknown tool: {name}")
        handler, schema = self._tools[name]
        arguments = params.get("arguments", {})
        try:
            guard_mcp_call(name, arguments)
        except PolicyDenied as exc:
            return _error_result(str(exc))
        problem = validate_arguments({} if arguments is None else arguments, schema)
        if problem:
            return _error_result(f"invalid arguments for {name}: {problem}")
        try:
            return handler(arguments or {})
        except Exception as exc:  # tool failures are results the model can act on
            return _error_result(f"{type(exc).__name__}: {exc}")

    def _result(self, method: str, params: dict) -> dict:
        if method == "initialize":
            requested = params.get("protocolVersion")
            return {
                "protocolVersion": requested if requested in LEGACY_VERSIONS else PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            }
        if method == "ping":
            return {}
        if method == "server/discover":
            return {"supportedVersions": [MODERN_VERSION], "capabilities": {"tools": {}}}
        if method == "tools/list":
            return self._list_tools(params.get("cursor"))
        if method == "tools/call":
            return self._call_tool(params)
        raise RpcError(METHOD_NOT_FOUND, f"method not found: {method}")

    def dispatch(self, msg: Any) -> dict | None:
        """Answer one JSON-RPC message; None for notifications."""
        if not isinstance(msg, dict) or not isinstance(msg.get("method"), str):
            return _rpc_error(
                msg.get("id") if isinstance(msg, dict) else None, INVALID_REQUEST, "invalid request"
            )
        if "id" not in msg:
            return None
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        try:
            modern = self._is_modern(msg["method"], params)
            result = self._result(msg["method"], params)
        except RpcError as exc:
            return _rpc_error(msg["id"], exc.code, exc.message, exc.data)
        except Exception as exc:
            return _rpc_error(msg["id"], INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")
        if modern:
            result = {"resultType": "complete", **result, "_meta": {META_SERVER: SERVER_INFO}}
        return {"jsonrpc": "2.0", "id": msg["id"], "result": result}


_legacy_server: McpServer | None = None


def handle(msg: dict) -> dict | None:
    """Pre-v2 in-process entry point: the result dict, or None for unknown methods.

    Kept for existing callers. It has no workspace, so path arguments are not
    confined here; the stdio and HTTP transports always run a confined server.
    """
    global _legacy_server
    if _legacy_server is None:
        _legacy_server = McpServer()
    response = _legacy_server.dispatch({**msg, "id": msg.get("id", 0)})
    if "result" in response:
        return response["result"]
    if msg.get("method") == "tools/call":
        return _error_result(response["error"]["message"])
    return None


# ---------------------------------------------------------------------------
# stdio transport
# ---------------------------------------------------------------------------


def serve_stdio(server: McpServer, stdin: IO[str], stdout: IO[str]) -> None:
    """Newline-delimited JSON-RPC: one message per line, nothing else on stdout."""
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            response: dict | None = _rpc_error(None, PARSE_ERROR, "parse error")
        else:
            response = server.dispatch(msg)
        if response is not None:
            # ensure_ascii keeps every message on one line in any console encoding.
            stdout.write(json.dumps(response, ensure_ascii=True) + "\n")
            stdout.flush()


# ---------------------------------------------------------------------------
# Streamable HTTP transport
# ---------------------------------------------------------------------------


def _origin_allowed(origin: str, extra: frozenset[str]) -> bool:
    if origin in extra:
        return True
    try:
        return urlsplit(origin).hostname in LOOPBACK_HOSTS
    except ValueError:
        return False


def _header_value(raw: str) -> str:
    """Decode the ``=?base64?...?=`` sentinel used for non-ASCII header values."""
    if raw.startswith("=?base64?") and raw.endswith("?="):
        try:
            return base64.b64decode(raw[9:-2], validate=True).decode("utf-8")
        except ValueError:
            raise RpcError(HEADER_MISMATCH, "Header mismatch: malformed base64 header value") from None
    return raw


def check_http_headers(headers: Any, msg: dict) -> bool:
    """Validate the mirrored request headers; True when the request is modern.

    Raises RpcError(HeaderMismatch) when a modern request's headers are
    missing or disagree with the body, and RpcError(UnsupportedProtocolVersion)
    for a version header this server does not know.
    """
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    body_version = meta.get(META_VERSION)
    header_version = headers.get("MCP-Protocol-Version")
    if body_version is None and header_version != MODERN_VERSION:
        if header_version is not None and header_version not in LEGACY_VERSIONS:
            raise RpcError(
                UNSUPPORTED_VERSION, "Unsupported protocol version",
                {"supported": [MODERN_VERSION], "requested": header_version},
            )
        return False  # legacy request: no mirrored headers to check
    expected = {"MCP-Protocol-Version": body_version, "Mcp-Method": msg.get("method")}
    if msg.get("method") == "tools/call":
        expected["Mcp-Name"] = params.get("name")
    for name, value in expected.items():
        raw = headers.get(name)
        if raw is None:
            raise RpcError(HEADER_MISMATCH, f"Header mismatch: {name} header is missing")
        if _header_value(raw.strip()) != value:
            raise RpcError(
                HEADER_MISMATCH,
                f"Header mismatch: {name} header value {raw!r} does not match body value {value!r}",
            )
    return True


def make_http_server(
    server: McpServer,
    host: str = "127.0.0.1",
    port: int = 0,
    token: str | None = None,
    allowed_origins: frozenset[str] = frozenset(),
) -> ThreadingHTTPServer:
    """Build the Streamable HTTP server (call ``serve_forever`` to run it)."""
    if host not in LOOPBACK_HOSTS and not token:
        raise ValueError("refusing to listen on a non-loopback address without a bearer token")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30  # a client that stalls mid-body must not pin a handler thread
        _body_consumed = False

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write("mcp-http: " + format % args + "\n")

        def _drain_request_body(self) -> None:
            """Read the declared request body that no handler consumed.

            Every reply goes through ``_send`` and then closes the socket. Closing
            with unread bytes in the receive queue makes Windows send an RST, so the
            client can lose the response (WinError 10053/10054) instead of seeing
            the 401/404/413. Bodies over the cap are left unread on purpose.
            """
            if self._body_consumed:
                return
            self._body_consumed = True
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if 0 < length <= MAX_BODY_BYTES:
                    self.rfile.read(length)
            except (ValueError, OSError):
                pass

        def _send(self, status: int, payload: dict | None, sse: bool = False,
                  extra: dict[str, str] | None = None) -> None:
            self._drain_request_body()
            body = b""
            content_type = "application/json"
            if payload is not None:
                text = json.dumps(payload, ensure_ascii=True)
                if sse:
                    content_type = "text/event-stream"
                    text = f"event: message\ndata: {text}\n\n"
                body = text.encode("utf-8")
            self.send_response(status)
            if payload is not None:
                self.send_header("Content-Type", content_type)
            if sse:
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
            for name, value in (extra or {}).items():
                self.send_header(name, value)
            # One exchange per connection: a rejected request's unread body must
            # never be parsed as the next request, and nothing here is stateful.
            self.close_connection = True
            self.send_header("Connection", "close")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _reject(self, status: int, code: int, message: str) -> None:
            self._send(status, _rpc_error(None, code, message))

        def do_GET(self) -> None:
            # No standalone SSE stream and no sessions in this revision.
            self._send(405, None, extra={"Allow": "POST"})

        do_DELETE = do_GET

        def do_POST(self) -> None:
            origin = self.headers.get("Origin")
            if origin is not None and not _origin_allowed(origin, allowed_origins):
                return self._reject(403, INVALID_REQUEST, "origin not allowed")
            if token:
                supplied = self.headers.get("Authorization", "")
                if not hmac.compare_digest(supplied.encode(), f"Bearer {token}".encode()):
                    return self._send(401, None, extra={"WWW-Authenticate": "Bearer"})
            if urlsplit(self.path).path != MCP_PATH:
                return self._send(404, None)
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self._reject(411, INVALID_REQUEST, "Content-Length is required")
            if not 0 < length <= MAX_BODY_BYTES:
                return self._reject(413, INVALID_REQUEST, "request body is empty or too large")
            self._body_consumed = True
            try:
                msg = json.loads(self.rfile.read(length).decode("utf-8"))
            except ValueError:
                return self._reject(400, PARSE_ERROR, "parse error")
            if not isinstance(msg, dict) or not isinstance(msg.get("method"), str):
                return self._reject(400, INVALID_REQUEST, "body must be one JSON-RPC request or notification")
            if "id" not in msg:
                return self._send(202, None)
            accept = self.headers.get("Accept", "*/*")
            wants_json = "application/json" in accept or "*/*" in accept
            if not wants_json and "text/event-stream" not in accept:
                return self._reject(406, INVALID_REQUEST, "Accept must allow application/json or text/event-stream")
            try:
                modern = check_http_headers(self.headers, msg)
            except RpcError as exc:
                return self._send(400, _rpc_error(msg["id"], exc.code, exc.message, exc.data))
            response = server.dispatch(msg)
            status = 200
            if modern and "error" in response:
                status = _HTTP_STATUS.get(response["error"]["code"], 400)
            self._send(status, response, sse=not wants_json)

    return ThreadingHTTPServer((host, port), Handler)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run the server. ``argv=None`` means no options (stdio, cwd workspace)."""
    parser = argparse.ArgumentParser(prog="apex mcp-server", description=__doc__.split("\n")[0])
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind address")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port")
    parser.add_argument(
        "--workspace", default=os.environ.get("APEX_WORKSPACE"),
        help="root that tool paths are confined to (default: current directory)",
    )
    parser.add_argument("--tool-list", choices=TOOL_LISTINGS, default="compat")
    parser.add_argument(
        "--allow-check-commands", action="store_true",
        help="let apex_skill_evolve learn run its check_command",
    )
    args = parser.parse_args(argv or [])
    server = McpServer(
        args.workspace or Path.cwd(),
        allow_check_commands=args.allow_check_commands,
        tool_listing=args.tool_list,
    )
    if args.transport == "stdio":
        for stream in (sys.stdin, sys.stdout):  # MCP stdio is UTF-8 whatever the console is
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")
        serve_stdio(server, sys.stdin, sys.stdout)
        return 0
    # The bearer token comes from the environment so it never shows in a process list.
    httpd = make_http_server(server, args.host, args.port, os.environ.get("APEX_MCP_TOKEN"))
    sys.stderr.write(f"apex MCP server on http://{args.host}:{httpd.server_port}{MCP_PATH}\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
