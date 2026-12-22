"""ASGI middleware: enforce agent policy on every gateway protocol.

Governed routes (OpenAI chat + responses, Anthropic messages, Ollama /api/*,
model listings). Identity comes from headers ``X-MipMoE-Agent-Id`` and
``X-MipMoE-User-Id``; ``X-MipMoE-Action`` may declare extra, riskier actions
(comma separated) that must also pass. Tools declared in the request body are
classified by name; a declared tool that implies a denied action blocks the
request. Bodies are hashed for the log, never stored (unless opt-in verbose).

Mount: ``install(app)`` (one line in server/app.py). Binds nothing itself; the
gateway is served on 127.0.0.1 only (see ``loopback_only``).
"""
from __future__ import annotations

import ipaddress
import json

from .enforce import PolicyDenied, enforce, mode
from .policy import ANONYMOUS, Decision, PolicyStore

AGENT_HEADER = b"x-mipmoe-agent-id"
USER_HEADER = b"x-mipmoe-user-id"
ACTION_HEADER = b"x-mipmoe-action"
LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
GOVERNED_PREFIXES = ("/v1/", "/api/")
READ_PATHS = frozenset(
    {"/v1/models", "/v1/messages/count_tokens", "/api/tags", "/api/show", "/api/ps", "/api/version"}
)
DRAFT_PATHS = frozenset(
    {"/v1/chat/completions", "/v1/messages", "/v1/responses", "/api/chat", "/api/generate", "/api/embed"}
)


def loopback_only(host: str) -> str:
    """Return ``host`` if it is a loopback address, else raise (safety law)."""
    if host not in LOOPBACK:
        raise ValueError(f"refusing to bind {host!r}: MipMoE binds 127.0.0.1 only")
    return host


def peer_is_loopback(client) -> bool:
    """False only for a real non-loopback peer; no peer info (tests, unix sockets) is allowed."""
    host = client[0] if client else None
    if host in (None, "localhost", "testclient"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def route_action(path: str) -> str | None:
    """Base action for a gateway path; None for ungoverned paths."""
    if not path.startswith(GOVERNED_PREFIXES):
        return None
    if path in READ_PATHS:
        return "read"
    if path in DRAFT_PATHS:
        return "draft"
    return f"unknown:{path}"


def declared_tools(body: bytes) -> list[str]:
    try:
        data = json.loads(body)
    except ValueError:
        return []
    tools = data.get("tools") if isinstance(data, dict) else None
    names = []
    for tool in tools if isinstance(tools, list) else []:
        if isinstance(tool, dict):
            inner = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            name = inner.get("name")
            if isinstance(name, str):
                names.append(name)
    return names


def _headers(scope: dict) -> dict[bytes, str]:
    return {k.lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}


async def _read_body(receive) -> tuple[bytes, list[dict]]:
    chunks, messages = [], []
    while True:
        message = await receive()
        messages.append(message)
        if message["type"] != "http.request":
            break
        chunks.append(message.get("body", b""))
        if not message.get("more_body"):
            break
    return b"".join(chunks), messages


def _replay(messages: list[dict], receive):
    queue = list(messages)

    async def replay():
        return queue.pop(0) if queue else await receive()

    return replay


async def _deny(send, decision_text: str, status: int = 403) -> None:
    payload = json.dumps(
        {"error": {"type": "mipmoe_policy_denied", "message": decision_text}}
    ).encode("utf-8")
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(payload)).encode())]})
    await send({"type": "http.response.body", "body": payload})


class GovernanceMiddleware:
    def __init__(self, app, store: PolicyStore | None = None) -> None:
        self.app = app
        self.store = store

    async def __call__(self, scope, receive, send):
        governed = scope["type"] == "http" and mode() != "off"
        if governed and not peer_is_loopback(scope.get("client")):
            return await _deny(send, "MipMoE serves loopback peers only (127.0.0.1)")
        action = route_action(scope["path"]) if governed else None
        if action is None:
            return await self.app(scope, receive, send)
        headers = _headers(scope)
        agent = headers.get(AGENT_HEADER, "").strip() or ANONYMOUS
        body, messages = (b"", []) if scope["method"] == "GET" else await _read_body(receive)
        extra = [a.strip() for a in headers.get(ACTION_HEADER, "").split(",") if a.strip()]
        store = self.store or PolicyStore()
        manifest = store.load(agent) if agent != ANONYMOUS else None
        claimed_user = headers.get(USER_HEADER, "").strip()
        if manifest and claimed_user and claimed_user != manifest.delegating_user_id:
            return await _deny(send, str(PolicyDenied(
                Decision(False, action, "delegating user does not match the manifest", agent))))
        actions = [action, *extra]
        for name in declared_tools(body):
            implied = manifest.classify_tool(name) if manifest else None
            if implied:
                actions.append(implied)
        try:
            for item in dict.fromkeys(actions):
                enforce(agent, item, tool=None, body=body or None, endpoint=scope["path"], store=store)
        except PolicyDenied as exc:
            return await _deny(send, str(exc))
        return await self.app(scope, _replay(messages, receive) if messages else receive, send)


def install(app, store: PolicyStore | None = None) -> None:
    app.add_middleware(GovernanceMiddleware, store=store)
