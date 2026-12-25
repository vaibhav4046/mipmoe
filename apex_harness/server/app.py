"""OpenAI + Anthropic + Ollama compatible gateway for the Apex harness.

Complements ``server/guardrail_proxy.py`` (RAM admission control + Control
Center UI) rather than duplicating it: the guardrail proxy owns guardrails and
telemetry, this app owns client-protocol compatibility in front of a local
llama-server backend.

It never fabricates a completion: when no backend is reachable, every
inference request fails loudly with HTTP 503, and a stream the backend cut
short ends in the protocol's error event, never in a normal stop.

Wire formats follow, and are cited at each mapping:
  * llama-server README (tools/server/README.md): /tokenize, /apply-template,
    /props, /health, ``cache_prompt``, ``id_slot``, ``timings``, usage.
  * Anthropic Messages docs: streaming events, thinking blocks, prompt
    caching usage fields, /v1/messages/count_tokens.
  * OpenAI Responses reference + Codex CLI's SSE parser (see
    ``proxy_middleware/responses_api.py``).
  * Ollama docs/api.md: /api/show, /api/ps.

Run:    apex serve-api --port 8081
Import: apex_harness.server.app:app
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import re
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import auth, connectors, registry
from .. import proxy_middleware as mw
from .. import router as workload_router
from ..daemon.sampling import apply_sampling_defaults
from ..governance import install as install_governance
from ..tokenomics import install as install_tokenomics
from . import agent_api, browser_api, library_api, models_api, remote_api, schedule_api, shell, site_gate, sites_api, swarm_api, ui_pages

# llama-server listens on 8080 by default. 8088 is `apex ui`, i.e. this app.
DEFAULT_BACKEND_URL = "http://127.0.0.1:8080"
BACKEND_URL = os.environ.get("APEX_BACKEND_URL", DEFAULT_BACKEND_URL).rstrip("/")
REGISTRY_PATH = Path(__file__).resolve().parents[2] / "registry" / "models.json"
STARTED_AT = time.time()
FALLBACK_QWEN4_MODEL = "qwen4-35b-a3b"
CLAUDE_ALIASES = (
    "claude-fable-5-2",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-sonnet-4-5",
    "claude-haiku-4-5",
    "claude-opus-4-1",
)
# Header value when the middleware is off (APEX_MIDDLEWARE=0): llama-server
# still reuses the prompt prefix cache on its own (cache_prompt defaults true).
CACHE_CONTROL_NOTE = "consumed; Anthropic cache_control maps to backend prefix caching"
CHAT_PATH = "/v1/chat/completions"
COMPLETE_FINISH_REASONS = ("stop", "tool_calls")

# Loop protection: every upstream request carries this instance's id.
INSTANCE_ID = uuid.uuid4().hex
HOP_HEADER = "x-apex-hop"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0", "::"})

# Hold-and-retry window for a backend that is restarting (APEX_BACKEND_HOLD_S).
DEFAULT_HOLD_S = 5.0
MAX_HOLD_S = 300.0
HOLD_POLL_S = 0.25
GONE_POLL_S = 0.25           # how often a long answer checks that somebody still waits for it
PROBE_TIMEOUT_S = 2.0
TOKENIZE_TIMEOUT_S = 30.0
# Local backends do not sign reasoning; the field is required by the block shape.
THINKING_SIGNATURE = "apex-unsigned"

app = FastAPI(title="Apex API Server", version="1.1.0")
install_governance(app)  # agent policy + provenance; passthrough for anonymous traffic unless configured
install_tokenomics(app)  # GET /metrics/tokenomics, fed by real response usage
# Before the two above, so nothing reads a request that is not signed in. It also answers other websites (sites.py).
app.add_middleware(site_gate.AuthMiddleware)
# A web page that points its own host name at 127.0.0.1 (DNS rebinding) sends that name in Host, so it is refused.
# Added last, so it runs before every other middleware.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=[
    "127.0.0.1", "localhost", *filter(None, os.environ.get("APEX_ALLOWED_HOSTS", "").split(","))])
app.include_router(swarm_api.router)  # the team behind /ui/swarm
app.include_router(agent_api.router)  # the agent behind /ui/chat
app.include_router(shell.router)  # the app: /app
app.include_router(schedule_api.router)  # tasks that start the agent at a time
app.include_router(models_api.router)  # /ui/api/machine and /ui/api/models
app.include_router(remote_api.router)  # phone access: /ui/api/remote
app.include_router(sites_api.router)  # websites that may use the model: /connect and /ui/api/sites
app.include_router(library_api.router)  # skills and connectors
app.include_router(browser_api.router)  # the browser and the web search of the chat
app.include_router(ui_pages.router)  # Control Center pages, static assets and /ui/api/* panels
logger = logging.getLogger(__name__)
ROUTE_DISABLED = "0"


def route_annotation(messages: list[dict]) -> dict | None:
    """Classify and plan one request; None when APEX_ROUTE=0."""
    if os.environ.get("APEX_ROUTE", "1") == ROUTE_DISABLED:
        return None
    workload = workload_router.classify(messages)
    plan = workload_router.route(workload, workload_router.estimate_tokens(messages))
    logger.info("route workload=%s plan=%s", workload, json.dumps(plan, sort_keys=True))
    return plan


def route_headers(plan: dict | None) -> dict:
    """Annotation only: the response body is never changed by routing."""
    if plan is None:
        return {}
    return {"X-Apex-Route": workload_router.compact_plan(plan)}


def _registry_models() -> list[dict]:
    try:
        return registry.load(REGISTRY_PATH)["models"]
    except (OSError, ValueError):
        return []


def _registry_qwen4_id() -> str:
    for entry in _registry_models():
        model_id = str(entry.get("id", ""))
        name = str(entry.get("name", ""))
        if model_id.startswith("qwen4") or name.lower().startswith("qwen4"):
            return model_id or FALLBACK_QWEN4_MODEL
    return FALLBACK_QWEN4_MODEL


QWEN4_MODEL = _registry_qwen4_id()


def resolve_model(model: str) -> str:
    """Claude aliases (claude-*) map to the registry's Qwen4 model id."""
    return QWEN4_MODEL if model.lower().startswith("claude-") else model


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class BackendDown(Exception):
    """No usable upstream: unreachable, or it is this gateway itself."""

    def __init__(self, detail: str, self_referential: bool = False) -> None:
        super().__init__(detail)
        self.self_referential = self_referential


def _backend_unreachable(
    exc: Exception, headers: dict | None = None, anthropic: bool = False
) -> JSONResponse:
    if getattr(exc, "self_referential", False):
        error = {
            "type": "apex_backend_self_referential",
            "message": (
                f"Refusing to proxy to {BACKEND_URL}: {exc}. Point APEX_BACKEND_URL at the "
                f"inference backend (llama-server default: {DEFAULT_BACKEND_URL})."
            ),
        }
    else:
        error = {
            "type": "apex_backend_unreachable",
            "message": f"No inference backend reachable at {BACKEND_URL}: {exc}",
        }
    content: dict = {"error": error}
    if anthropic:  # Anthropic error envelope: {"type": "error", "error": {...}}
        content = {"type": "error", **content}
    return JSONResponse(status_code=503, headers=headers, content=content)


def _openai_error(
    status: int, error_type: str, message: str, headers: dict | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        headers=headers,
        content={"error": {"type": error_type, "message": message}},
    )


def _anthropic_error(status: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"type": "error", "error": {"type": "api_error", "message": message}},
    )


async def _error_body(response: httpx.Response) -> dict:
    payload = await response.aread()
    try:
        return json.loads(payload)
    except ValueError:
        return {
            "error": {
                "type": "apex_backend_error",
                "message": payload.decode("utf-8", "replace")[:1000],
            }
        }


async def _json_body(request: Request) -> dict | None:
    try:
        body = await request.json()
    except Exception:
        return None
    return body if isinstance(body, dict) else None


# ---------------------------------------------------------------------------
# Upstream access: self-proxy refusal, hop header, hold-and-retry
# ---------------------------------------------------------------------------


def _self_referential(request: Request) -> str | None:
    """Why the upstream is this very app, or None when it is a real backend.

    Two checks: the upstream address equals the listener this request arrived
    on, and (for aliases and proxy chains) the request already carries this
    instance's hop id, i.e. it is our own upstream call coming back.
    """
    if INSTANCE_ID in request.headers.get(HOP_HEADER, "").split(","):
        return "the request already passed through this gateway (proxy loop)"
    server = request.scope.get("server")
    if not server:
        return None
    host, port = server
    upstream = httpx.URL(BACKEND_URL)
    upstream_port = upstream.port or (443 if upstream.scheme == "https" else 80)
    same_host = upstream.host == host or {upstream.host, host} <= LOOPBACK_HOSTS
    if same_host and upstream_port == port:
        return "that address is this gateway's own listener"
    return None


def _hop_headers(request: Request) -> dict:
    seen = request.headers.get(HOP_HEADER)
    return {HOP_HEADER: f"{seen},{INSTANCE_ID}" if seen else INSTANCE_ID}


def _hold_window() -> float:
    """Seconds to keep retrying a refused upstream connection before a 503."""
    raw = os.environ.get("APEX_BACKEND_HOLD_S")
    if raw is None:
        # pytest exports PYTEST_CURRENT_TEST while a test runs: tests that do
        # not opt in must fail fast instead of waiting out the window.
        return 0.0 if "PYTEST_CURRENT_TEST" in os.environ else DEFAULT_HOLD_S
    try:
        return max(0.0, min(float(raw), MAX_HOLD_S))
    except ValueError:
        return DEFAULT_HOLD_S


async def _is_loading(response: httpx.Response) -> bool:
    """llama-server answers 503 ``unavailable_error`` while the model loads."""
    data = await _error_body(response)
    error = data.get("error") if isinstance(data, dict) else None
    return isinstance(error, dict) and error.get("type") == "unavailable_error"


async def _unless_gone(request: Request, call):
    """``call``, cancelled when the caller hangs up. The engine has one place; it must not write for nobody."""
    task = asyncio.ensure_future(call)
    while not (await asyncio.wait({task}, timeout=GONE_POLL_S))[0]:
        if await request.is_disconnected():
            task.cancel()
            await asyncio.wait({task})
            raise BackendDown("the caller hung up")
    return task.result()


async def _post_upstream(
    request: Request, path: str, payload: dict, stream: bool
) -> tuple[httpx.AsyncClient, httpx.Response]:
    """POST to the backend; the caller closes both returned objects.

    A refused connection, or llama-server's "Loading model" 503, is retried
    until the hold window ends so a watchdog restart does not drop the client.
    Nothing has been generated at that point, so the retry cannot duplicate.
    """
    reason = _self_referential(request)
    if reason:
        raise BackendDown(reason, self_referential=True)
    if path == CHAT_PATH and mw.enabled():
        # 1-2 bit quants loop without these; a value the client sent always wins
        served = os.environ.get("APEX_MODEL_FILE") or str(payload.get("model") or "")
        payload = apply_sampling_defaults(payload, served)
    deadline = time.monotonic() + _hold_window()
    client = httpx.AsyncClient(timeout=None, **auth.client_options(BACKEND_URL))
    while True:
        upstream = client.build_request(
            "POST", f"{BACKEND_URL}{path}", json=payload, headers=_hop_headers(request)
        )
        try:
            sent = client.send(upstream, stream=stream)
            response = await (sent if stream else _unless_gone(request, sent))
        except BackendDown:
            await client.aclose()
            raise
        except httpx.HTTPError as exc:
            if isinstance(exc, httpx.ConnectError) and time.monotonic() < deadline:
                await asyncio.sleep(HOLD_POLL_S)
                continue
            await client.aclose()
            raise BackendDown(str(exc)) from exc
        if response.status_code == 401 and auth.token_for(BACKEND_URL):
            await response.aclose()
            await client.aclose()
            raise BackendDown("the engine does not accept the Apex token. It keeps the token that it started with: "
                              "stop the engine and start it again")
        if response.status_code != 503 or time.monotonic() >= deadline:
            return client, response
        try:
            loading = await _is_loading(response)
        except httpx.HTTPError as exc:
            await response.aclose()
            await client.aclose()
            raise BackendDown(str(exc)) from exc
        if not loading:
            return client, response
        await response.aclose()
        await asyncio.sleep(HOLD_POLL_S)


async def _probe(
    request: Request, method: str, path: str, payload: dict | None = None,
    timeout: float = PROBE_TIMEOUT_S,
) -> httpx.Response | None:
    """One short metadata call to the backend; None when it cannot be made."""
    if _self_referential(request):
        return None
    try:
        async with httpx.AsyncClient(timeout=timeout, **auth.client_options(BACKEND_URL)) as client:
            return await client.request(
                method, f"{BACKEND_URL}{path}", json=payload, headers=_hop_headers(request)
            )
    except httpx.HTTPError:
        return None


async def _total_slots(request: Request) -> int | None:
    """Backend slot count: APEX_BACKEND_SLOTS, else GET /props ``total_slots``."""
    try:
        return int(os.environ["APEX_BACKEND_SLOTS"])
    except (KeyError, ValueError):
        pass
    response = await _probe(request, "GET", "/props")
    try:
        return int(response.json()["total_slots"]) if response is not None else None
    except (ValueError, KeyError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Middleware wiring (all of it is skipped when APEX_MIDDLEWARE=0)
# ---------------------------------------------------------------------------


def _mw_request(payload: dict) -> dict:
    """Request side: count the request and give the tool list one canonical form.

    The messages go on as the client sent them. The engine keeps old reasoning and has read it, so a turn that the gateway
    changes is read again from there, with all that follows it.
    """
    if not mw.enabled():
        return payload
    mw.COUNTERS.bump("requests_seen")
    stable, changed = mw.stabilize({k: v for k, v in payload.items() if k != "messages"})
    if changed:
        mw.COUNTERS.bump("canonicalisations_applied")
    return {**payload, **stable}


def _mw_usage(payload: dict) -> None:
    if mw.enabled():
        mw.COUNTERS.record_upstream(payload)


def _mw_tool_calls(
    calls: list[dict], tools: list | None, finish_reason: str | None
) -> tuple[list[dict], str | None]:
    """Response side: run ``{"id","name","arguments"}`` calls through the shield."""
    if not mw.enabled() or not calls:
        return calls, None
    # Closing cut-off JSON is only safe when the backend says the turn ended
    # on its own; a token limit or a missing finish reason means data is gone.
    results = mw.shield_calls(
        calls,
        tools,
        truncated=finish_reason not in COMPLETE_FINISH_REASONS,
        strict_schema=mw.strict_schema(),
    )
    mw.COUNTERS.bump("tool_calls_seen", len(results))
    mw.COUNTERS.bump("tool_calls_repaired", sum(1 for r in results if r.repairs and not r.error))
    mw.COUNTERS.bump("tool_calls_rejected", sum(1 for r in results if r.error))
    mw.COUNTERS.bump("tool_calls_schema_invalid", sum(1 for r in results if r.schema_errors))
    errors = [r.error for r in results if r.error]
    if errors:
        return [], "model produced an unusable tool call: " + "; ".join(errors)
    return [{"id": r.id, "name": r.name, "arguments": r.arguments} for r in results], None


def _openai_call(call: dict) -> dict:
    return {
        "id": call["id"],
        "type": "function",
        "function": {"name": call["name"], "arguments": call["arguments"]},
    }


def _shield_completion(data: dict, tools: list | None) -> tuple[dict, str | None]:
    """Shield every tool call of a non-stream chat completion."""
    if not mw.enabled():
        return data, None
    choices = []
    for choice in data.get("choices") or []:
        message = choice.get("message") or {}
        raw = message.get("tool_calls")
        if raw:
            flat = [
                {
                    "id": call.get("id", ""),
                    "name": (call.get("function") or {}).get("name", ""),
                    "arguments": (call.get("function") or {}).get("arguments"),
                }
                for call in raw
                if isinstance(call, dict)
            ]
            calls, error = _mw_tool_calls(flat, tools, choice.get("finish_reason"))
            if error:
                return data, error
            message = {**message, "tool_calls": [_openai_call(call) for call in calls]}
            choice = {**choice, "message": message}
        choices.append(choice)
    return {**data, "choices": choices}, None


class _StreamTally:
    """What one upstream chat stream reported.

    ponytail: first choice only; streams with n>1 are not translated.
    """

    def __init__(self) -> None:
        self.usage: dict = {}
        self.timings: dict = {}
        self.finish_reason: str | None = None
        self.error: str | None = None
        self.done = False
        self.tool_calls = mw.ToolCallBuffer()

    def feed(self, line: bytes) -> dict | None:
        """Record one SSE line; return the delta of a data chunk, else None."""
        if _is_done(line):
            self.done = True
            return None
        event = _sse_json(line)
        return None if event is None else self.observe(event)

    def observe(self, event: dict) -> dict:
        """Record one chunk and return the first choice's delta."""
        if event.get("usage"):
            self.usage = event["usage"]
        if event.get("timings"):
            self.timings = event["timings"]
        if event.get("error"):  # llama-server reports mid-stream failures in-band
            detail = event["error"]
            self.error = str(detail.get("message") if isinstance(detail, dict) else detail)
        choice = (event.get("choices") or [{}])[0]
        if choice.get("finish_reason"):
            self.finish_reason = choice["finish_reason"]
        delta = choice.get("delta") or {}
        for fragment in delta.get("tool_calls") or []:
            if isinstance(fragment, dict):
                self.tool_calls.add(fragment)
        return delta

    def failure(self) -> str | None:
        """Why this stream must not be presented as a finished generation."""
        if self.error:
            return f"backend error during generation: {self.error}"
        if self.finish_reason is None and not self.done:
            return "backend stream ended without a finish reason or [DONE]"
        return None

    def calls(self, tools: list | None) -> tuple[list[dict], str | None]:
        if self.error:
            return [], f"backend error during generation: {self.error}"
        return _mw_tool_calls(self.tool_calls.calls(), tools, self.finish_reason)

    def record_usage(self) -> None:
        _mw_usage({"usage": self.usage, "timings": self.timings})


async def _sse_lines(response: httpx.Response):
    buffer = b""
    async for chunk in response.aiter_bytes():
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            yield line
    if buffer:
        yield buffer


def _is_done(line: bytes) -> bool:
    line = line.strip()
    return line.startswith(b"data:") and line[5:].strip() == b"[DONE]"


def _sse_json(line: bytes) -> dict | None:
    """The JSON object of one ``data:`` line; None for anything else."""
    line = line.strip()
    if not line.startswith(b"data:"):
        return None
    try:
        event = json.loads(line[5:])
    except ValueError:  # includes the [DONE] marker
        return None
    return event if isinstance(event, dict) else None


# The local models read text only. The note tells the model, so that it does not invent what it never saw.
OMITTED_NOTE = "[{} omitted: this local model reads text only]"


def _text_of(content) -> str:
    """Flatten Anthropic text content (string or block list) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return _text_of(content.get("text", ""))
    parts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
        elif isinstance(block, dict) and block.get("type") in ("image", "document"):
            parts.append(OMITTED_NOTE.format(block["type"]))
        elif isinstance(block, str):
            parts.append(block)
    return "".join(parts)


# ---------------------------------------------------------------------------
# Anthropic Messages <-> chat completions
# ---------------------------------------------------------------------------


# Claude Code starts its system prompt with this header, and its cch value changes with each request, so the engine's prompt
# cache never gets past it. llama.cpp edits it in its own /v1/messages converter (server-chat.cpp), which is not used here.
_BILLING_HEADER = re.compile(r"\Ax-anthropic-billing-header:(?:[ \t]*\w+=[^;\n]*;)*\s*")


def _without_billing_header(body: dict) -> dict:
    system = body.get("system")
    if isinstance(system, str):
        return {**body, "system": _BILLING_HEADER.sub("", system)}
    if isinstance(system, list):
        return {**body, "system": [{**block, "text": _BILLING_HEADER.sub("", str(block.get("text", "")))}
                                   if isinstance(block, dict) and block.get("type") == "text" else block for block in system]}
    return body


def anthropic_to_openai(body: dict) -> dict:
    """Translate an Anthropic Messages request into an OpenAI chat request.

    text -> content, assistant tool_use -> tool_calls, tool_result -> role tool,
    assistant thinking -> reasoning_content (llama-server's field for parsed
    reasoning; redacted_thinking has no local meaning and is dropped).
    cache_control markers are consumed here and mapped by the endpoint.
    """
    messages: list[dict] = []
    system = _text_of(_without_billing_header(body).get("system"))
    if system:
        messages.append({"role": "system", "content": system})

    for msg in body.get("messages", []):
        role = msg.get("role", "user")
        content = msg.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[dict] = []
        tool_results: list[dict] = []
        for block in content or []:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "text":
                text_parts.append(str(block.get("text", "")))
            elif block_type in ("image", "document"):
                text_parts.append(OMITTED_NOTE.format(block_type))
            elif block_type == "thinking":
                thinking_parts.append(str(block.get("thinking", "")))
            elif block_type == "tool_use":
                tool_calls.append(
                    {
                        "id": block.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
                        },
                    }
                )
            elif block_type == "tool_result":
                result = block.get("content")
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id", ""),
                        "content": result if isinstance(result, str) else _text_of(result),
                    }
                )

        reasoning = (
            {"reasoning_content": "".join(thinking_parts)}
            if role == "assistant" and any(thinking_parts)
            else {}
        )
        # OpenAI expects tool messages before any following user text.
        messages.extend(tool_results)
        if tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": "".join(text_parts) or None,
                    **reasoning,
                    "tool_calls": tool_calls,
                }
            )
        elif text_parts or not tool_results:
            messages.append({"role": role, "content": "".join(text_parts), **reasoning})

    payload: dict = {
        "model": resolve_model(str(body.get("model", ""))),
        "messages": messages,
        "max_tokens": int(body.get("max_tokens") or 4096),
        "stream": bool(body.get("stream", False)),
    }

    tools = [
        {
            "type": "function",
            "function": {
                "name": tool.get("name", ""),
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
            },
        }
        for tool in body.get("tools") or []
        if isinstance(tool, dict)
    ]
    if tools:
        payload["tools"] = tools
        choice = body.get("tool_choice") or {}
        named = {"type": "function", "function": {"name": choice.get("name", "")}}
        mapped = {"auto": "auto", "any": "required", "none": "none", "tool": named}.get(choice.get("type"))
        if mapped:
            payload["tool_choice"] = mapped

    for key in ("temperature", "top_p"):
        if key in body:
            payload[key] = body[key]
    if body.get("stop_sequences"):
        payload["stop"] = body["stop_sequences"]
    return payload


def _stop_reason(finish_reason: str | None) -> str:
    return {
        "tool_calls": "tool_use",
        "length": "max_tokens",
        "stop": "end_turn",
        None: "end_turn",
    }.get(finish_reason, "end_turn")


def _anthropic_usage(usage: dict) -> dict:
    """Anthropic usage from upstream chat usage.

    Prompt caching doc: total input = cache_read_input_tokens +
    cache_creation_input_tokens + input_tokens. The cached share is reported
    only when the upstream stated it (usage.prompt_tokens_details.cached_tokens).
    """
    prompt = int(usage.get("prompt_tokens", 0))
    result = {"input_tokens": prompt, "output_tokens": int(usage.get("completion_tokens", 0))}
    details = usage.get("prompt_tokens_details") or {}
    if "cached_tokens" in details:
        cached = int(details["cached_tokens"] or 0)
        result["input_tokens"] = max(prompt - cached, 0)
        result["cache_read_input_tokens"] = cached
    return result


def openai_to_anthropic(data: dict, requested_model: str) -> dict:
    """Translate a non-stream OpenAI chat completion into an Anthropic message."""
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    blocks: list[dict] = []
    if message.get("reasoning_content"):  # thinking block: {type, thinking, signature}
        blocks.append(
            {
                "type": "thinking",
                "thinking": str(message["reasoning_content"]),
                "signature": THINKING_SIGNATURE,
            }
        )
    text = _text_of(message.get("content"))
    if text:
        blocks.append({"type": "text", "text": text})
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except ValueError:  # only reachable with the repair shield disabled
            arguments = {"_raw": function.get("arguments")}
        blocks.append(
            {
                "type": "tool_use",
                "id": call.get("id", ""),
                "name": function.get("name", ""),
                "input": arguments,
            }
        )
    if not blocks:
        blocks.append({"type": "text", "text": ""})

    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": blocks,
        "stop_reason": _stop_reason(choice.get("finish_reason")),
        "stop_sequence": None,
        "usage": _anthropic_usage(data.get("usage") or {}),
    }


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _block_delta(index: int, delta: dict) -> str:
    return _sse(
        "content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta}
    )


def _block_stop(index: int) -> str:
    return _sse("content_block_stop", {"type": "content_block_stop", "index": index})


async def _anthropic_sse(
    response: httpx.Response, client: httpx.AsyncClient, requested_model: str, tools: list | None
):
    """Re-emit OpenAI SSE chunks as Anthropic Messages stream events.

    Event flow per the Anthropic streaming doc: message_start, then per block
    content_block_start / content_block_delta / content_block_stop, then
    message_delta and message_stop. Reasoning becomes a ``thinking`` block
    (thinking_delta, then one signature_delta before its stop). A tool call
    is emitted only once complete and repaired: one input_json_delta carrying
    the whole arguments JSON.
    """
    tally = _StreamTally()
    index = -1
    open_kind: str | None = None

    def switch(kind: str | None) -> str:
        """Close the open block and, unless ``kind`` is None, open the next."""
        nonlocal index, open_kind
        if kind == open_kind:
            return ""
        events = ""
        if open_kind == "thinking":
            events += _block_delta(
                index, {"type": "signature_delta", "signature": THINKING_SIGNATURE}
            )
        if open_kind is not None:
            events += _block_stop(index)
        open_kind = kind
        if kind is not None:
            index += 1
            block = (
                {"type": "thinking", "thinking": "", "signature": ""}
                if kind == "thinking"
                else {"type": "text", "text": ""}
            )
            events += _sse(
                "content_block_start",
                {"type": "content_block_start", "index": index, "content_block": block},
            )
        return events

    def failure(message: str) -> str:
        return _sse("error", {"type": "error", "error": {"type": "api_error", "message": message}})

    try:
        yield _sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": f"msg_{uuid.uuid4().hex[:24]}",
                    "type": "message",
                    "role": "assistant",
                    "model": requested_model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        )
        async for line in _sse_lines(response):
            delta = tally.feed(line) or {}
            if delta.get("reasoning_content"):
                yield switch("thinking") + _block_delta(
                    index, {"type": "thinking_delta", "thinking": delta["reasoning_content"]}
                )
            if delta.get("content"):
                yield switch("text") + _block_delta(
                    index, {"type": "text_delta", "text": delta["content"]}
                )
        closing = switch(None)
        if closing:
            yield closing
        calls, error = tally.calls(tools)
        error = tally.failure() or error
        if error:
            yield failure(error)
            return
        for call in calls:
            index += 1
            block = {"type": "tool_use", "id": call["id"], "name": call["name"], "input": {}}
            yield (
                _sse(
                    "content_block_start",
                    {"type": "content_block_start", "index": index, "content_block": block},
                )
                + _block_delta(
                    index, {"type": "input_json_delta", "partial_json": call["arguments"] or "{}"}
                )
                + _block_stop(index)
            )
        yield _sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": _stop_reason(tally.finish_reason), "stop_sequence": None},
                "usage": _anthropic_usage(tally.usage),
            },
        )
        yield _sse("message_stop", {"type": "message_stop"})
    except httpx.HTTPError as exc:
        yield failure(f"backend stream interrupted: {exc}")
    finally:
        tally.record_usage()
        await response.aclose()
        await client.aclose()


async def _relay_bytes(response: httpx.Response, client: httpx.AsyncClient):
    try:
        async for chunk in response.aiter_bytes():
            yield chunk
    finally:
        await response.aclose()
        await client.aclose()


def _data_line(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n"


async def _shielded_chat_sse(
    response: httpx.Response, client: httpx.AsyncClient, tools: list | None
):
    """Relay a chat-completions stream, holding tool-call fragments back.

    Everything except ``delta.tool_calls`` passes through unchanged. The
    fragments are buffered and released as one complete, repaired call just
    before the chunk that carries the finish reason (or the end of stream).
    """
    tally = _StreamTally()
    template: dict = {}
    released = False

    def release() -> tuple[bytes, bool]:
        """(bytes to emit, whether the stream may continue)."""
        nonlocal released
        if released:
            return b"", True
        released = True
        calls, error = tally.calls(tools)
        if error:
            failure = {"error": {"type": "apex_invalid_tool_call", "message": error}}
            return _data_line(failure) + b"data: [DONE]\n\n", False
        if not calls:
            return b"", True
        delta = {"tool_calls": [{"index": i, **_openai_call(c)} for i, c in enumerate(calls)]}
        chunk = {**template, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        return _data_line(chunk), True

    try:
        async for line in _sse_lines(response):
            event = _sse_json(line)
            if event is None:
                if _is_done(line):
                    tally.done = True
                    pending, proceed = release()
                    if pending:
                        yield pending
                    if not proceed:
                        return
                yield line + b"\n"
                continue
            delta = tally.observe(event)
            choice = (event.get("choices") or [{}])[0]
            if delta.get("tool_calls"):
                template = {
                    k: v for k, v in event.items() if k not in ("choices", "usage", "timings")
                }
                rest = {k: v for k, v in delta.items() if k != "tool_calls"}
                if not choice.get("finish_reason") and not any(
                    rest.get(key) for key in ("content", "reasoning_content")
                ):
                    continue  # nothing but fragments in this chunk
                line = _data_line({**event, "choices": [{**choice, "delta": rest}]}).rstrip(b"\n")
            if choice.get("finish_reason") or tally.error:
                pending, proceed = release()
                if pending:
                    yield pending
                if not proceed:
                    return
            yield line + b"\n"
        if not released and tally.failure():  # cut off: say so, never fake an ending
            failure = {"error": {"type": "apex_backend_stream_incomplete", "message": tally.failure()}}
            yield _data_line(failure)
            return
        pending, _ = release()
        if pending:
            yield pending
    finally:
        tally.record_usage()
        await response.aclose()
        await client.aclose()


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


@app.get("/metrics/middleware")
async def metrics_middleware() -> JSONResponse:
    return JSONResponse({"enabled": mw.enabled(), **mw.COUNTERS.snapshot()})


def _registry_modified() -> float:
    """Registry file mtime; no per-model timestamps exist."""
    try:
        return REGISTRY_PATH.stat().st_mtime
    except OSError:
        return STARTED_AT


def _registry_modified_at() -> str:
    return datetime.fromtimestamp(_registry_modified(), tz=timezone.utc).isoformat()


@app.get("/v1/models")
async def list_models() -> JSONResponse:
    """Registry models plus the claude-* aliases that resolve_model accepts.

    Each entry carries both the OpenAI fields (object, created, owned_by) and
    the Anthropic ones (type, display_name, created_at), since both client
    families call this path.
    """
    created = _registry_modified()
    entries = [
        (str(entry["id"]), "apex", str(entry.get("name") or entry["id"]))
        for entry in _registry_models()
        if entry.get("id")
    ]
    entries += [(alias, "apex-alias", f"{alias} -> {QWEN4_MODEL}") for alias in CLAUDE_ALIASES]
    data = [
        {
            "id": model_id,
            "object": "model",
            "type": "model",
            "created": int(created),
            "created_at": _registry_modified_at(),
            "owned_by": owner,
            "display_name": display_name,
        }
        for model_id, owner, display_name in entries
    ]
    return JSONResponse(
        {
            "object": "list",
            "data": data,
            "has_more": False,
            "first_id": data[0]["id"] if data else None,
            "last_id": data[-1]["id"] if data else None,
        }
    )


@app.post(CHAT_PATH)
async def chat_completions(request: Request):
    body = await _json_body(request)
    if body is None:
        return _openai_error(400, "invalid_request_error", "invalid JSON body")

    stream = bool(body.get("stream", False))
    messages = body.get("messages")
    # A website does not see the plan, and its search for file paths takes minutes on a long text without spaces.
    headers = route_headers(
        None if site_gate.SITE in request.scope else route_annotation(messages if isinstance(messages, list) else [])
    )
    payload = _mw_request(body)
    tools = payload.get("tools")
    # A page in a browser is a person who waits: the memory job gives up the model. The job itself sends no such header.
    if request.headers.get("sec-fetch-site") or site_gate.SITE in request.scope:
        agent_api._stop_learning()
    try:
        client, response = await _post_upstream(request, CHAT_PATH, payload, stream)
    except BackendDown as exc:
        return _backend_unreachable(exc, headers)

    if stream:
        if response.status_code >= 400:
            data = await _error_body(response)
            await response.aclose()
            await client.aclose()
            return JSONResponse(data, status_code=response.status_code, headers=headers)
        relay = (
            _shielded_chat_sse(response, client, tools)
            if mw.enabled()
            else _relay_bytes(response, client)
        )
        return StreamingResponse(relay, media_type="text/event-stream", headers=headers)

    try:
        try:
            data = response.json()
        except ValueError:
            return _openai_error(
                502, "apex_backend_invalid_response", "backend returned a non-JSON body", headers
            )
        if response.status_code < 400 and isinstance(data, dict):
            _mw_usage(data)
            data, error = _shield_completion(data, tools)
            if error:
                return _openai_error(502, "apex_invalid_tool_call", error, headers)
        return JSONResponse(data, status_code=response.status_code, headers=headers)
    finally:
        await response.aclose()
        await client.aclose()


@app.post("/v1/messages")
async def messages(request: Request):
    body = await _json_body(request)
    if body is None:
        return _anthropic_error(400, "invalid JSON body")

    requested_model = str(body.get("model", ""))
    body = _without_billing_header(body)      # also before the slot is chosen from the system prompt
    payload = anthropic_to_openai(body)
    cache_note = CACHE_CONTROL_NOTE
    if mw.enabled():
        slots = await _total_slots(request) if mw.has_cache_control(body) else None
        cache_fields, cache_note = mw.cache_fields(body, slots)
        payload = {**_mw_request(payload), **cache_fields}
    if payload["stream"]:
        # Ask the backend for the final usage chunk (message_delta needs it).
        payload["stream_options"] = {"include_usage": True}
    tools = payload.get("tools")
    headers = {
        "X-Apex-Cache-Control": cache_note,
        "X-Apex-Backend-Model": payload["model"],
    }
    headers.update(route_headers(route_annotation(payload["messages"])))

    try:
        client, response = await _post_upstream(request, CHAT_PATH, payload, payload["stream"])
    except BackendDown as exc:
        return _backend_unreachable(exc, headers, anthropic=True)

    if response.status_code >= 400:
        data = await _error_body(response)
        await response.aclose()
        await client.aclose()
        detail = data.get("error") if isinstance(data, dict) else data
        message = detail.get("message") if isinstance(detail, dict) else str(detail or data)
        return _anthropic_error(response.status_code, message or "backend error")

    if payload["stream"]:
        return StreamingResponse(
            _anthropic_sse(response, client, requested_model, tools),
            media_type="text/event-stream",
            headers=headers,
        )

    try:
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            return _anthropic_error(502, "backend returned a non-JSON body")
        _mw_usage(data)
        data, error = _shield_completion(data, tools)
        if error:
            return _anthropic_error(502, error)
        return JSONResponse(
            openai_to_anthropic(data, requested_model), headers=headers
        )
    finally:
        await response.aclose()
        await client.aclose()


@app.post("/v1/messages/count_tokens")
async def count_tokens(request: Request):
    """Anthropic token counting: ``{"input_tokens": N}``.

    Exact when the backend renders and tokenizes the prompt itself
    (llama-server POST /apply-template -> ``prompt``, then POST /tokenize ->
    ``tokens``). Otherwise an estimate, flagged in ``X-Apex-Token-Count``.
    """
    body = await _json_body(request)
    if body is None:
        return _anthropic_error(400, "invalid JSON body")
    payload = anthropic_to_openai(body)
    chat = {"messages": payload["messages"]}
    flat = workload_router.message_text(payload["messages"])
    if payload.get("tools"):
        chat["tools"] = payload["tools"]
        flat += "\n" + json.dumps(payload["tools"], ensure_ascii=False)

    quality, method = "exact", "apply-template+tokenize"
    rendered = await _probe(request, "POST", "/apply-template", chat, TOKENIZE_TIMEOUT_S)
    try:
        prompt = rendered.json()["prompt"] if rendered is not None and rendered.status_code == 200 else None
    except (ValueError, KeyError, TypeError):
        prompt = None
    if not isinstance(prompt, str):
        # No template rendering: the tokenizer still counts the raw text, but
        # chat-template tokens are missing, so this is not the prompt size.
        prompt, quality, method = flat, "estimated", "tokenize-without-chat-template"
    tokenized = await _probe(
        request, "POST", "/tokenize",
        {"content": prompt, "add_special": quality == "exact"}, TOKENIZE_TIMEOUT_S,
    )
    try:
        count = len(tokenized.json()["tokens"]) if tokenized is not None and tokenized.status_code == 200 else None
    except (ValueError, KeyError, TypeError):
        count = None
    if count is None:
        count = len(flat.encode("utf-8")) // workload_router.BYTES_PER_TOKEN
        quality, method = "estimated", "bytes-per-token-heuristic"
    return JSONResponse(
        {"input_tokens": count},
        headers={"X-Apex-Token-Count": quality, "X-Apex-Token-Count-Method": method},
    )


# ---------------------------------------------------------------------------
# OpenAI Responses API (Codex CLI with wire_api = "responses")
# ---------------------------------------------------------------------------


async def _responses_sse(
    response: httpx.Response, client: httpx.AsyncClient, requested_model: str, tools: list | None
):
    stream = mw.responses_api.ResponseStream(requested_model)
    tally = _StreamTally()
    try:
        yield stream.start()
        async for line in _sse_lines(response):
            delta = tally.feed(line) or {}
            if delta.get("reasoning_content"):
                yield stream.reasoning_delta(str(delta["reasoning_content"]))
            if delta.get("content"):
                yield stream.text_delta(_text_of(delta["content"]))
        calls, error = tally.calls(tools)
        if tally.failure():
            yield stream.fail(tally.failure())
        elif error:
            yield stream.fail(error, "invalid_tool_call")
        else:
            yield stream.finish(calls, tally.finish_reason, tally.usage)
    except httpx.HTTPError as exc:
        yield stream.fail(f"backend stream interrupted: {exc}")
    finally:
        tally.record_usage()
        await response.aclose()
        await client.aclose()


@app.post("/v1/responses")
async def responses(request: Request):
    body = await _json_body(request)
    if body is None:
        return _openai_error(400, "invalid_request_error", "invalid JSON body")
    if body.get("previous_response_id"):
        return _openai_error(
            400,
            "invalid_request_error",
            "previous_response_id is not supported: this gateway keeps no response state; "
            "send the full conversation in `input`",
        )

    requested_model = str(body.get("model", ""))
    payload, dropped = mw.responses_api.to_chat_request(body, resolve_model)
    payload = _mw_request(payload)
    tools = payload.get("tools")
    headers = {"X-Apex-Backend-Model": payload["model"]}
    if dropped:  # say what could not be carried over instead of losing it silently
        headers["X-Apex-Responses-Dropped"] = ",".join(sorted(set(dropped)))
    headers.update(route_headers(route_annotation(payload["messages"])))

    try:
        client, response = await _post_upstream(request, CHAT_PATH, payload, payload["stream"])
    except BackendDown as exc:
        return _backend_unreachable(exc, headers)

    if response.status_code >= 400:
        data = await _error_body(response)
        await response.aclose()
        await client.aclose()
        return JSONResponse(data, status_code=response.status_code, headers=headers)

    if payload["stream"]:
        return StreamingResponse(
            _responses_sse(response, client, requested_model, tools),
            media_type="text/event-stream",
            headers=headers,
        )

    try:
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            return _openai_error(
                502, "apex_backend_invalid_response", "backend returned a non-JSON body", headers
            )
        _mw_usage(data)
        data, error = _shield_completion(data, tools)
        if error:
            return _openai_error(502, "apex_invalid_tool_call", error, headers)
        return JSONResponse(
            mw.responses_api.chat_to_response(data, requested_model), headers=headers
        )
    finally:
        await response.aclose()
        await client.aclose()


# ---------------------------------------------------------------------------
# M21 web UI (hub, telemetry, connectors) - served by `apex ui` on 8088
# ---------------------------------------------------------------------------


def _hardware_profile() -> tuple[dict | None, str | None]:
    """Use the repo hardware probe when it is importable and working."""
    try:
        from server.hardware_probe import profile_as_dict
    except Exception as exc:  # not installed / missing psutil
        return None, f"hardware_probe unavailable: {type(exc).__name__}: {exc}"
    try:
        return profile_as_dict(), None
    except Exception as exc:
        return None, f"hardware_probe failed: {type(exc).__name__}: {exc}"


async def _backend_status(request: Request | None = None) -> dict:
    reason = _self_referential(request) if request is not None else None
    if reason:  # our own /health answering would look like a healthy backend
        return {
            "url": BACKEND_URL,
            "reachable": False,
            "status_code": None,
            "detail": f"self-referential upstream: {reason}",
        }
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            response = await client.get(f"{BACKEND_URL}/health")
        return {
            "url": BACKEND_URL,
            "reachable": True,
            "status_code": response.status_code,
            "detail": response.text[:200],
        }
    except Exception as exc:
        return {
            "url": BACKEND_URL,
            "reachable": False,
            "status_code": None,
            "detail": f"{type(exc).__name__}: {exc}",
        }


async def telemetry_payload(request: Request | None = None) -> dict:
    hardware, hardware_error = await asyncio.to_thread(_hardware_profile)      # it takes seconds; other requests go on
    disk_root = REGISTRY_PATH.parent if REGISTRY_PATH.parent.exists() else Path.cwd()
    usage = shutil.disk_usage(str(disk_root))
    return {
        "backend": await _backend_status(request),
        "server": {
            "status": "ok",
            "uptime_sec": round(time.time() - STARTED_AT, 1),
            "pid": os.getpid(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "registry": str(REGISTRY_PATH),
            "apex_home": str(connectors.home_root()),
        },
        "hardware": hardware,
        "hardware_error": hardware_error,
        "disk": {
            "free_gb": round(usage.free / 2**30, 2),
            "total_gb": round(usage.total / 2**30, 2),
        },
    }


@app.get("/ui/", response_class=HTMLResponse)
async def ui_hub(request: Request) -> HTMLResponse:
    return HTMLResponse(
        ui_pages.render_hub(_registry_models(), connectors.home_root(), str(request.base_url).rstrip("/"))
    )


@app.get("/ui/telemetry", response_class=HTMLResponse)
async def ui_telemetry(request: Request) -> HTMLResponse:
    return HTMLResponse(ui_pages.render_telemetry(await telemetry_payload(request)))


@app.get("/ui/connectors", response_class=HTMLResponse)
async def ui_connectors() -> HTMLResponse:
    return HTMLResponse(ui_pages.render_connectors(connectors.core.list_apps()))


@app.get("/ui/api/telemetry")
async def ui_api_telemetry(request: Request) -> JSONResponse:
    return JSONResponse(await telemetry_payload(request))


@app.get("/ui/api/connectors")
async def ui_api_connectors() -> JSONResponse:
    return JSONResponse({"connectors": connectors.list_connectors()})


# ---------------------------------------------------------------------------
# Ollama-compatible surface (/api/tags, /api/show, /api/ps, /api/chat,
# /api/generate). The same app serves it on any port, including :11434.
# ---------------------------------------------------------------------------

SIZE_NOTE = "size not reported: local weight size is not tracked in the registry"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ollama_details(entry: dict) -> dict:
    """The ``details`` object of /api/tags, /api/show and /api/ps."""
    family = str(entry.get("architecture") or "")
    active = entry.get("active_params_b")
    return {
        "parent_model": "",
        "format": "gguf",
        "family": family,
        "families": [family] if family else [],
        "parameter_size": f"{active}B" if active is not None else "",
        "quantization_level": "",
    }


def _registry_entry(model: str) -> dict | None:
    """Registry entry for an Ollama model name (a ``:tag`` suffix is ignored)."""
    wanted = {model, model.split(":", 1)[0]}
    return next((e for e in _registry_models() if str(e.get("id") or "") in wanted), None)


@app.get("/api/tags")
async def api_tags() -> JSONResponse:
    """Ollama model listing. Weight size is not tracked, so size stays 0."""
    modified_at = _registry_modified_at()
    models = []
    for entry in _registry_models():
        model_id = str(entry.get("id") or "")
        if not model_id:
            continue
        models.append(
            {
                "name": model_id,
                "model": model_id,
                "modified_at": modified_at,
                "size": 0,
                "note": SIZE_NOTE,
                "details": _ollama_details(entry),
            }
        )
    return JSONResponse({"models": models})


@app.post("/api/show")
async def api_show(request: Request) -> JSONResponse:
    """Ollama "Show Model Information", answered from the registry.

    Fields per docs/api.md: modelfile, parameters, template, details,
    model_info (context length lives at ``<architecture>.context_length``),
    capabilities. Only ``completion`` is advertised: /api/chat here does not
    forward tools.
    """
    body = await _json_body(request)
    if body is None:
        return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
    model = str(body.get("model") or body.get("name") or "")
    entry = _registry_entry(model)
    if entry is None:
        return JSONResponse(status_code=404, content={"error": f"model '{model}' not found"})
    details = _ollama_details(entry)
    family = details["family"] or "unknown"
    return JSONResponse(
        {
            "modelfile": f"# served by Apex from {entry.get('repo') or entry['id']}\nFROM {entry['id']}\n",
            "parameters": "",
            "template": "",
            "details": details,
            "model_info": {
                "general.architecture": family,
                "general.basename": str(entry.get("name") or entry["id"]),
                f"{family}.context_length": entry.get("context_length"),
            },
            "capabilities": ["completion"],
            "modified_at": _registry_modified_at(),
        }
    )


@app.get("/api/ps")
async def api_ps(request: Request) -> JSONResponse:
    """Ollama "List Running Models": whatever the backend says is loaded.

    Source is the backend's GET /v1/models; an unreachable backend means
    nothing is running. Sizes are not known here and stay 0.
    """
    response = await _probe(request, "GET", "/v1/models")
    try:
        loaded = response.json()["data"] if response is not None and response.status_code == 200 else []
    except (ValueError, KeyError, TypeError):
        loaded = []
    models = []
    for item in loaded if isinstance(loaded, list) else []:
        model_id = str(item.get("id") or "") if isinstance(item, dict) else ""
        if model_id:
            models.append(
                {
                    "name": model_id,
                    "model": model_id,
                    "size": 0,
                    "size_vram": 0,
                    "digest": "",
                    "note": SIZE_NOTE,
                    "details": _ollama_details(_registry_entry(model_id) or {}),
                }
            )
    return JSONResponse({"models": models})


def _ollama_line(model: str, mode: str, text: str, done: bool) -> str:
    if mode == "chat":
        piece = {
            "model": model,
            "created_at": _now_iso(),
            "message": {"role": "assistant", "content": text},
            "done": done,
        }
    else:
        piece = {"model": model, "created_at": _now_iso(), "response": text, "done": done}
    return json.dumps(piece, ensure_ascii=True) + "\n"


def _ollama_result(data: dict, model: str, mode: str) -> dict:
    choice = (data.get("choices") or [{}])[0]
    text = _text_of((choice.get("message") or {}).get("content"))
    if mode == "chat":
        return {
            "model": model,
            "created_at": _now_iso(),
            "message": {"role": "assistant", "content": text},
            "done": True,
        }
    return {"model": model, "created_at": _now_iso(), "response": text, "done": True}


async def _ollama_ndjson(
    response: httpx.Response, client: httpx.AsyncClient, model: str, mode: str
):
    """Re-emit the backend OpenAI SSE stream as Ollama NDJSON lines."""
    tally = _StreamTally()
    try:
        async for line in _sse_lines(response):
            text = _text_of((tally.feed(line) or {}).get("content"))
            if text:
                yield _ollama_line(model, mode, text, False)
        if tally.failure():  # Ollama reports stream failures as an {"error": ...} line
            yield json.dumps({"error": tally.failure()}) + "\n"
            return
        yield _ollama_line(model, mode, "", True)
    except httpx.HTTPError as exc:
        yield json.dumps({"error": f"backend stream interrupted: {exc}"}) + "\n"
    finally:
        tally.record_usage()
        await response.aclose()
        await client.aclose()


async def _ollama_forward(request: Request, body: dict, messages: list[dict], mode: str):
    """Forward an Ollama request to the backend OpenAI endpoint and reshape it."""
    model = str(body.get("model") or "")
    # Ollama streams unless the client explicitly asks for stream: false.
    stream = bool(body.get("stream", True))
    payload = _mw_request({"model": model, "messages": messages, "stream": stream})
    try:
        client, response = await _post_upstream(request, CHAT_PATH, payload, stream)
    except BackendDown as exc:
        return _backend_unreachable(exc)

    if stream:
        if response.status_code >= 400:
            data = await _error_body(response)
            await response.aclose()
            await client.aclose()
            return JSONResponse(data, status_code=response.status_code)
        return StreamingResponse(
            _ollama_ndjson(response, client, model, mode),
            media_type="application/x-ndjson",
        )

    try:
        try:
            data = response.json()
        except ValueError:
            return _openai_error(
                502, "apex_backend_invalid_response", "backend returned a non-JSON body"
            )
        if response.status_code >= 400:
            return JSONResponse(data, status_code=response.status_code)
        _mw_usage(data)
        return JSONResponse(_ollama_result(data, model, mode), status_code=response.status_code)
    finally:
        await response.aclose()
        await client.aclose()


def _ollama_chat_messages(body: dict) -> list[dict]:
    messages = []
    for msg in body.get("messages") or []:
        if isinstance(msg, dict):
            messages.append(
                {"role": str(msg.get("role") or "user"), "content": msg.get("content") or ""}
            )
    return messages


@app.post("/api/chat")
async def api_chat(request: Request):
    body = await _json_body(request)
    if body is None:
        return _openai_error(400, "invalid_request_error", "invalid JSON body")
    return await _ollama_forward(request, body, _ollama_chat_messages(body), "chat")


@app.post("/api/generate")
async def api_generate(request: Request):
    body = await _json_body(request)
    if body is None:
        return _openai_error(400, "invalid_request_error", "invalid JSON body")
    messages = [{"role": "user", "content": str(body.get("prompt") or "")}]
    return await _ollama_forward(request, body, messages, "generate")
