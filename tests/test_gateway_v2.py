"""Gateway tests: new endpoints, self-proxy refusal, hold-and-retry, middleware wiring.

The server under test is apex_harness.server.app. The upstream is FakeUpstream below,
a scripted stand-in for a llama-server-compatible backend (chat completions,
/props, /apply-template, /tokenize, /v1/models). No model, GPU or llama-server
is involved.
"""
from __future__ import annotations

import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import apex_harness.proxy_middleware as mw  # noqa: E402
import apex_harness.server.app as api  # noqa: E402

REGISTRY = json.loads((ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
LOADING = {"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}


def render_prompt(body: dict) -> str:
    """The fake backend's chat template."""
    lines = [f"<|{m['role']}|> {m.get('content') or ''}" for m in body["messages"]]
    if body.get("tools"):
        lines.insert(0, "<|tools|> " + json.dumps(body["tools"]))
    return "\n".join(lines)


def completion(message: dict, finish: str = "stop", usage: dict | None = None, **extra) -> dict:
    return {
        "id": "fake-1",
        "object": "chat.completion",
        "model": "fake",
        "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}],
        "usage": usage or {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        **extra,
    }


def chunk(delta: dict | None = None, finish: str | None = None, **extra) -> dict:
    data = {"id": "fake-stream", "object": "chat.completion.chunk", "model": "fake", **extra}
    if delta is not None or finish is not None:
        data["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
    return data


def tool_call(name: str, arguments: str, call_id: str = "call_1") -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


class FakeUpstream:
    """Scripted backend. Tests set ``reply`` / ``chunks`` and read ``requests``."""

    def __init__(self) -> None:
        self.app = self._build()
        self.reset()

    def reset(self) -> None:
        self.requests: list[tuple[str, dict]] = []
        self.reply: dict = completion({"content": "hello"})
        self.chunks: list = [chunk({"content": "hel"}), chunk({"content": "lo"}), chunk(finish="stop")]
        self.props: dict | None = {"total_slots": 4}
        self.has_template = True
        self.loading_answers = 0

    def chat_bodies(self) -> list[dict]:
        return [body for path, body in self.requests if path == "/v1/chat/completions"]

    def _build(self) -> FastAPI:
        app = FastAPI()

        @app.get("/health")
        async def health():
            return {"status": "ok"}

        @app.get("/props")
        async def props():
            if self.props is None:
                return JSONResponse({"error": {"message": "not found"}}, status_code=404)
            return self.props

        @app.get("/v1/models")
        async def models():
            return {"object": "list", "data": [{"id": "qwen4-35b-a3b", "object": "model"}]}

        @app.post("/apply-template")
        async def apply_template(request: Request):
            body = await request.json()
            self.requests.append(("/apply-template", body))
            if not self.has_template:
                return JSONResponse({"error": {"message": "not found"}}, status_code=404)
            return {"prompt": render_prompt(body)}

        @app.post("/tokenize")
        async def tokenize(request: Request):
            body = await request.json()
            self.requests.append(("/tokenize", body))
            return {"tokens": list(range(len(body["content"].split())))}

        @app.post("/v1/chat/completions")
        async def chat(request: Request):
            body = await request.json()
            self.requests.append(("/v1/chat/completions", body))
            if self.loading_answers > 0:
                self.loading_answers -= 1
                return JSONResponse(LOADING, status_code=503)
            if not body.get("stream"):
                return self.reply

            async def sse():
                for item in self.chunks:
                    if item == "ABORT":
                        raise RuntimeError("fake backend killed mid-stream")
                    if item == "CUT":  # body ends cleanly but early: no finish reason, no [DONE]
                        return
                    yield "data: " + json.dumps(item) + "\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        return app


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def serve(app, port: int):
    """Run ``app`` under uvicorn in a thread, like the existing server tests."""
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="critical")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 15
    ready = False
    while time.monotonic() < deadline and not ready:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1) as response:
                ready = response.status == 200
        except (urllib.error.URLError, OSError):
            time.sleep(0.05)
    assert ready, "server did not become ready"
    try:
        yield url
    finally:
        server.should_exit = True
        thread.join(timeout=10)


FAKE = FakeUpstream()


@pytest.fixture(scope="module")
def upstream_url():
    with serve(FAKE.app, free_port()) as url:
        yield url


@pytest.fixture
def upstream(upstream_url: str, monkeypatch: pytest.MonkeyPatch) -> FakeUpstream:
    FAKE.reset()
    monkeypatch.setattr(api, "BACKEND_URL", upstream_url)
    return FAKE


@pytest.fixture(autouse=True)
def clean_state(monkeypatch: pytest.MonkeyPatch):
    for name in ("APEX_MIDDLEWARE", "APEX_BACKEND_HOLD_S", "APEX_BACKEND_SLOTS", "APEX_TOOL_SCHEMA_STRICT"):
        monkeypatch.delenv(name, raising=False)
    mw.COUNTERS.reset()


@pytest.fixture
def no_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "BACKEND_URL", "http://127.0.0.1:1")


def client(**kwargs) -> TestClient:
    return TestClient(api.app, **kwargs)


def sse_events(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.split("\n")
        name = next(line[7:] for line in lines if line.startswith("event: "))
        data = next(line[6:] for line in lines if line.startswith("data: "))
        events.append((name, json.loads(data)))
    return events


def data_lines(text: str) -> list[str]:
    return [line[6:] for line in text.splitlines() if line.startswith("data: ")]


def metrics() -> dict:
    return client().get("/metrics/middleware").json()


WEATHER_OPENAI = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
TIME_OPENAI = {
    "type": "function",
    "function": {"name": "get_time", "description": "Time.", "parameters": {"properties": {}, "type": "object"}},
}
WEATHER_ANTHROPIC = {
    "name": "get_weather",
    "description": "Get the weather for a city.",
    "input_schema": WEATHER_OPENAI["function"]["parameters"],
}


def openai_body(stream: bool = False, tools: list | None = None) -> dict:
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Weather in Paris?"}], "stream": stream}
    if tools:
        body["tools"] = tools
    return body


def anthropic_body(stream: bool = False, tools: list | None = None, cached: bool = False) -> dict:
    mark = {"cache_control": {"type": "ephemeral"}} if cached else {}
    body = {
        "model": "claude-sonnet-5-5",
        "max_tokens": 256,
        "system": [{"type": "text", "text": "You are helpful.", **mark}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Weather in Paris?", **mark}]}],
        "stream": stream,
    }
    if tools:
        body["tools"] = tools
    return body


# ---------------------------------------------------------------------------
# 1a. default upstream + self-proxy refusal
# ---------------------------------------------------------------------------


def test_default_upstream_is_llama_server_not_the_ui_port():
    assert api.DEFAULT_BACKEND_URL == "http://127.0.0.1:8080"


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", openai_body()),
        ("/v1/chat/completions", openai_body(stream=True)),
        ("/v1/messages", anthropic_body()),
        ("/v1/responses", {"model": "m", "input": "hi"}),
        ("/api/chat", {"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
        ("/api/generate", {"model": "m", "prompt": "hi"}),
    ],
)
def test_upstream_equal_to_own_listener_is_refused(monkeypatch: pytest.MonkeyPatch, path: str, body: dict):
    monkeypatch.setattr(api, "BACKEND_URL", "http://127.0.0.1:8088")
    response = client(base_url="http://127.0.0.1:8088").post(path, json=body)
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["type"] == "apex_backend_self_referential"
    assert "own listener" in error["message"]
    assert "127.0.0.1:8080" in error["message"]


def test_loopback_aliases_count_as_the_same_listener(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(api, "BACKEND_URL", "http://localhost:8088")
    response = client(base_url="http://127.0.0.1:8088").post("/v1/chat/completions", json=openai_body())
    assert response.json()["error"]["type"] == "apex_backend_self_referential"


def test_request_that_already_passed_through_this_gateway_is_refused(upstream: FakeUpstream):
    response = client().post(
        "/v1/messages", json=anthropic_body(), headers={api.HOP_HEADER: f"other-gateway,{api.INSTANCE_ID}"}
    )
    assert response.status_code == 503
    body = response.json()
    assert body["type"] == "error"
    assert body["error"]["type"] == "apex_backend_self_referential"
    assert "proxy loop" in body["error"]["message"]
    assert upstream.requests == []


def test_another_port_on_the_same_host_is_a_normal_upstream(upstream: FakeUpstream):
    response = client(base_url="http://127.0.0.1:8088").post("/v1/chat/completions", json=openai_body())
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "hello"


def test_real_self_proxy_returns_503_instead_of_looping(monkeypatch: pytest.MonkeyPatch):
    """The original bug end to end: the app serves on the port it proxies to."""
    port = free_port()
    monkeypatch.setattr(api, "BACKEND_URL", f"http://127.0.0.1:{port}")
    with serve(api.app, port) as url:
        started = time.monotonic()
        request = urllib.request.Request(
            f"{url}/v1/chat/completions",
            data=json.dumps(openai_body()).encode(),
            headers={"content-type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request, timeout=20)
        elapsed = time.monotonic() - started
        with urllib.request.urlopen(f"{url}/ui/api/telemetry", timeout=20) as telemetry:
            backend = json.loads(telemetry.read())["backend"]
    assert caught.value.code == 503
    assert json.loads(caught.value.read())["error"]["type"] == "apex_backend_self_referential"
    assert elapsed < 5
    assert backend["reachable"] is False
    assert "self-referential" in backend["detail"]


# ---------------------------------------------------------------------------
# 1b. /v1/models
# ---------------------------------------------------------------------------


def test_models_lists_registry_ids_and_claude_aliases():
    response = client().get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    ids = [model["id"] for model in body["data"]]
    registry_ids = [entry["id"] for entry in REGISTRY["models"]]
    assert ids[: len(registry_ids)] == registry_ids
    aliases = ids[len(registry_ids):]
    assert aliases and all(alias.startswith("claude-") for alias in aliases)
    assert all(api.resolve_model(alias) == api.QWEN4_MODEL for alias in aliases)
    assert api.resolve_model(registry_ids[-1]) == registry_ids[-1]
    for model in body["data"]:
        assert model["object"] == "model"
        assert model["type"] == "model"
        assert isinstance(model["created"], int)
    assert (body["first_id"], body["last_id"], body["has_more"]) == (ids[0], ids[-1], False)


# ---------------------------------------------------------------------------
# 1c. /v1/responses
# ---------------------------------------------------------------------------

SHELL_TOOL = {
    "type": "function",
    "name": "shell",
    "description": "Run a command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    "strict": False,
}


def codex_body(stream: bool, history: list | None = None) -> dict:
    return {
        "model": "qwen4-35b-a3b",
        "instructions": "You are Codex.",
        "input": [
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "sandbox: read-only"}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list files"}]},
            *(history or []),
        ],
        "tools": [SHELL_TOOL],
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "store": False,
        "stream": stream,
    }


def test_responses_non_stream_text(upstream: FakeUpstream):
    response = client().post("/v1/responses", json={"model": "claude-sonnet-5-5", "input": "hi"})
    assert response.status_code == 200
    body = response.json()
    assert (body["object"], body["status"], body["model"]) == ("response", "completed", "claude-sonnet-5-5")
    assert body["output"][0]["type"] == "message"
    assert body["output"][0]["content"] == [{"type": "output_text", "text": "hello", "annotations": []}]
    assert body["usage"]["input_tokens"] == 11
    assert body["usage"]["output_tokens"] == 7
    assert response.headers["x-apex-backend-model"] == api.QWEN4_MODEL
    sent = upstream.chat_bodies()[0]
    assert sent["model"] == api.QWEN4_MODEL
    assert sent["messages"] == [{"role": "user", "content": "hi"}]


def test_responses_function_call_round_trip(upstream: FakeUpstream):
    upstream.reply = completion(
        {"content": None, "tool_calls": [tool_call("shell", '```json\n{"command": "ls",}\n```')]}, finish="tool_calls"
    )
    first = client().post("/v1/responses", json=codex_body(stream=False))
    assert first.status_code == 200
    call = first.json()["output"][0]
    assert (call["type"], call["name"], call["call_id"], call["status"]) == ("function_call", "shell", "call_1", "completed")
    assert json.loads(call["arguments"]) == {"command": "ls"}
    sent = upstream.chat_bodies()[0]
    assert sent["messages"][0] == {"role": "system", "content": "You are Codex.\n\nsandbox: read-only"}
    assert sent["tools"][0]["function"]["name"] == "shell"
    assert sent["tool_choice"] == "auto"

    # Codex sends the call and its output back; the backend must see both.
    upstream.reply = completion({"content": "one file: a.py"})
    history = [call, {"type": "function_call_output", "call_id": call["call_id"], "output": "a.py"}]
    second = client().post("/v1/responses", json=codex_body(stream=False, history=history))
    assert second.json()["output"][0]["content"][0]["text"] == "one file: a.py"
    messages = upstream.chat_bodies()[1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[2]["tool_calls"][0]["id"] == "call_1"
    assert json.loads(messages[2]["tool_calls"][0]["function"]["arguments"]) == {"command": "ls"}
    assert messages[3] == {"role": "tool", "tool_call_id": "call_1", "content": "a.py"}


def test_responses_stream_text_events(upstream: FakeUpstream):
    upstream.chunks = [
        chunk({"reasoning_content": "plan"}),
        chunk({"content": "Hel"}),
        chunk({"content": "lo"}),
        chunk(finish="stop"),
        chunk(usage={"prompt_tokens": 9, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 6}}),
    ]
    response = client().post("/v1/responses", json=codex_body(stream=True))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = sse_events(response.text)
    names = [name for name, _ in events]
    assert names[:2] == ["response.created", "response.in_progress"]
    assert names[-1] == "response.completed"
    assert names.count("response.output_text.delta") == 2
    assert "response.reasoning_text.delta" in names
    assert all(name == data["type"] for name, data in events)
    assert [data["sequence_number"] for _, data in events] == list(range(len(events)))
    assert "".join(d["delta"] for n, d in events if n == "response.output_text.delta") == "Hello"
    final = events[-1][1]["response"]
    assert final["id"] == events[0][1]["response"]["id"]
    assert [item["type"] for item in final["output"]] == ["reasoning", "message"]
    assert final["output"][1]["content"][0]["text"] == "Hello"
    assert final["usage"] == {
        "input_tokens": 9,
        "input_tokens_details": {"cached_tokens": 6},
        "output_tokens": 4,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 13,
    }
    assert upstream.chat_bodies()[0]["stream_options"] == {"include_usage": True}


def test_responses_stream_buffers_and_repairs_a_fragmented_tool_call(upstream: FakeUpstream):
    upstream.chunks = [
        chunk({"tool_calls": [{"index": 0, "id": "call_7", "type": "function", "function": {"name": "shell", "arguments": ""}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{'command': "}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": "'ls -la',}"}}]}),
        chunk(finish="tool_calls"),
    ]
    events = sse_events(client().post("/v1/responses", json=codex_body(stream=True)).text)
    done = [data["item"] for name, data in events if name == "response.output_item.done"]
    assert len(done) == 1
    assert (done[0]["type"], done[0]["call_id"], done[0]["name"]) == ("function_call", "call_7", "shell")
    assert json.loads(done[0]["arguments"]) == {"command": "ls -la"}
    deltas = [data["delta"] for name, data in events if name == "response.function_call_arguments.delta"]
    assert deltas == [done[0]["arguments"]]  # one complete, parseable delta; never a fragment
    assert events[-1][0] == "response.completed"
    assert metrics()["tool_calls"] == {"seen": 1, "repaired": 1, "rejected": 0, "schema_invalid": 0}


def test_responses_stream_reports_an_unusable_tool_call_as_failed(upstream: FakeUpstream):
    upstream.chunks = [
        chunk({"tool_calls": [{"index": 0, "id": "c", "function": {"name": "launch_rocket", "arguments": "{}"}}]}),
        chunk(finish="tool_calls"),
    ]
    events = sse_events(client().post("/v1/responses", json=codex_body(stream=True)).text)
    assert events[-1][0] == "response.failed"
    failed = events[-1][1]["response"]
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "invalid_tool_call"
    assert "launch_rocket" in failed["error"]["message"]
    assert "response.completed" not in [name for name, _ in events]


def test_responses_stream_cut_by_the_backend_fails_instead_of_completing(upstream: FakeUpstream):
    upstream.chunks = [chunk({"content": "partial"}), "ABORT"]
    events = sse_events(client().post("/v1/responses", json=codex_body(stream=True)).text)
    assert events[-1][0] == "response.failed"
    assert "interrupted" in events[-1][1]["response"]["error"]["message"]


def test_responses_errors(upstream: FakeUpstream, monkeypatch: pytest.MonkeyPatch):
    stateful = client().post("/v1/responses", json={"model": "m", "input": "hi", "previous_response_id": "resp_1"})
    assert stateful.status_code == 400
    assert "previous_response_id" in stateful.json()["error"]["message"]
    bad = client().post("/v1/responses", content=b"{not json", headers={"content-type": "application/json"})
    assert bad.status_code == 400
    dropped = client().post("/v1/responses", json={"model": "m", "input": "hi", "tools": [{"type": "web_search"}]})
    assert dropped.headers["x-apex-responses-dropped"] == "tool:web_search"
    monkeypatch.setattr(api, "BACKEND_URL", "http://127.0.0.1:1")
    for stream in (False, True):
        down = client().post("/v1/responses", json={"model": "m", "input": "hi", "stream": stream})
        assert down.status_code == 503
        assert down.json()["error"]["type"] == "apex_backend_unreachable"


# ---------------------------------------------------------------------------
# 1d. /v1/messages/count_tokens
# ---------------------------------------------------------------------------


def test_count_tokens_is_exact_when_the_backend_tokenizes(upstream: FakeUpstream):
    body = anthropic_body(tools=[WEATHER_ANTHROPIC])
    del body["max_tokens"]  # not required for counting
    response = client().post("/v1/messages/count_tokens", json=body)
    assert response.status_code == 200
    expected = len(render_prompt(api.anthropic_to_openai(body)).split())
    assert response.json() == {"input_tokens": expected}
    assert response.headers["x-apex-token-count"] == "exact"
    assert response.headers["x-apex-token-count-method"] == "apply-template+tokenize"
    paths = [path for path, _ in upstream.requests]
    assert paths == ["/apply-template", "/tokenize"]
    assert upstream.requests[1][1]["add_special"] is True


def test_count_tokens_is_marked_estimated_without_a_backend(no_backend):
    response = client().post("/v1/messages/count_tokens", json=anthropic_body())
    assert response.status_code == 200
    assert response.headers["x-apex-token-count"] == "estimated"
    assert response.headers["x-apex-token-count-method"] == "bytes-per-token-heuristic"
    text = "You are helpful.\nWeather in Paris?"
    assert response.json() == {"input_tokens": len(text) // 4}


def test_count_tokens_without_template_rendering_is_not_called_exact(upstream: FakeUpstream):
    upstream.has_template = False
    response = client().post("/v1/messages/count_tokens", json=anthropic_body())
    assert response.headers["x-apex-token-count"] == "estimated"
    assert response.headers["x-apex-token-count-method"] == "tokenize-without-chat-template"
    assert response.json() == {"input_tokens": len("You are helpful.\nWeather in Paris?".split())}


# ---------------------------------------------------------------------------
# 1e. thinking blocks
# ---------------------------------------------------------------------------


def test_reasoning_becomes_a_thinking_block(upstream: FakeUpstream):
    upstream.reply = completion({"content": "Sunny.", "reasoning_content": "The user wants weather."})
    body = client().post("/v1/messages", json=anthropic_body()).json()
    assert [block["type"] for block in body["content"]] == ["thinking", "text"]
    assert body["content"][0]["thinking"] == "The user wants weather."
    assert isinstance(body["content"][0]["signature"], str)
    assert body["content"][1]["text"] == "Sunny."


def test_reasoning_stream_emits_thinking_then_text_blocks(upstream: FakeUpstream):
    upstream.chunks = [
        chunk({"reasoning_content": "The user "}),
        chunk({"reasoning_content": "wants weather."}),
        chunk({"content": "Sunny."}),
        chunk(finish="stop"),
        chunk(usage={"prompt_tokens": 20, "completion_tokens": 9}),
    ]
    events = sse_events(client().post("/v1/messages", json=anthropic_body(stream=True)).text)
    shape = [
        (name, data.get("index"), (data.get("content_block") or data.get("delta") or {}).get("type"))
        for name, data in events
    ]
    assert shape == [
        ("message_start", None, None),
        ("content_block_start", 0, "thinking"),
        ("content_block_delta", 0, "thinking_delta"),
        ("content_block_delta", 0, "thinking_delta"),
        ("content_block_delta", 0, "signature_delta"),
        ("content_block_stop", 0, None),
        ("content_block_start", 1, "text"),
        ("content_block_delta", 1, "text_delta"),
        ("content_block_stop", 1, None),
        ("message_delta", None, None),
        ("message_stop", None, None),
    ]
    assert events[1][1]["content_block"] == {"type": "thinking", "thinking": "", "signature": ""}
    thinking = "".join(d["delta"]["thinking"] for _, d in events if d.get("delta", {}).get("type") == "thinking_delta")
    assert thinking == "The user wants weather."
    assert events[-2][1]["delta"]["stop_reason"] == "end_turn"
    assert events[-2][1]["usage"] == {"input_tokens": 20, "output_tokens": 9}


def history_with_thinking() -> dict:
    body = anthropic_body()
    body["messages"] += [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Need the tool.", "signature": "sig"},
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}]},
    ]
    body["tools"] = [WEATHER_ANTHROPIC]
    return body


def test_thinking_blocks_in_history_are_accepted(upstream: FakeUpstream, monkeypatch: pytest.MonkeyPatch):
    translated = api.anthropic_to_openai(history_with_thinking())
    assistant = translated["messages"][2]
    assert assistant["reasoning_content"] == "Need the tool."
    assert assistant["content"] == "Checking."
    assert assistant["tool_calls"][0]["id"] == "toolu_1"
    assert "opaque" not in json.dumps(translated)

    assert client().post("/v1/messages", json=history_with_thinking()).status_code == 200
    stabilised = upstream.chat_bodies()[0]["messages"][2]
    assert stabilised["reasoning_content"] == "Need the tool."  # the tool loop still runs, so the model keeps its reason
    assert stabilised["content"] == "Checking."

    # A later request only appends: the engine has read the old reasoning, so a changed turn would be read again with all
    # that follows it. Claude Code also puts text next to a tool result, which is a new user message here.
    later = history_with_thinking()
    later["messages"][-1]["content"].append({"type": "text", "text": "<system-reminder>date</system-reminder>"})
    later["messages"] = [*later["messages"], {"role": "assistant", "content": "Sunny."}, {"role": "user", "content": "And tomorrow?"}]
    assert client().post("/v1/messages", json=later).status_code == 200
    first, second = (body["messages"] for body in upstream.chat_bodies())
    assert second[: len(first)] == first

    monkeypatch.setenv("APEX_MIDDLEWARE", "0")
    assert client().post("/v1/messages", json=history_with_thinking()).status_code == 200
    assert upstream.chat_bodies()[2]["messages"][2]["reasoning_content"] == "Need the tool."


def test_the_changing_claude_code_header_is_not_part_of_the_prompt(upstream: FakeUpstream):
    def request(cch: str, as_blocks: bool) -> dict:
        header = f"x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch={cch};"
        body = anthropic_body(cached=True)
        body["system"] = ([{"type": "text", "text": header}, {"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}]
                          if as_blocks else header + "You are Claude Code.")
        return body

    for as_blocks in (True, False):
        upstream.reset()
        for cch in ("a5145", "0b7c2", "ffe01", "12abc"):
            assert client().post("/v1/messages", json=request(cch, as_blocks)).status_code == 200
        sent = upstream.chat_bodies()
        assert {body["messages"][0]["content"] for body in sent} == {"You are Claude Code."}
        assert len({body["id_slot"] for body in sent}) == 1      # the slot is chosen from the system prompt

    only_header = {**anthropic_body(), "system": "x-anthropic-billing-header: cc_version=2; cch=00000;"}
    assert api.anthropic_to_openai(only_header)["messages"][0]["role"] == "user"
    quoted = {**anthropic_body(), "system": "Explain the x-anthropic-billing-header: cch=1; line."}
    assert api.anthropic_to_openai(quoted)["messages"][0]["content"] == quoted["system"]


# ---------------------------------------------------------------------------
# 1f. cache_control -> cache_prompt + stable slot
# ---------------------------------------------------------------------------


def test_cache_control_maps_to_cache_prompt_and_a_stable_slot(upstream: FakeUpstream):
    turn_1 = anthropic_body(cached=True)
    first = client().post("/v1/messages", json=turn_1)
    assert first.status_code == 200
    turn_2 = anthropic_body(cached=True)
    turn_2["messages"] = [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "Sunny."},
        {"role": "user", "content": [{"type": "text", "text": "Tomorrow?", "cache_control": {"type": "ephemeral"}}]},
    ]
    client().post("/v1/messages", json=turn_2)

    sent_1, sent_2 = upstream.chat_bodies()
    assert sent_1["cache_prompt"] is True
    assert 0 <= sent_1["id_slot"] < 4
    assert sent_2["id_slot"] == sent_1["id_slot"]
    assert "cache_control" not in json.dumps(sent_1)
    note = first.headers["x-apex-cache-control"]
    assert "prefix caching" in note
    assert f"id_slot={sent_1['id_slot']} of 4" in note


def test_requests_without_cache_control_are_not_pinned(upstream: FakeUpstream):
    response = client().post("/v1/messages", json=anthropic_body())
    sent = upstream.chat_bodies()[0]
    assert "id_slot" not in sent
    assert "cache_prompt" not in sent
    assert "no cache_control" in response.headers["x-apex-cache-control"]


def test_unknown_slot_count_sends_cache_prompt_without_a_slot(upstream: FakeUpstream, monkeypatch: pytest.MonkeyPatch):
    upstream.props = None
    response = client().post("/v1/messages", json=anthropic_body(cached=True))
    sent = upstream.chat_bodies()[0]
    assert sent["cache_prompt"] is True
    assert "id_slot" not in sent
    assert "no slot pinning" in response.headers["x-apex-cache-control"]

    monkeypatch.setenv("APEX_BACKEND_SLOTS", "2")
    client().post("/v1/messages", json=anthropic_body(cached=True))
    assert upstream.chat_bodies()[1]["id_slot"] in (0, 1)


def test_cached_tokens_reported_by_the_backend_reach_anthropic_usage(upstream: FakeUpstream):
    upstream.reply = completion(
        {"content": "ok"},
        usage={"prompt_tokens": 1000, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 900}},
    )
    usage = client().post("/v1/messages", json=anthropic_body(cached=True)).json()["usage"]
    assert usage == {"input_tokens": 100, "output_tokens": 5, "cache_read_input_tokens": 900}


# ---------------------------------------------------------------------------
# 1g. Ollama /api/show and /api/ps
# ---------------------------------------------------------------------------


def test_api_show_describes_a_registry_model():
    entry = REGISTRY["models"][0]
    for name in (entry["id"], entry["id"] + ":latest"):
        response = client().post("/api/show", json={"model": name})
        assert response.status_code == 200
        body = response.json()
        for key in ("modelfile", "parameters", "template", "details", "model_info", "capabilities"):
            assert key in body
        assert body["details"]["family"] == entry["architecture"]
        assert body["details"]["parameter_size"] == f"{entry['active_params_b']}B"
        info = body["model_info"]
        assert info[f"{info['general.architecture']}.context_length"] == entry["context_length"]
        assert body["capabilities"] == ["completion"]
    legacy = client().post("/api/show", json={"name": entry["id"]})
    assert legacy.status_code == 200


def test_api_show_unknown_model_is_404():
    response = client().post("/api/show", json={"model": "no-such-model"})
    assert response.status_code == 404
    assert response.json() == {"error": "model 'no-such-model' not found"}


def test_api_ps_lists_what_the_backend_has_loaded(upstream: FakeUpstream):
    response = client().get("/api/ps")
    assert response.status_code == 200
    models = response.json()["models"]
    assert [model["name"] for model in models] == ["qwen4-35b-a3b"]
    assert models[0]["model"] == "qwen4-35b-a3b"
    assert (models[0]["size"], models[0]["size_vram"]) == (0, 0)
    assert models[0]["details"]["family"] == REGISTRY["models"][0]["architecture"]


def test_api_ps_is_empty_without_a_backend(no_backend):
    response = client().get("/api/ps")
    assert response.status_code == 200
    assert response.json() == {"models": []}


def test_ollama_surface_works_on_the_ollama_port(upstream: FakeUpstream):
    ollama = client(base_url="http://127.0.0.1:11434")
    assert ollama.get("/api/tags").status_code == 200
    assert ollama.get("/api/ps").status_code == 200
    chat = ollama.post("/api/chat", json={"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": False})
    assert chat.json()["message"]["content"] == "hello"


# ---------------------------------------------------------------------------
# 1h. hold-and-retry
# ---------------------------------------------------------------------------


def test_refused_connection_fails_fast_when_no_hold_window_is_set(no_backend):
    started = time.monotonic()
    response = client().post("/v1/chat/completions", json=openai_body())
    assert response.status_code == 503
    assert api._hold_window() == 0.0
    assert time.monotonic() - started < 8  # one connect attempt, no retry loop


def test_hold_window_env_is_bounded(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APEX_BACKEND_HOLD_S", "2.5")
    assert api._hold_window() == 2.5
    monkeypatch.setenv("APEX_BACKEND_HOLD_S", "99999")
    assert api._hold_window() == api.MAX_HOLD_S
    monkeypatch.setenv("APEX_BACKEND_HOLD_S", "-3")
    assert api._hold_window() == 0.0
    monkeypatch.delenv("APEX_BACKEND_HOLD_S")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert api._hold_window() == api.DEFAULT_HOLD_S


def test_request_is_held_while_the_backend_restarts(monkeypatch: pytest.MonkeyPatch):
    port = free_port()
    monkeypatch.setattr(api, "BACKEND_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("APEX_BACKEND_HOLD_S", "30")
    late = FakeUpstream()
    result: dict = {}

    def call() -> None:
        result["response"] = client().post("/v1/messages", json=anthropic_body())

    thread = threading.Thread(target=call)
    thread.start()
    time.sleep(1.0)
    assert "response" not in result, "request must still be held while nothing listens"
    with serve(late.app, port):
        thread.join(timeout=40)
        assert not thread.is_alive()
    assert result["response"].status_code == 200
    assert result["response"].json()["content"][0]["text"] == "hello"
    assert len(late.chat_bodies()) == 1


def test_hold_window_expires_into_a_503(no_backend, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APEX_BACKEND_HOLD_S", "1")
    monkeypatch.setattr(api, "HOLD_POLL_S", 0.05)
    response = client().post("/v1/chat/completions", json=openai_body())
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "apex_backend_unreachable"


def test_loading_model_503_is_retried_within_the_window(upstream: FakeUpstream, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(api, "HOLD_POLL_S", 0.05)
    upstream.loading_answers = 2
    passthrough = client().post("/v1/chat/completions", json=openai_body())
    assert passthrough.status_code == 503  # no window: the backend's answer is passed on
    assert passthrough.json() == LOADING

    monkeypatch.setenv("APEX_BACKEND_HOLD_S", "10")
    upstream.loading_answers = 2
    for stream in (False, True):
        upstream.loading_answers = 2
        held = client().post("/v1/chat/completions", json=openai_body(stream=stream))
        assert held.status_code == 200


# ---------------------------------------------------------------------------
# Part 2: middleware wired into every protocol path
# ---------------------------------------------------------------------------


def test_tool_definitions_reach_the_backend_in_one_canonical_form(upstream: FakeUpstream):
    reordered = json.loads(json.dumps([TIME_OPENAI, WEATHER_OPENAI], sort_keys=True))
    client().post("/v1/chat/completions", json=openai_body(tools=[WEATHER_OPENAI, TIME_OPENAI]))
    client().post("/v1/chat/completions", json=openai_body(tools=reordered))
    first, second = upstream.chat_bodies()
    assert json.dumps(first["tools"]) == json.dumps(second["tools"])
    assert [tool["function"]["name"] for tool in first["tools"]] == ["get_time", "get_weather"]
    assert first["messages"] == openai_body()["messages"]
    snapshot = metrics()
    assert snapshot["requests_seen"] == 2
    assert snapshot["canonicalisations_applied"] == 2


def test_assistant_history_reaches_the_backend_as_sent(upstream: FakeUpstream):
    history = [
        {"role": "system", "content": "  keep  me \n"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "reasoning_content": "look first", "tool_calls": [tool_call("get_time", "{}")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "noon"},
        {"role": "assistant", "content": "<think>hmm</think>\n\nHello.", "reasoning_content": "greet"},
        {"role": "user", "content": "again"},
    ]
    client().post("/v1/chat/completions", json={"model": "m", "messages": history})
    client().post("/api/chat", json={"model": "m", "messages": history[:2] + history[-2:], "stream": False})
    first, second = upstream.chat_bodies()
    assert first["messages"] == history
    assert second["messages"][2]["content"] == history[4]["content"]
    assert metrics()["canonicalisations_applied"] == 0


def test_chat_completion_tool_call_is_repaired(upstream: FakeUpstream):
    upstream.reply = completion(
        {"content": None, "tool_calls": [tool_call("functions.get_weather", "{'city': 'Paris',}")]}, finish="tool_calls"
    )
    response = client().post("/v1/chat/completions", json=openai_body(tools=[WEATHER_OPENAI]))
    assert response.status_code == 200
    call = response.json()["choices"][0]["message"]["tool_calls"][0]
    assert call["id"] == "call_1"
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    assert metrics()["tool_calls"] == {"seen": 1, "repaired": 1, "rejected": 0, "schema_invalid": 0}


def test_good_tool_call_passes_through_untouched(upstream: FakeUpstream):
    upstream.reply = completion({"content": None, "tool_calls": [tool_call("get_weather", '{"city":  "Paris"}')]}, finish="tool_calls")
    response = client().post("/v1/chat/completions", json=openai_body(tools=[WEATHER_OPENAI]))
    assert response.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == '{"city":  "Paris"}'
    assert metrics()["tool_calls"] == {"seen": 1, "repaired": 0, "rejected": 0, "schema_invalid": 0}


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("launch_rocket", "{}", "not a declared tool"),
        ("get_weather", '{"city": ["a", "b"}', "brackets do not nest"),
        ("get_weather", "[1, 2]", "must be a JSON object"),
    ],
)
def test_unusable_tool_call_is_an_error_in_each_protocol(upstream: FakeUpstream, name: str, arguments: str, expected: str):
    upstream.reply = completion({"content": None, "tool_calls": [tool_call(name, arguments)]}, finish="tool_calls")
    openai = client().post("/v1/chat/completions", json=openai_body(tools=[WEATHER_OPENAI]))
    assert openai.status_code == 502
    assert openai.json()["error"]["type"] == "apex_invalid_tool_call"
    assert expected in openai.json()["error"]["message"]

    anthropic = client().post("/v1/messages", json=anthropic_body(tools=[WEATHER_ANTHROPIC]))
    assert anthropic.status_code == 502
    assert anthropic.json()["type"] == "error"
    assert expected in anthropic.json()["error"]["message"]

    responses = client().post("/v1/responses", json={"model": "m", "input": "hi", "tools": [{"type": "function", **WEATHER_OPENAI["function"]}]})
    assert responses.status_code == 502
    assert expected in responses.json()["error"]["message"]
    assert metrics()["tool_calls"]["rejected"] == 3


def test_schema_invalid_call_passes_by_default_and_fails_when_strict(upstream: FakeUpstream, monkeypatch: pytest.MonkeyPatch):
    upstream.reply = completion({"content": None, "tool_calls": [tool_call("get_weather", '{"town": "Paris"}')]}, finish="tool_calls")
    lenient = client().post("/v1/messages", json=anthropic_body(tools=[WEATHER_ANTHROPIC]))
    assert lenient.status_code == 200
    assert lenient.json()["content"][0]["input"] == {"town": "Paris"}
    assert metrics()["tool_calls"]["schema_invalid"] == 1
    monkeypatch.setenv("APEX_TOOL_SCHEMA_STRICT", "1")
    strict = client().post("/v1/messages", json=anthropic_body(tools=[WEATHER_ANTHROPIC]))
    assert strict.status_code == 502
    assert "missing required key 'city'" in strict.json()["error"]["message"]


def test_arguments_cut_by_max_tokens_are_rejected_not_completed(upstream: FakeUpstream):
    upstream.reply = completion({"content": None, "tool_calls": [tool_call("get_weather", '{"city": "Par')]}, finish="length")
    response = client().post("/v1/messages", json=anthropic_body(tools=[WEATHER_ANTHROPIC]))
    assert response.status_code == 502
    assert "token limit" in response.json()["error"]["message"]


FRAGMENTED_CALL = [
    chunk({"content": "Checking."}),
    chunk({"tool_calls": [{"index": 0, "id": "call_5", "type": "function", "function": {"name": "GetWeather", "arguments": ""}}]}),
    chunk({"tool_calls": [{"index": 0, "function": {"arguments": '```json\n{"city": '}}]}),
    chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"Paris",}\n```'}}]}),
    chunk(finish="tool_calls"),
]


def test_chat_stream_holds_tool_call_fragments_until_complete(upstream: FakeUpstream):
    upstream.chunks = FRAGMENTED_CALL
    response = client().post("/v1/chat/completions", json=openai_body(stream=True, tools=[WEATHER_OPENAI]))
    lines = data_lines(response.text)
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(line) for line in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"content": "Checking."}
    with_calls = [c for c in chunks if c["choices"][0]["delta"].get("tool_calls")]
    assert len(with_calls) == 1
    call = with_calls[0]["choices"][0]["delta"]["tool_calls"][0]
    assert (call["index"], call["id"], call["function"]["name"]) == (0, "call_5", "get_weather")
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    assert chunks.index(with_calls[0]) == len(chunks) - 2
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert metrics()["tool_calls"]["repaired"] == 1


def test_chat_stream_without_tool_calls_is_relayed_unchanged(upstream: FakeUpstream):
    response = client().post("/v1/chat/completions", json=openai_body(stream=True))
    expected = "".join("data: " + json.dumps(item) + "\n\n" for item in upstream.chunks) + "data: [DONE]\n\n"
    assert response.text == expected


def test_chat_stream_reports_an_unusable_tool_call_as_an_error_event(upstream: FakeUpstream):
    upstream.chunks = [
        chunk({"tool_calls": [{"index": 0, "id": "c", "function": {"name": "get_weather", "arguments": '{"city": ["a"}'}}]}),
        chunk(finish="tool_calls"),
    ]
    lines = data_lines(client().post("/v1/chat/completions", json=openai_body(stream=True, tools=[WEATHER_OPENAI])).text)
    assert lines[-1] == "[DONE]"
    error = json.loads(lines[-2])["error"]
    assert error["type"] == "apex_invalid_tool_call"
    assert all("tool_calls" not in line for line in lines[:-2])


def test_anthropic_stream_emits_one_complete_repaired_tool_call(upstream: FakeUpstream):
    upstream.chunks = FRAGMENTED_CALL
    events = sse_events(client().post("/v1/messages", json=anthropic_body(stream=True, tools=[WEATHER_ANTHROPIC])).text)
    starts = [data for name, data in events if name == "content_block_start"]
    assert [s["content_block"]["type"] for s in starts] == ["text", "tool_use"]
    assert starts[1]["content_block"] == {"type": "tool_use", "id": "call_5", "name": "get_weather", "input": {}}
    partials = [d["delta"]["partial_json"] for _, d in events if d.get("delta", {}).get("type") == "input_json_delta"]
    assert len(partials) == 1
    assert json.loads(partials[0]) == {"city": "Paris"}
    assert [name for name, _ in events][-2:] == ["message_delta", "message_stop"]
    assert events[-2][1]["delta"]["stop_reason"] == "tool_use"


def test_anthropic_stream_errors_instead_of_stopping_normally(upstream: FakeUpstream):
    upstream.chunks = [
        chunk({"tool_calls": [{"index": 0, "id": "c", "function": {"name": "launch_rocket", "arguments": "{}"}}]}),
        chunk(finish="tool_calls"),
    ]
    events = sse_events(client().post("/v1/messages", json=anthropic_body(stream=True, tools=[WEATHER_ANTHROPIC])).text)
    assert events[-1][0] == "error"
    assert events[-1][1]["type"] == "error"
    assert "launch_rocket" in events[-1][1]["error"]["message"]
    assert "message_stop" not in [name for name, _ in events]

    upstream.chunks = [chunk({"content": "partial"}), "ABORT"]
    cut = sse_events(client().post("/v1/messages", json=anthropic_body(stream=True)).text)
    assert cut[-1][0] == "error"
    assert "message_stop" not in [name for name, _ in cut]

    upstream.chunks = [chunk({"content": "partial"}), {"error": {"message": "context size exceeded", "type": "server_error"}}]
    in_band = sse_events(client().post("/v1/messages", json=anthropic_body(stream=True)).text)
    assert in_band[-1][0] == "error"
    assert "context size exceeded" in in_band[-1][1]["error"]["message"]


def test_middleware_off_is_a_plain_proxy(upstream: FakeUpstream, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APEX_MIDDLEWARE", "0")
    garbage = tool_call("launch_rocket", "{'city': ")
    upstream.reply = completion({"content": None, "tool_calls": [garbage]}, finish="tool_calls")
    tools = [WEATHER_OPENAI, TIME_OPENAI]
    response = client().post("/v1/chat/completions", json=openai_body(tools=tools))
    assert response.status_code == 200
    assert response.json() == upstream.reply
    assert upstream.chat_bodies()[0] == openai_body(tools=tools)

    upstream.chunks = FRAGMENTED_CALL
    streamed = client().post("/v1/chat/completions", json=openai_body(stream=True, tools=tools))
    expected = "".join("data: " + json.dumps(item) + "\n\n" for item in FRAGMENTED_CALL) + "data: [DONE]\n\n"
    assert streamed.text == expected

    client().post("/v1/messages", json=anthropic_body(cached=True))
    sent = upstream.chat_bodies()[-1]
    assert "cache_prompt" not in sent and "id_slot" not in sent

    snapshot = metrics()
    assert snapshot["enabled"] is False
    assert snapshot["requests_seen"] == 0
    assert snapshot["canonicalisations_applied"] == 0
    assert snapshot["tool_calls"] == {"seen": 0, "repaired": 0, "rejected": 0, "schema_invalid": 0}


# ---------------------------------------------------------------------------
# 2c. /metrics/middleware
# ---------------------------------------------------------------------------


def test_metrics_prefix_cache_is_null_until_the_backend_reports_it(upstream: FakeUpstream):
    client().post("/v1/chat/completions", json=openai_body())
    snapshot = metrics()
    assert snapshot["enabled"] is True
    assert snapshot["requests_seen"] == 1
    assert snapshot["prefix_cache"] == {
        "source": "upstream-reported",
        "upstream_reports": 0,
        "cached_prompt_tokens": None,
        "total_prompt_tokens": None,
    }


def test_metrics_prefix_cache_comes_from_backend_usage_and_timings(upstream: FakeUpstream):
    upstream.reply = completion(
        {"content": "ok"},
        usage={"prompt_tokens": 1000, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 900}},
    )
    client().post("/v1/chat/completions", json=openai_body())
    client().post("/v1/messages", json=anthropic_body())
    client().post("/v1/responses", json={"model": "m", "input": "hi"})
    client().post("/api/chat", json={"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": False})
    assert metrics()["prefix_cache"]["cached_prompt_tokens"] == 3600
    assert metrics()["prefix_cache"]["total_prompt_tokens"] == 4000

    mw.COUNTERS.reset()
    # llama-server puts ``timings`` on the last stream chunk.
    upstream.chunks = [chunk({"content": "ok"}), chunk(finish="stop", timings={"cache_n": 236, "prompt_n": 1, "predicted_n": 35})]
    client().post("/v1/chat/completions", json=openai_body(stream=True))
    client().post("/v1/messages", json=anthropic_body(stream=True))
    client().post("/v1/responses", json={"model": "m", "input": "hi", "stream": True})
    client().post("/api/generate", json={"model": "m", "prompt": "hi", "stream": True})
    assert metrics()["prefix_cache"] == {
        "source": "upstream-reported",
        "upstream_reports": 4,
        "cached_prompt_tokens": 944,
        "total_prompt_tokens": 948,
    }


# -- self-review regressions: a stream that just stops is not a finished turn ---------------

CUT_TEXT = [chunk({"content": "partial"}), "CUT"]
CUT_CALL = [
    chunk({"tool_calls": [{"index": 0, "id": "c", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]}),
    "CUT",
]


def test_anthropic_stream_without_finish_or_done_is_an_error(upstream: FakeUpstream):
    upstream.chunks = CUT_TEXT
    events = sse_events(client().post("/v1/messages", json=anthropic_body(stream=True)).text)
    assert events[-1][0] == "error"
    assert "without a finish reason" in events[-1][1]["error"]["message"]
    assert "message_stop" not in [name for name, _ in events]


def test_responses_stream_without_finish_or_done_fails(upstream: FakeUpstream):
    upstream.chunks = CUT_TEXT
    events = sse_events(client().post("/v1/responses", json=codex_body(stream=True)).text)
    assert events[-1][0] == "response.failed"
    assert "response.completed" not in [name for name, _ in events]


def test_ollama_stream_without_finish_or_done_reports_an_error_line(upstream: FakeUpstream):
    upstream.chunks = CUT_TEXT
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    lines = [json.loads(line) for line in client().post("/api/chat", json=body).text.splitlines() if line]
    assert "without a finish reason" in lines[-1]["error"]
    assert not any(line.get("done") for line in lines)


def test_chat_stream_cut_mid_tool_call_never_emits_the_call(upstream: FakeUpstream):
    upstream.chunks = CUT_CALL
    text = client().post("/v1/chat/completions", json=openai_body(stream=True, tools=[WEATHER_OPENAI])).text
    lines = data_lines(text)
    assert "apex_backend_stream_incomplete" in lines[-1]
    assert "tool_calls" not in text
    assert "data: [DONE]" not in text


def test_stream_ending_with_done_but_no_finish_reason_still_completes(upstream: FakeUpstream):
    upstream.chunks = [chunk({"content": "hi"})]  # the fake appends [DONE]
    events = sse_events(client().post("/v1/messages", json=anthropic_body(stream=True)).text)
    assert events[-1][0] == "message_stop"


def test_truncated_arguments_without_a_finish_reason_are_not_completed(upstream: FakeUpstream):
    reply = completion({"content": None, "tool_calls": [tool_call("get_weather", '{"city": "Par')]})
    reply["choices"][0]["finish_reason"] = None
    upstream.reply = reply
    response = client().post("/v1/messages", json=anthropic_body(tools=[WEATHER_ANTHROPIC]))
    assert response.status_code == 502


@pytest.mark.parametrize("path, body", [("/v1/messages", anthropic_body()), ("/v1/responses", codex_body(stream=False))])
def test_non_object_json_from_the_backend_is_a_502(upstream: FakeUpstream, path: str, body: dict):
    upstream.reply = ["not", "an", "object"]
    response = client().post(path, json=body)
    assert response.status_code == 502
    assert "non-JSON" in response.json()["error"]["message"]
