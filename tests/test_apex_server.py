"""Tests for the OpenAI + Anthropic compatible API server.

The server under test is apex_harness.server.app; the backend is the clearly-labeled
test fixture server/mock_backend.py. No model weights, GPU, or llama-server
are involved.
"""
from __future__ import annotations

import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import uvicorn
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import apex_harness.server.app as api  # noqa: E402
from server.mock_backend import app as mock_app  # noqa: E402


@pytest.fixture
def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def mock_server(free_port: int, monkeypatch: pytest.MonkeyPatch):
    """Run the mock backend in a thread and point the API server at it."""
    config = uvicorn.Config(mock_app, host="127.0.0.1", port=free_port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{free_port}"
    deadline = time.monotonic() + 15
    ready = False
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1) as response:
                if response.status == 200:
                    ready = True
                    break
        except (urllib.error.URLError, OSError):
            time.sleep(0.1)
    assert ready, "mock backend did not become ready"

    monkeypatch.setattr(api, "BACKEND_URL", url)
    yield url

    server.should_exit = True
    thread.join(timeout=10)


def _client() -> TestClient:
    return TestClient(api.app)


def _openai_body(stream: bool = False) -> dict:
    return {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Build an apple homepage clone"}],
        "stream": stream,
    }


def _anthropic_body(stream: bool = False, tools: list[dict] | None = None) -> dict:
    body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 256,
        "system": [
            {"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Weather in Paris?",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
        ],
        "stream": stream,
    }
    if tools:
        body["tools"] = tools
    return body


WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Get the weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


def test_health():
    response = _client().get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_openai_chat_completion_shape(mock_server):
    response = _client().post("/v1/chat/completions", json=_openai_body())
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("mock-")
    choice = body["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"].lstrip().lower().startswith("<!doctype html>")
    assert choice["finish_reason"] == "stop"
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        assert key in body["usage"]


def test_openai_sse_stream_format(mock_server):
    response = _client().post("/v1/chat/completions", json=_openai_body(stream=True))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    data_lines = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert len(data_lines) > 2
    assert data_lines[-1] == "[DONE]"
    first = json.loads(data_lines[0])
    assert first["object"] == "chat.completion.chunk"
    assert first["choices"][0]["delta"].get("content")


def test_anthropic_messages_text_with_claude_alias(mock_server):
    response = _client().post("/v1/messages", json=_anthropic_body())
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "message"
    assert body["role"] == "assistant"
    assert body["model"] == "claude-sonnet-4-5"
    assert body["content"][0]["type"] == "text"
    assert body["content"][0]["text"].lstrip().lower().startswith("<!doctype html>")
    assert body["stop_reason"] == "end_turn"
    assert body["usage"]["input_tokens"] == 256
    assert body["usage"]["output_tokens"] >= 1
    assert "prefix caching" in response.headers["x-apex-cache-control"]
    assert response.headers["x-apex-backend-model"] == api.QWEN4_MODEL


def test_anthropic_messages_tool_use(mock_server):
    response = _client().post("/v1/messages", json=_anthropic_body(tools=[WEATHER_TOOL]))
    assert response.status_code == 200
    body = response.json()
    types = [block["type"] for block in body["content"]]
    assert "text" in types
    assert "tool_use" in types
    tool_use = next(block for block in body["content"] if block["type"] == "tool_use")
    assert tool_use["name"] == "get_weather"
    assert tool_use["input"] == {"query": "mock"}
    assert body["stop_reason"] == "tool_use"


def test_anthropic_stream_event_sequence(mock_server):
    response = _client().post("/v1/messages", json=_anthropic_body(stream=True))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    text = response.text
    assert "event: message_start" in text
    assert "event: content_block_start" in text
    assert '"text_delta"' in text
    assert "event: content_block_stop" in text
    assert "event: message_delta" in text
    assert "event: message_stop" in text
    assert "[DONE]" not in text


def test_no_backend_returns_503(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(api, "BACKEND_URL", "http://127.0.0.1:1")
    client = _client()

    assert client.get("/health").status_code == 200

    response = client.post("/v1/chat/completions", json=_openai_body())
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["type"] == "apex_backend_unreachable"
    assert "127.0.0.1:1" in error["message"]

    streamed = client.post("/v1/chat/completions", json=_openai_body(stream=True))
    assert streamed.status_code == 503

    anthropic = client.post("/v1/messages", json=_anthropic_body())
    assert anthropic.status_code == 503
    assert anthropic.json()["error"]["type"] == "apex_backend_unreachable"


def test_anthropic_request_translation():
    body = {
        "model": "claude-opus-4-1",
        "max_tokens": 64,
        "system": [
            {"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "checking"},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{"type": "text", "text": "sunny"}],
                    }
                ],
            },
        ],
        "tools": [WEATHER_TOOL],
        "stop_sequences": ["END"],
    }
    payload = api.anthropic_to_openai(body)

    assert payload["model"] == api.QWEN4_MODEL
    assert payload["max_tokens"] == 64
    assert payload["stop"] == ["END"]
    assert [m["role"] for m in payload["messages"]] == ["system", "user", "assistant", "tool"]

    assistant = payload["messages"][2]
    assert assistant["content"] == "checking"
    call = assistant["tool_calls"][0]
    assert call["id"] == "toolu_1"
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}

    assert payload["messages"][3] == {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": "sunny",
    }

    tool = payload["tools"][0]
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "get_weather"
    assert tool["function"]["parameters"] == WEATHER_TOOL["input_schema"]

    # cache_control is consumed, never forwarded.
    assert "cache_control" not in json.dumps(payload)


def test_claude_alias_maps_to_registry_qwen4_id():
    registry = json.loads((ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    qwen4 = next(entry for entry in registry["models"] if entry["name"].startswith("Qwen4"))
    assert api.resolve_model("claude-sonnet-4-5") == qwen4["id"]
    assert api.resolve_model("claude-3-5-haiku") == qwen4["id"]
    assert api.resolve_model("qwen4-35b-a3b") == "qwen4-35b-a3b"


def test_anthropic_tool_choice_and_images_are_not_dropped_silently() -> None:
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    body = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "shot"}, image]},
        {"type": "text", "text": "see "}, image]}], "tools": [WEATHER_TOOL]}
    out = api.anthropic_to_openai({**body, "tool_choice": {"type": "tool", "name": "get_weather"}})
    assert out["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}
    assert out["messages"][0]["content"] == "shot[image omitted: this local model reads text only]"
    assert out["messages"][1]["content"] == "see [image omitted: this local model reads text only]"
    assert api.anthropic_to_openai({**body, "tool_choice": {"type": "any"}})["tool_choice"] == "required"
    assert "tool_choice" not in api.anthropic_to_openai(body)


def test_a_caller_who_hangs_up_stops_the_engine_request():
    import asyncio

    from apex_harness.server import app as gateway

    seen = []

    class Caller:
        def __init__(self, gone):
            self.gone = gone

        async def is_disconnected(self):
            return self.gone

    async def answer(seconds):
        try:
            await asyncio.sleep(seconds)
            return "answer"
        except asyncio.CancelledError:
            seen.append("cancelled")
            raise

    assert asyncio.run(gateway._unless_gone(Caller(False), answer(0.01))) == "answer"
    with pytest.raises(gateway.BackendDown):
        asyncio.run(gateway._unless_gone(Caller(True), answer(30)))
    assert seen == ["cancelled"]
