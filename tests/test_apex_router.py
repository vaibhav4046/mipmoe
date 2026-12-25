"""Tests for the adaptive workload router (apex_harness/router.py) and its server annotation.

The backend is the clearly-labeled test fixture server/mock_backend.py: no model
weights, GPU, or llama-server are involved.
"""
from __future__ import annotations

import json
import logging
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

from apex_harness import router  # noqa: E402
import apex_harness.server.app as api  # noqa: E402
from server.mock_backend import app as mock_app  # noqa: E402

CODING_MESSAGES = [
    {
        "role": "user",
        "content": (
            "Fix the failing test in apex_harness/server/app.py\n"
            "```python\nassert route_headers(None) == {}\n```"
        ),
    },
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"type": "function", "function": {"name": "apply_patch", "arguments": "{}"}}
        ],
    },
]
RESEARCH_MESSAGES = [
    {
        "role": "user",
        "content": (
            "Summarize these sources about sparse MoE inference:\n"
            + "background material on mixture of experts. " * 300
        ),
    }
]
CHAT_MESSAGES = [{"role": "user", "content": "Hello! How are you today?"}]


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


def _openai_body(stream: bool = False) -> dict:
    return {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Build an apple homepage clone"}],
        "stream": stream,
    }


def _anthropic_body() -> dict:
    return {
        "model": "claude-sonnet-4-5",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
    }


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        (CODING_MESSAGES, "coding"),
        (RESEARCH_MESSAGES, "research"),
        (CHAT_MESSAGES, "chat"),
    ],
)
def test_classify(messages: list[dict], expected: str) -> None:
    assert router.classify(messages) == expected  # deterministic: run twice
    assert router.classify(messages) == expected


def test_classify_anthropic_blocks() -> None:
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "```\nprint(1)\n```"}]}
    ]
    assert router.classify(messages) == "coding"


def test_classify_coding_tool_names() -> None:
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"function": {"name": "bash", "arguments": "{}"}}],
        }
    ]
    assert router.classify(messages) == "coding"


def test_classify_empty_is_chat() -> None:
    assert router.classify([]) == "chat"


def test_features_are_deterministic() -> None:
    assert router.features(CODING_MESSAGES) == router.features(CODING_MESSAGES)
    assert router.features(CODING_MESSAGES)["code_fences"] == 1
    assert router.features(CODING_MESSAGES)["file_paths"] >= 1
    assert router.features(RESEARCH_MESSAGES)["long_document"] is True


# ---------------------------------------------------------------------------
# Routing plan
# ---------------------------------------------------------------------------


def test_route_coding_long_context() -> None:
    plan = router.route("coding", 1_000_000)
    assert plan["virtual_pager"] is True
    assert plan["pager_budget"] == router.PAGER_MAX_TOKENS
    assert plan["prefix_cache"] is True
    assert plan["suffix_verifier"] is True
    assert plan["backend"] in router.BACKEND_NAMES
    assert plan == router.route("coding", 1_000_000)  # deterministic


def test_route_research_long_and_short() -> None:
    assert router.route("research", 131_072)["virtual_pager"] is True
    assert router.route("research", 4_096)["virtual_pager"] is False


def test_route_chat_never_pages() -> None:
    plan = router.route("chat", 1_000_000)
    assert plan["virtual_pager"] is False
    assert router.PAGER_MIN_TOKENS <= plan["pager_budget"] <= router.PAGER_MAX_TOKENS


def test_pager_budget_monotonic_and_clamped() -> None:
    budgets = [
        router.route("coding", ctx)["pager_budget"]
        for ctx in (0, 1, 32_768, 131_072, 262_144, 1_048_576, 10_000_000)
    ]
    assert budgets == sorted(budgets)
    assert budgets[0] == router.PAGER_MIN_TOKENS
    assert budgets[-1] == router.PAGER_MAX_TOKENS


def test_route_rejects_unknown_workload() -> None:
    with pytest.raises(ValueError):
        router.route("unknown", 100)


def test_compact_plan_is_stable_json() -> None:
    plan = router.route("chat", 128)
    text = router.compact_plan(plan)
    assert " " not in text
    assert json.loads(text) == plan


# ---------------------------------------------------------------------------
# Server annotation
# ---------------------------------------------------------------------------


def test_chat_completion_route_header(mock_server, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APEX_ROUTE", "1")

    response = TestClient(api.app).post("/v1/chat/completions", json=_openai_body())

    assert response.status_code == 200
    plan = json.loads(response.headers["x-apex-route"])
    assert plan["workload"] == "chat"
    assert plan["virtual_pager"] is False
    assert plan["prefix_cache"] is True


def test_route_logs_workload_and_plan(
    mock_server, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("APEX_ROUTE", "1")

    with caplog.at_level(logging.INFO, logger="apex_harness.server.app"):
        TestClient(api.app).post("/v1/chat/completions", json=_openai_body())

    assert "route workload=chat" in caplog.text
    assert "backend" in caplog.text


def test_route_env_off_removes_header_and_log(
    mock_server, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("APEX_ROUTE", "0")

    with caplog.at_level(logging.INFO, logger="apex_harness.server.app"):
        response = TestClient(api.app).post("/v1/chat/completions", json=_openai_body())

    assert response.status_code == 200
    assert "x-apex-route" not in response.headers
    assert "route workload=" not in caplog.text


def test_route_never_changes_the_answer(
    mock_server, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(api.app)
    monkeypatch.setenv("APEX_ROUTE", "0")
    plain = client.post("/v1/chat/completions", json=_openai_body()).json()
    monkeypatch.setenv("APEX_ROUTE", "1")
    annotated = client.post("/v1/chat/completions", json=_openai_body()).json()
    assert (
        annotated["choices"][0]["message"]["content"]
        == plain["choices"][0]["message"]["content"]
    )


def test_streaming_route_header(mock_server, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APEX_ROUTE", "1")

    response = TestClient(api.app).post(
        "/v1/chat/completions", json=_openai_body(stream=True)
    )

    assert response.status_code == 200
    assert json.loads(response.headers["x-apex-route"])["workload"] == "chat"


def test_messages_route_header(mock_server, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APEX_ROUTE", "1")

    response = TestClient(api.app).post("/v1/messages", json=_anthropic_body())

    assert response.status_code == 200
    plan = json.loads(response.headers["x-apex-route"])
    assert plan["workload"] == "chat"
    assert "x-apex-cache-control" in response.headers


def test_a_long_text_without_spaces_does_not_stop_the_server() -> None:
    import time

    from apex_harness.router import _FILE_PATH_RE

    started = time.perf_counter()
    for text in ("a" * 300_000, "a-" * 150_000, "a/" * 150_000, "a." * 150_000):
        _FILE_PATH_RE.findall(text)
    assert time.perf_counter() - started < 3
    found = _FILE_PATH_RE.findall(r"see src/app/main.py and C:\\work\\notes.txt, ./run.sh, config.toml, /etc/x/site.yaml")
    assert [name.replace("\\", "/").rsplit("/", 1)[-1] for name in found] == ["main.py", "notes.txt,", "run.sh", "config.toml", "site.yaml"]
