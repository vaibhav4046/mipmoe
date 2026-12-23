"""Tests for the Protocol Hub: Ollama endpoints and MCP swarm tools.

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
from datetime import datetime
from pathlib import Path

import pytest
import uvicorn
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import apex_harness.mcp_server as mcp  # noqa: E402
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


def _tool_call(name: str, arguments: dict) -> dict:
    return mcp.handle(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    )


def _tool_text(result: dict) -> str:
    return result["content"][0]["text"]


# ---------------------------------------------------------------------------
# Ollama-compatible endpoints
# ---------------------------------------------------------------------------


def test_api_tags_lists_every_registry_id():
    registry = json.loads((ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    ids = [entry["id"] for entry in registry["models"]]

    response = _client().get("/api/tags")
    assert response.status_code == 200
    models = response.json()["models"]

    assert [model["name"] for model in models] == ids
    assert [model["model"] for model in models] == ids
    for model, entry in zip(models, registry["models"]):
        assert model["size"] == 0
        assert "note" in model
        datetime.fromisoformat(model["modified_at"])
        assert model["details"]["family"] == entry.get("architecture", "")
        assert model["details"]["parameter_size"] == f"{entry['active_params_b']}B"
        assert model["details"]["quantization_level"] == ""


def test_api_chat_non_stream(mock_server):
    response = _client().post(
        "/api/chat",
        json={
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Build an apple homepage clone"}],
            "stream": False,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"model", "created_at", "message", "done"}
    assert body["model"] == "qwen4-35b-a3b"
    assert body["message"]["role"] == "assistant"
    assert body["message"]["content"].lstrip().lower().startswith("<!doctype html>")
    assert body["done"] is True
    datetime.fromisoformat(body["created_at"])


def test_api_chat_stream_ndjson(mock_server):
    response = _client().post(
        "/api/chat",
        json={
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Build an apple homepage clone"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")

    lines = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert len(lines) > 2
    assert all(line["done"] is False for line in lines[:-1])
    assert lines[-1]["done"] is True
    assert lines[-1]["message"]["content"] == ""
    content = "".join(line["message"]["content"] for line in lines)
    assert content.lstrip().lower().startswith("<!doctype html>")
    for line in lines:
        assert line["message"]["role"] == "assistant"
        assert line["model"] == "qwen4-35b-a3b"


def test_api_generate_non_stream(mock_server):
    response = _client().post(
        "/api/generate",
        json={"model": "qwen4-35b-a3b", "prompt": "Say hello", "stream": False},
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"model", "created_at", "response", "done"}
    assert body["response"].lstrip().lower().startswith("<!doctype html>")
    assert body["done"] is True


def test_api_generate_stream_ndjson(mock_server):
    response = _client().post(
        "/api/generate",
        json={"model": "qwen4-35b-a3b", "prompt": "Say hello", "stream": True},
    )
    assert response.status_code == 200
    lines = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert lines[-1] == {
        "model": "qwen4-35b-a3b",
        "created_at": lines[-1]["created_at"],
        "response": "",
        "done": True,
    }
    assert all(line["done"] is False for line in lines[:-1])
    assert "".join(line["response"] for line in lines).lstrip().lower().startswith("<!doctype html>")


def test_ollama_no_backend_returns_503(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(api, "BACKEND_URL", "http://127.0.0.1:1")
    client = _client()

    for path, body in (
        ("/api/chat", {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": False}),
        ("/api/chat", {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True}),
        ("/api/generate", {"model": "m", "prompt": "hi", "stream": False}),
        ("/api/generate", {"model": "m", "prompt": "hi", "stream": True}),
    ):
        response = client.post(path, json=body)
        assert response.status_code == 503, path
        error = response.json()["error"]
        assert error["type"] == "apex_backend_unreachable"
        assert "127.0.0.1:1" in error["message"]


# ---------------------------------------------------------------------------
# MCP swarm / context tools
# ---------------------------------------------------------------------------


def test_mcp_spawn_swarm_with_mock(mock_server, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APEX_BACKEND_URL", mock_server)
    result = _tool_call("spawn_swarm", {"prompts": ["one", "two", "three"]})

    assert not result.get("isError")
    payload = json.loads(_tool_text(result))
    assert [item["index"] for item in payload["results"]] == [0, 1, 2]
    for item in payload["results"]:
        assert item["text"].lstrip().lower().startswith("<!doctype html>")
        assert item["completion_tokens"] > 0
    aggregate = payload["aggregate"]
    assert aggregate["n"] == 3
    assert aggregate["wall_s"] > 0
    assert aggregate["aggregate_tok_s"] > 0
    assert set(aggregate) == {"n", "wall_s", "aggregate_tok_s"}


def test_mcp_spawn_swarm_without_backend(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APEX_BACKEND_URL", "http://127.0.0.1:1")
    result = _tool_call("spawn_swarm", {"prompts": ["one", "two"]})

    assert result["isError"] is True
    assert "127.0.0.1:1" in _tool_text(result)
    assert "text" not in _tool_text(result)


def test_mcp_pager_1m_on_tmp_repo(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "alpha.py").write_text("def parse(value):\n    return value\n", encoding="utf-8")
    (repo / "beta.py").write_text("def other():\n    return 1\n", encoding="utf-8")

    result = _tool_call(
        "pager_1m", {"repo": str(repo), "query": "parse", "budget_tokens": 16}
    )

    assert not result.get("isError")
    text = _tool_text(result)
    assert "alpha.py:1-2" in text
    assert "def parse(value):" in text
    assert "other" not in text
    assert (repo / ".apex" / "context_index.json").is_file()


def test_mcp_pager_1m_missing_repo(tmp_path: Path):
    result = _tool_call("pager_1m", {"repo": str(tmp_path / "nope"), "query": "parse"})
    assert result["isError"] is True


BUFFER = "x = 1\nprint(x)\nx = 1\nprint(x)\nx = 2\nprint(x)\n"


def test_mcp_verify_edit_accepts_matching_edit():
    result = _tool_call("verify_edit", {"context": BUFFER, "suffix": "x = 2", "edit": "x = 1"})
    assert not result.get("isError")
    verdict = json.loads(_tool_text(result))
    assert verdict == {"accepted": True, "matched": 4}


def test_mcp_verify_edit_rejects_unknown_edit():
    result = _tool_call("verify_edit", {"context": BUFFER, "suffix": "x = 2", "edit": "x = 3"})
    assert not result.get("isError")
    verdict = json.loads(_tool_text(result))
    assert verdict["accepted"] is False
    assert verdict["matched"] == 0
