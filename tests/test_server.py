"""Phase 1 server/gateway audit tests.

These exercise the real guardrail proxy against the clearly-labeled test-only
mock backend. No model weights and no GPU inference are involved.
"""
from __future__ import annotations

import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path

import pytest
import uvicorn
import yaml
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import server.guardrail_proxy as proxy  # noqa: E402
from scripts.launch import probe_llama_server_flags  # noqa: E402
from server.hardware_probe import (  # noqa: E402
    OTHER_VRAM_HEADROOM_MIB,
    WINDOWS_VRAM_HEADROOM_MIB,
    probe_hardware,
)
from server.mock_backend import app as mock_app  # noqa: E402


@pytest.fixture
def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def mock_server(free_port: int, monkeypatch: pytest.MonkeyPatch):
    """Run the mock backend in a thread and point the gateway at it."""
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
                ready = response.status == 200
                if ready:
                    break
        except (urllib.error.URLError, OSError):
            time.sleep(0.1)
    assert ready, "mock backend did not become ready"

    monkeypatch.setattr(proxy, "BACKEND_URL", url)
    proxy.reset_backend_mode_cache()
    yield url

    server.should_exit = True
    thread.join(timeout=10)
    proxy.reset_backend_mode_cache()


def _client() -> TestClient:
    return TestClient(proxy.app)


def _chat_body(stream: bool = False) -> dict:
    return {
        "model": "mock-local-fixture",
        "messages": [{"role": "user", "content": "Build an apple homepage clone"}],
        "stream": stream,
    }


def test_hardware_probe_schema_and_headroom():
    hw = probe_hardware()
    data = asdict(hw)
    for key in (
        "os_name", "cpu_cores_physical", "cpu_cores_logical", "ram_total_gb",
        "disk_free_gb", "gpu_vendor", "vram_total_mb", "vram_free_mb",
        "vram_used_mb", "safe_vram_budget_mb", "recommended_moe_cache_mib",
        "recommended_cpu_share", "recommended_model", "recommended_ctx",
    ):
        assert key in data, key

    assert data["vram_total_mb"] >= 0
    assert data["vram_free_mb"] >= 0
    assert data["vram_used_mb"] == max(0, data["vram_total_mb"] - data["vram_free_mb"])
    assert data["recommended_moe_cache_mib"] % 64 == 0

    headroom = (
        WINDOWS_VRAM_HEADROOM_MIB if hw.os_name == "Windows" else OTHER_VRAM_HEADROOM_MIB
    )
    expected = max(0, hw.vram_total_mb - headroom) if hw.vram_total_mb > 0 else 0
    assert hw.safe_vram_budget_mb == expected


def test_ram_guardrail_503_and_counter(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(proxy, "_free_ram_gb", lambda: 0.5)
    before = proxy.STATE["blocked_guardrail"]
    response = _client().post("/v1/chat/completions", json=_chat_body())
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "mipmoe_memory_guardrail"
    assert proxy.STATE["blocked_guardrail"] == before + 1


def test_invalid_json_returns_400(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(proxy, "_free_ram_gb", lambda: 10.0)
    response = _client().post(
        "/v1/chat/completions",
        content=b"{ this is not json",
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 400
    assert "invalid JSON" in response.json()["error"]


def test_backend_down_returns_502(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(proxy, "_free_ram_gb", lambda: 10.0)
    monkeypatch.setattr(proxy, "BACKEND_URL", "http://127.0.0.1:1")
    proxy.reset_backend_mode_cache()
    response = _client().post("/v1/chat/completions", json=_chat_body())
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "mipmoe_backend_unreachable"


def test_backend_mode_detected_as_mock(mock_server, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(proxy, "_free_ram_gb", lambda: 10.0)
    client = _client()
    assert client.get("/health").json()["backend_mode"] == "mock_test_backend"
    metrics = client.get("/metrics").json()
    assert metrics["backend_mode"] == "mock_test_backend"
    assert isinstance(metrics["vram_guardrail_warning"], bool)


def test_non_stream_passthrough(mock_server, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(proxy, "_free_ram_gb", lambda: 10.0)
    prompt_before = proxy.STATE["prompt_tokens"]
    response = _client().post("/v1/chat/completions", json=_chat_body(stream=False))
    assert response.status_code == 200
    body = response.json()
    content = body["choices"][0]["message"]["content"]
    assert content.lstrip().lower().startswith("<!doctype html>")
    assert proxy.STATE["prompt_tokens"] > prompt_before


def test_sse_passthrough(mock_server, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(proxy, "_free_ram_gb", lambda: 10.0)
    response = _client().post("/v1/chat/completions", json=_chat_body(stream=True))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    chunks = [line for line in response.text.splitlines() if line.startswith("data: ")]
    assert len(chunks) > 2
    assert "data: [DONE]" in response.text


def test_probe_llama_server_flags_legacy_and_rolling():
    legacy = """Usage: llama-server [options]
  -m,  --model FNAME
       --moe-cache-mib N
       --cpu-moe
       --slot-save-path PATH
"""
    rolling = legacy + "       --moe-cache-cpu-share FLOAT\n"
    legacy_flags = probe_llama_server_flags(legacy)
    rolling_flags = probe_llama_server_flags(rolling)
    assert "--moe-cache-mib" in legacy_flags
    assert "--slot-save-path" in legacy_flags
    assert "--moe-cache-cpu-share" not in legacy_flags
    assert "--moe-cache-cpu-share" in rolling_flags


def test_ui_has_valid_css_and_mock_banner():
    html = (ROOT / "server" / "ui" / "index.html").read_text(encoding="utf-8")
    assert "* { box-sizing: border-box; }" in html
    assert 'id="mock-banner"' in html
    assert 'backend_mode === "mock_test_backend"' in html
    assert "probe-send" in html
    assert "HTTP ${response.status}" in html


def test_harness_configs_are_consistent():
    opencode = json_load(ROOT / "configs" / "opencode.json")
    assert (
        opencode["provider"]["mipmoe"]["options"]["baseURL"]
        == "http://127.0.0.1:8080/v1"
    )
    for model in opencode["provider"]["mipmoe"]["models"].values():
        assert model["limit"]["context"] >= 16384

    deepseek = json_load(ROOT / "configs" / "deepseek_harness.json")
    assert deepseek["api_base"] == "http://127.0.0.1:8080/v1"
    assert deepseek["context_length"] >= 16384

    hermes = yaml.safe_load((ROOT / "configs" / "hermes_agent.yaml").read_text(encoding="utf-8"))
    assert hermes["model"]["base_url"] == "http://127.0.0.1:8080/v1"
    assert hermes["runtime"]["context_window"] >= 16384

    registry = json_load(ROOT / "configs" / "model_registry.json")
    for profile in registry["profiles"]:
        assert profile["recommended_ctx"] >= 16384


def json_load(path: Path):
    import json

    return json.loads(path.read_text(encoding="utf-8"))
