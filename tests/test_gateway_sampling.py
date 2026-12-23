"""The gateway fills low-bit sampling defaults on the way upstream."""
import httpx
import pytest
from fastapi.testclient import TestClient

from apex_harness.server import app as gateway


@pytest.fixture
def sent(monkeypatch):
    seen: list[dict] = []
    real_send = httpx.AsyncClient.send

    async def fake_send(self, request, **kwargs):
        import json

        seen.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", fake_send)
    yield seen
    monkeypatch.setattr(httpx.AsyncClient, "send", real_send)


def _chat(extra: dict) -> None:
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}], **extra}
    assert TestClient(gateway.app).post("/v1/chat/completions", json=body).status_code == 200


def test_low_bit_model_gets_defaults_and_client_values_win(sent, monkeypatch) -> None:
    monkeypatch.setenv("APEX_MODEL_FILE", "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
    _chat({})
    _chat({"min_p": 0.2})
    assert sent[0]["min_p"] == 0.01 and sent[0]["presence_penalty"] == 1.5
    assert sent[1]["min_p"] == 0.2


def test_higher_bit_model_is_left_alone(sent, monkeypatch) -> None:
    monkeypatch.setenv("APEX_MODEL_FILE", "Some-Model-Q4_K_M.gguf")
    _chat({})
    assert "min_p" not in sent[0] and "presence_penalty" not in sent[0]
