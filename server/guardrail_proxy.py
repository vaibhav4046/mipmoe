"""MipMoE OpenAI-compatible gateway with RAM guardrails and token-economics telemetry.

Sits between any coding harness (OpenCode / Hermes / DeepSeek) and the local
inference backend (llama-server, MipMoE Phase 2 engine, or the test mock backend).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
import psutil
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from engine.kv.qsa_paged_kv import estimate_context_budget
from server.hardware_probe import (
    OTHER_VRAM_HEADROOM_MIB,
    WINDOWS_VRAM_HEADROOM_MIB,
    profile_as_dict,
)

app = FastAPI(title="MipMoE Guardrail & Orchestration Gateway", version="2.0.0")

CONTEXT_CAP = int(os.environ.get("MIPMOE_CONTEXT_CAP", "1048576"))


def context_pressure(body: dict) -> tuple[float, int]:
    """Cheap pre-flight approximation of prompt length vs configured context cap."""
    text = json.dumps(body.get("messages", []), ensure_ascii=False)
    approx = len(text) // 4
    return round(min(1.0, approx / max(1, CONTEXT_CAP)), 6), approx

BACKEND_URL = os.environ.get("MIPMOE_BACKEND_URL", "http://127.0.0.1:8081").rstrip("/")
MIN_FREE_RAM_GB = float(os.environ.get("MIPMOE_MIN_FREE_RAM_GB", "1.2"))
ACTIVE_MODEL = os.environ.get(
    "MIPMOE_ACTIVE_MODEL", "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS"
)

# Reference frontier-API price in USD per 1M tokens, used only for a rough
# "cloud spend avoided" estimate. Override with env vars if desired.
CLOUD_INPUT_USD_PER_M = float(os.environ.get("MIPMOE_CLOUD_IN_USD_PER_M", "3.0"))
CLOUD_OUTPUT_USD_PER_M = float(os.environ.get("MIPMOE_CLOUD_OUT_USD_PER_M", "15.0"))

STATE: dict = {
    "started_at": time.time(),
    "requests": 0,
    "blocked_guardrail": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "last_tok_s": 0.0,
    "avg_tok_s": 0.0,
    "tok_s_history": [],
    "active_model": ACTIVE_MODEL,
}

UI_HTML_PATH = Path(__file__).resolve().parent / "ui" / "index.html"

# Backend-mode probing is cached so the UI poll (2 s) and harness requests do
# not each add another HTTP round trip to the backend on every call.
BACKEND_MODE_TTL_SEC = 3.0
_BACKEND_MODE_CACHE: dict = {"value": None, "checked_at": 0.0}


def reset_backend_mode_cache() -> None:
    """Test hook: force the next /health or /metrics call to re-detect the backend."""
    _BACKEND_MODE_CACHE["value"] = None
    _BACKEND_MODE_CACHE["checked_at"] = 0.0


async def detect_backend_mode() -> str:
    """Return mock_test_backend, live_inference, or unreachable.

    Checks the backend's /health first, then falls back to the `owned_by` field
    of /v1/models. Both calls have a short timeout and failures are swallowed:
    the gateway must stay up even when the backend is down.
    """
    now = time.monotonic()
    cached = _BACKEND_MODE_CACHE["value"]
    if cached is not None and (now - _BACKEND_MODE_CACHE["checked_at"]) < BACKEND_MODE_TTL_SEC:
        return cached

    mode = "unreachable"
    try:
        async with httpx.AsyncClient(timeout=0.6) as client:
            try:
                response = await client.get(f"{BACKEND_URL}/health")
                if response.status_code == 200:
                    payload = response.json()
                    if isinstance(payload, dict):
                        if payload.get("backend_mode") in (
                            "mock_test_backend", "live_inference", "unreachable"
                        ):
                            mode = payload["backend_mode"]
                        elif payload.get("mock") is True:
                            mode = "mock_test_backend"
            except Exception:
                pass

            if mode == "unreachable":
                response = await client.get(f"{BACKEND_URL}/v1/models")
                if response.status_code == 200:
                    payload = response.json()
                    owners = " ".join(
                        str(item.get("owned_by", ""))
                        for item in payload.get("data", [])
                        if isinstance(item, dict)
                    ).lower()
                    mode = "mock_test_backend" if "mock" in owners else "live_inference"
    except Exception:
        mode = "unreachable"

    _BACKEND_MODE_CACHE["value"] = mode
    _BACKEND_MODE_CACHE["checked_at"] = now
    return mode


def vram_guardrail_warning() -> bool:
    """True when a real GPU is within the OS headroom floor (WDDM cliff risk)."""
    hardware = profile_as_dict()
    free_mb = int(hardware.get("vram_free_mb", 0) or 0)
    if free_mb <= 0:
        return False
    headroom = (
        WINDOWS_VRAM_HEADROOM_MIB
        if hardware.get("os_name") == "Windows"
        else OTHER_VRAM_HEADROOM_MIB
    )
    return free_mb < headroom


def _free_ram_gb() -> float:
    return psutil.virtual_memory().available / (1024 ** 3)


def _estimated_cloud_savings_usd() -> float:
    in_cost = (STATE["prompt_tokens"] / 1_000_000.0) * CLOUD_INPUT_USD_PER_M
    out_cost = (STATE["completion_tokens"] / 1_000_000.0) * CLOUD_OUTPUT_USD_PER_M
    return round(in_cost + out_cost, 4)


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    if UI_HTML_PATH.exists():
        return HTMLResponse(UI_HTML_PATH.read_text(encoding="utf-8"))
    return HTMLResponse(
        "<html><title>MipMoE Control Center</title>"
        "<h1>MipMoE Control Center</h1>"
        "<p>UI file missing. See <code>/metrics</code> and <code>/v1/models</code>.</p></html>"
    )


@app.get("/health")
async def health() -> JSONResponse:
    free_gb = round(_free_ram_gb(), 2)
    return JSONResponse(
        {
            "status": "ok" if free_gb >= MIN_FREE_RAM_GB else "degraded_low_ram",
            "backend_url": BACKEND_URL,
            "ram_available_gb": free_gb,
            "min_free_ram_gb": MIN_FREE_RAM_GB,
            "backend_mode": await detect_backend_mode(),
        }
    )


@app.get("/metrics")
async def get_metrics() -> JSONResponse:
    vm = psutil.virtual_memory()
    return JSONResponse(
        {
            **STATE,
            "uptime_sec": round(time.time() - STATE["started_at"], 1),
            "estimated_cloud_savings_usd": _estimated_cloud_savings_usd(),
            "ram_used_pct": vm.percent,
            "ram_available_gb": round(vm.available / (1024 ** 3), 2),
            "min_free_ram_gb": MIN_FREE_RAM_GB,
            "backend_mode": await detect_backend_mode(),
            "vram_guardrail_warning": vram_guardrail_warning(),
            "hardware": profile_as_dict(),
        }
    )


@app.get("/kv/1m-budget")
async def kv_budget(context: int = 1_048_576, quant: str = "q4_0") -> JSONResponse:
    """Exact RAM/VRAM/NVMe fit math for any context up to 1,048,576 tokens."""
    hardware = profile_as_dict()
    try:
        result = estimate_context_budget(
            context,
            hardware["ram_total_gb"],
            hardware["vram_total_mb"],
            quant,
        )
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    return JSONResponse(
        {
            **result,
            "backend_mode": await detect_backend_mode(),
            "note": "geometry calculation, not a measured llama-server allocation",
        }
    )


@app.get("/v1/models")
async def list_models() -> JSONResponse:
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(f"{BACKEND_URL}/v1/models")
            if response.status_code == 200:
                return JSONResponse(response.json())
    except Exception:
        pass
    return JSONResponse(
        {
            "object": "list",
            "data": [
                {
                    "id": ACTIVE_MODEL,
                    "object": "model",
                    "owned_by": "mipmoe-local",
                }
            ],
        }
    )


@app.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: Request):
    free_gb = _free_ram_gb()
    if free_gb < MIN_FREE_RAM_GB:
        STATE["blocked_guardrail"] += 1
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "type": "mipmoe_memory_guardrail",
                    "message": (
                        f"Blocked to prevent OS swap thrashing: {free_gb:.2f} GB RAM free "
                        f"< {MIN_FREE_RAM_GB:.2f} GB threshold. "
                        "Close heavy apps or lower the context length."
                    ),
                }
            },
        )

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "invalid JSON body"})

    is_stream = bool(body.get("stream", False))
    ratio, approx_tokens = context_pressure(body)
    STATE["requests"] += 1
    started = time.perf_counter()

    if is_stream:
        async def event_stream():
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    "POST", f"{BACKEND_URL}/v1/chat/completions", json=body
                ) as response:
                    async for chunk in response.aiter_bytes():
                        yield chunk

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "X-MipMoE-Context-Ratio": str(ratio),
                "X-MipMoE-Context-Approx-Tokens": str(approx_tokens),
            },
        )

    try:
        async with httpx.AsyncClient(timeout=None) as client:
            response = await client.post(
                f"{BACKEND_URL}/v1/chat/completions", json=body
            )
            response.raise_for_status()
            data = response.json()
    except Exception as exc:
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "type": "mipmoe_backend_unreachable",
                    "message": f"Local inference backend ({BACKEND_URL}) unreachable: {exc}",
                }
            },
        )

    elapsed = max(0.001, time.perf_counter() - started)
    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    STATE["prompt_tokens"] += prompt_tokens
    STATE["completion_tokens"] += completion_tokens

    if completion_tokens > 0:
        speed = round(completion_tokens / elapsed, 2)
        STATE["last_tok_s"] = speed
        STATE["tok_s_history"] = (STATE["tok_s_history"] + [speed])[-30:]
        STATE["avg_tok_s"] = round(
            sum(STATE["tok_s_history"]) / len(STATE["tok_s_history"]), 2
        )

    return JSONResponse(
        data,
        headers={
            "X-MipMoE-Context-Ratio": str(ratio),
            "X-MipMoE-Context-Approx-Tokens": str(approx_tokens),
        },
    )
