"""Tokenomics: tracker honesty rules, usage parsing, middleware wiring, JSON endpoint."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from apex_harness import tokenomics
from apex_harness.tokenomics import collector, pricing, system
from apex_harness.tokenomics.middleware import parse_usage
from apex_harness.tokenomics.tracker import Tracker, usage_tokens


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_usage_tokens_for_three_protocols() -> None:
    assert usage_tokens({"usage": {"prompt_tokens": 5, "completion_tokens": 7}}) == (5, 7)
    assert usage_tokens({"usage": {"input_tokens": 3, "output_tokens": 9}}) == (3, 9)
    assert usage_tokens({"prompt_eval_count": 2, "eval_count": 4}) == (2, 4)
    assert usage_tokens({"usage": {"completion_tokens": True}}) == (None, None)
    assert usage_tokens({}) == (None, None)


def test_single_stream_and_swarm_aggregate_are_kept_apart() -> None:
    clock = Clock()
    tr = Tracker(clock)
    a = tr.begin()
    clock.t = 2.0
    tr.end(a, 0.5, 20)  # alone: 10 tok/s
    b, c = tr.begin(), tr.begin()  # overlapping pair
    clock.t = 4.0
    tr.end(b, None, 20)
    tr.end(c, None, 20)
    snap = tr.snapshot()
    assert snap["single_stream_tok_s"]["median"] == 10.0 and snap["single_stream_tok_s"]["runs"] == 1
    assert snap["swarm_aggregate_tok_s"]["value"] == 20.0 and snap["swarm_aggregate_tok_s"]["requests"] == 2
    assert snap["ttft_s"]["median"] == 0.5
    assert tr.token_totals() == (0, 60)


def test_empty_tracker_reports_none_not_zero() -> None:
    snap = Tracker().snapshot()
    assert snap["single_stream_tok_s"]["median"] is None
    assert snap["swarm_aggregate_tok_s"]["value"] is None and snap["ttft_s"]["median"] is None


def test_parse_usage_from_json_sse_and_ndjson() -> None:
    assert parse_usage(b'{"usage":{"prompt_tokens":1,"completion_tokens":2}}') == (1, 2)
    sse = (b'data: {"choices":[]}\n\ndata: {"usage":{"prompt_tokens":4,"completion_tokens":8}}\n\n'
           b"data: [DONE]\n\n")
    assert parse_usage(sse) == (4, 8)
    anth = (b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":11}}\n\n')
    assert parse_usage(anth) == (None, 11)
    assert parse_usage(b'{"done":true,"prompt_eval_count":3,"eval_count":6}\n') == (3, 6)
    assert parse_usage(b"garbage") == (None, None)


def _app(tracker: Tracker) -> TestClient:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat():
        return {"usage": {"prompt_tokens": 10, "completion_tokens": 30}}

    @app.post("/api/chat")
    async def stream():
        def gen():
            yield b'data: {"x":1}\n\n'
            yield b'data: {"usage":{"prompt_tokens":2,"completion_tokens":5}}\n\n'

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/v1/responses")
    async def fail():
        from fastapi.responses import JSONResponse

        return JSONResponse({"usage": {"completion_tokens": 99}}, status_code=503)

    app.add_middleware(tokenomics.TokenomicsMiddleware, tracker=tracker)
    return TestClient(app)


def test_middleware_records_reported_usage_only() -> None:
    tr = Tracker()
    client = _app(tr)
    client.post("/v1/chat/completions", json={})
    assert tr.token_totals() == (10, 30)
    client.post("/api/chat", json={})
    assert tr.token_totals() == (12, 35)
    assert tr.snapshot()["ttft_s"]["runs"] == 1  # only the streaming reply has a TTFT
    client.post("/v1/responses", json={})  # an error reply's usage is not counted
    assert tr.token_totals() == (12, 35)
    assert tr.snapshot()["requests_seen"] == 3


def test_system_readings_degrade_to_none(monkeypatch) -> None:
    monkeypatch.setattr(system.shutil, "which", lambda name: None)
    assert system.gpu() == {"vram_used_mib": None, "vram_total_mib": None, "gpu_temp_c": None, "source": None}
    assert system.shared_gpu_spill_mib() is None


def test_gpu_parses_nvidia_smi_output(monkeypatch) -> None:
    monkeypatch.setattr(system.shutil, "which", lambda name: "nvidia-smi")
    monkeypatch.setattr(system, "_run", lambda argv: "512, 6144, 61\n")
    assert system.gpu() == {"vram_used_mib": 512.0, "vram_total_mib": 6144.0, "gpu_temp_c": 61.0,
                            "source": "nvidia-smi"}
    monkeypatch.setattr(system, "_run", lambda argv: "garbage")
    assert system.gpu()["vram_used_mib"] is None


def test_shared_spill_parses_typeperf(monkeypatch) -> None:
    monkeypatch.setattr(system.sys, "platform", "win32")
    monkeypatch.setattr(system.shutil, "which", lambda name: "typeperf")
    mib = 1024 * 1024
    out = f'"(PDH-CSV 4.0)","a","b"\n"12/21/2026 10:00:00.000","{2 * mib}","{3 * mib}"\n"x"\n'
    monkeypatch.setattr(system, "_run", lambda argv: out)
    assert system.shared_gpu_spill_mib() == 5.0


def test_prefix_cache_hit_pct_is_none_until_upstream_reports() -> None:
    assert collector.prefix_cache_hit_pct({"prefix_cache": {"cached_prompt_tokens": None,
                                                            "total_prompt_tokens": None}}) is None
    assert collector.prefix_cache_hit_pct({"prefix_cache": {"cached_prompt_tokens": 25,
                                                            "total_prompt_tokens": 100}}) == 25.0


def test_active_bytes_per_token_is_labelled_estimate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("apex_harness.registry.is_local", lambda variant, models_dir: True)
    reg = tmp_path / "r.json"
    reg.write_text(json.dumps({"models": [{"id": "m", "name": "Foo-30B-A3B", "active_params_b": 3.0,
                                           "variants": [{"size_bytes": 3_000_000_000}]}]}))
    got = collector.active_bytes_per_token(reg)
    assert got["value"] == 300_000_000 and got["model"] == "m" and "estimate" in got["basis"]
    assert collector.active_bytes_per_token(tmp_path / "missing.json")["value"] is None


def test_price_estimate_is_labelled_and_configurable(tmp_path: Path, monkeypatch) -> None:
    out = pricing.estimate_saved_usd(1_000_000, 1_000_000)
    assert out["estimated_usd"] == 18.0 and out["label"].startswith("ESTIMATE ONLY")
    table = tmp_path / "p.json"
    table.write_text(json.dumps({"name": "mine", "usd_per_million_input_tokens": 1,
                                 "usd_per_million_output_tokens": 2}))
    monkeypatch.setenv("APEX_PRICE_TABLE", str(table))
    assert pricing.estimate_saved_usd(1_000_000, 1_000_000)["estimated_usd"] == 3.0
    table.write_text("{broken")
    assert pricing.load_table()["name"] == "placeholder-example"


def test_collect_and_endpoint_shape(monkeypatch) -> None:
    monkeypatch.setattr(system, "gpu", lambda: {"vram_used_mib": 100.0, "vram_total_mib": 400.0,
                                                "gpu_temp_c": 50.0, "source": "nvidia-smi"})
    monkeypatch.setattr(system, "shared_gpu_spill_mib", lambda: None)
    import apex_harness.server.app as api

    body = TestClient(api.app).get("/metrics/tokenomics").json()
    assert body["schema"] == "apex_harness.tokenomics.v1"
    assert body["gpu"]["vram_used_pct"] == 25.0 and body["gpu"]["shared_gpu_spill_mib"] is None
    assert body["estimated_cloud_savings"]["label"].startswith("ESTIMATE ONLY")
    for key in ("single_stream_tok_s", "swarm_aggregate_tok_s", "ttft_s", "prefix_cache_hit_pct",
                "active_bytes_per_token", "memory"):
        assert key in body
    assert TestClient(api.app).get("/metrics/tokenomics/host").status_code == 200
