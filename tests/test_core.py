"""Core unit tests: bit-plane math, LOD allocation, hardware probe, gateway, mock."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.repacker.bitplane_repacker import (  # noqa: E402
    bitplane_gemv,
    decode_4bit_codes,
    dequantize_bitplanes,
    export_parity_fixture,
    load_parity_fixture,
    load_shard,
    quantize_to_bitplanes,
    save_shard,
    shard_bytes,
)
from engine.scheduler.lod_allocator import DynamicLODAllocator  # noqa: E402
from server.hardware_probe import probe_hardware  # noqa: E402
from server.guardrail_proxy import app as gateway_app  # noqa: E402


def test_bitplane_repacker_shapes_and_bit_exact_codes():
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.5, size=(64, 128)).astype(np.float32)
    shard = quantize_to_bitplanes(w)

    assert shard.lod0_2bit.shape == (64, 32)
    assert shard.lod1_2bit.shape == (64, 32)
    assert shard.scales.shape == (64, 1)
    assert shard.zero_points.shape == (64, 1)

    zero_points = np.repeat(shard.zero_points, shard.group_size, axis=1)
    scales = np.repeat(shard.scales, shard.group_size, axis=1)
    expected_q4 = np.clip(
        np.round((w - zero_points) / scales), 0, 15
    ).astype(np.uint8)
    np.testing.assert_array_equal(decode_4bit_codes(shard), expected_q4)
    assert shard_bytes(shard) > 0


def test_bitplane_repacker_quality_and_gemv():
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.5, size=(64, 128)).astype(np.float32)
    shard = quantize_to_bitplanes(w)
    assert shard.residual_err_4bit < shard.residual_err_2bit

    x = rng.normal(0.0, 1.0, size=(128,)).astype(np.float32)
    reference = w @ x
    y4 = bitplane_gemv(shard, x, use_lod1=True)
    y2 = bitplane_gemv(shard, x, use_lod1=False)
    err4 = float(np.mean((reference - y4) ** 2))
    err2 = float(np.mean((reference - y2) ** 2))
    assert err4 < err2

    # Dequantized 4-bit codes must round-trip to the quantizer's own values.
    zero_points = np.repeat(shard.zero_points, shard.group_size, axis=1)
    scales = np.repeat(shard.scales, shard.group_size, axis=1)
    np.testing.assert_allclose(
        dequantize_bitplanes(shard, use_lod1=True),
        zero_points + scales * decode_4bit_codes(shard).astype(np.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_bitplane_shard_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(11)
    shard = quantize_to_bitplanes(rng.normal(size=(8, 64)).astype(np.float32))
    path = save_shard(shard, tmp_path / "expert0.npz")
    restored = load_shard(path)
    assert restored.rows == shard.rows and restored.cols == shard.cols
    np.testing.assert_array_equal(restored.lod0_2bit, shard.lod0_2bit)
    np.testing.assert_array_equal(restored.lod1_2bit, shard.lod1_2bit)


def test_dynamic_lod_allocator_prioritizes_high_gate_experts():
    alloc = DynamicLODAllocator(
        expert_params=10_000_000, risk_budget=0.004, vram_cache_slots=4
    )
    routed = [
        (0, 0.40), (1, 0.25), (2, 0.10), (3, 0.08),
        (4, 0.06), (5, 0.05), (6, 0.04), (7, 0.02),
    ]
    lut = {i: (0.04, 0.001) for i in range(8)}
    decisions = alloc.allocate_layer(routed, lut)
    bits = {d.expert_id: d.bits for d in decisions}

    assert bits[0] == 4
    assert bits[7] == 2
    total_bytes = sum(d.bytes_read for d in decisions)
    uniform_4bit_bytes = 8 * int(10_000_000 * 4 / 8)
    assert total_bytes < uniform_4bit_bytes
    assert all(d.execution_tier in {"vram_gpu", "ram_cpu"} for d in decisions)


def test_hardware_probe_fields():
    hw = probe_hardware()
    assert hw.ram_total_gb > 0
    assert hw.cpu_cores_physical >= 1
    assert hw.recommended_ctx >= 16384
    assert hw.recommended_moe_cache_mib >= 0
    assert hw.safe_vram_budget_mb >= 0


def test_gateway_endpoints():
    client = TestClient(gateway_app)
    health = client.get("/health")
    assert health.status_code == 200
    assert "ram_available_gb" in health.json()

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    body = metrics.json()
    assert "estimated_cloud_savings_usd" in body
    assert "hardware" in body
    assert "requests" in body

    ui = client.get("/")
    assert ui.status_code == 200
    assert "MipMoE Control Center" in ui.text

    models = client.get("/v1/models")  # backend absent -> local fallback
    assert models.status_code == 200
    assert models.json()["data"][0]["id"]


def test_gateway_blocks_when_ram_is_low(monkeypatch):
    import server.guardrail_proxy as proxy

    monkeypatch.setattr(proxy, "_free_ram_gb", lambda: 0.4)
    client = TestClient(proxy.app)
    response = client.post(
        "/v1/chat/completions",
        json={"model": "local", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "mipmoe_memory_guardrail"


def test_mock_backend_is_deterministic_html():
    from scripts.mock_backend import app as mock_app

    client = TestClient(mock_app)
    models = client.get("/v1/models")
    assert models.status_code == 200

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock",
            "messages": [{"role": "user", "content": "Build a 3D zombie shooter clone"}],
        },
    )
    assert response.status_code == 200
    body = response.json()
    content = body["choices"][0]["message"]["content"]
    assert content.lstrip().lower().startswith("<!doctype html>")
    assert "canvas" in content
    assert body["usage"]["completion_tokens"] > 0


def test_groupwise_quantization_beats_per_row_mse():
    rng = np.random.default_rng(3)
    w = rng.normal(0.0, 0.5, size=(128, 1024)).astype(np.float32)
    fine = quantize_to_bitplanes(w, group_size=128)
    coarse = quantize_to_bitplanes(w, group_size=w.shape[1])

    assert fine.scales.shape == (128, 8)
    assert coarse.scales.shape == (128, 1)
    assert fine.residual_err_4bit < coarse.residual_err_4bit
    assert fine.residual_err_2bit < coarse.residual_err_2bit


def test_groupwise_exact_codes_and_npz_roundtrip(tmp_path):
    rng = np.random.default_rng(5)
    w = rng.normal(0.0, 0.5, size=(32, 512)).astype(np.float32)
    shard = quantize_to_bitplanes(w, group_size=128)

    expected = np.empty_like(w, dtype=np.uint8)
    for g in range(shard.scales.shape[1]):
        lo = g * shard.group_size
        hi = lo + shard.group_size
        expected[:, lo:hi] = np.clip(
            np.round(
                (w[:, lo:hi] - shard.zero_points[:, g : g + 1])
                / shard.scales[:, g : g + 1]
            ),
            0,
            15,
        ).astype(np.uint8)
    np.testing.assert_array_equal(decode_4bit_codes(shard), expected)

    path = save_shard(shard, tmp_path / "grouped.npz")
    restored = load_shard(path)
    assert restored.group_size == 128
    np.testing.assert_array_equal(restored.scales, shard.scales)
    np.testing.assert_array_equal(restored.lod1_2bit, shard.lod1_2bit)


def test_parity_fixture_roundtrip(tmp_path):
    rng = np.random.default_rng(9)
    w = rng.normal(0.0, 0.05, size=(16, 256)).astype(np.float32)
    shard = quantize_to_bitplanes(w, group_size=128)
    x = rng.uniform(-0.1, 0.1, size=(256,)).astype(np.float32)
    y2 = bitplane_gemv(shard, x, use_lod1=False)
    y4 = bitplane_gemv(shard, x, use_lod1=True)

    path = export_parity_fixture(shard, x, y2, y4, tmp_path / "parity.bin")
    loaded_shard, loaded_x, loaded_y2, loaded_y4 = load_parity_fixture(path)
    assert loaded_shard.group_size == 128
    np.testing.assert_array_equal(loaded_x, x)
    np.testing.assert_allclose(loaded_y2, y2, atol=1e-6)
    np.testing.assert_allclose(loaded_y4, y4, atol=1e-6)


def _cpu_bench_path() -> Path | None:
    candidates = [
        ROOT / "engine" / "build" / "cpu_avx2_lod_bench.exe",
        ROOT / "engine" / "build" / "cpu_avx2_lod_bench",
    ]
    return next((path for path in candidates if path.exists()), None)


@pytest.mark.skipif(_cpu_bench_path() is None, reason="native CPU kernel not compiled")
def test_python_to_compiled_avx2_parity(tmp_path):
    rng = np.random.default_rng(17)
    w = rng.normal(0.0, 0.05, size=(2048, 4096)).astype(np.float32)
    shard = quantize_to_bitplanes(w, group_size=128)
    x = rng.uniform(-0.1, 0.1, size=(4096,)).astype(np.float32)
    y2 = bitplane_gemv(shard, x, use_lod1=False)
    y4 = bitplane_gemv(shard, x, use_lod1=True)
    path = export_parity_fixture(shard, x, y2, y4, tmp_path / "native_parity.bin")

    result = subprocess.run(
        [str(_cpu_bench_path()), "--parity", str(path)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[PARITY] PASS" in result.stdout


@pytest.mark.parametrize("policy", ["mrs", "lru", "tinylfu_sketch"])
def test_allocator_policies_and_cache_stats(policy):
    allocator = DynamicLODAllocator(
        expert_params=1_000_000, risk_budget=0.004,
        vram_cache_slots=2, policy=policy,
    )
    lut = {eid: (0.04, 0.001) for eid in range(8)}
    for _ in range(3):
        allocator.allocate_layer([(0, 0.4), (1, 0.25), (2, 0.15), (3, 0.1), (4, 0.1)], lut)

    stats = allocator.cache_stats()
    assert stats["policy"] == policy
    assert stats["hits"] + stats["misses"] == 15
    assert 0.0 <= stats["hit_rate"] <= 1.0
    assert stats["slots_used"] <= stats["capacity"] + 1e-9
    assert stats["evictions"] >= 0
    assert stats["avg_resident_bits"] in (2.0, 3.0, 4.0) or 2.0 <= stats["avg_resident_bits"] <= 4.0

    allocator.reset()
    reset_stats = allocator.cache_stats()
    assert reset_stats["hits"] == 0 and reset_stats["misses"] == 0
    assert reset_stats["resident_count"] == 0


def test_invalid_cache_policy_rejected():
    with pytest.raises(ValueError):
        DynamicLODAllocator(policy="not_a_policy")


def test_predictive_prefetch_admits_before_routing():
    allocator = DynamicLODAllocator(
        expert_params=1_000_000, risk_budget=0.004,
        vram_cache_slots=4, policy="mrs",
    )
    count = allocator.prefetch([(10, 0.4), (11, 0.3), (12, 0.2)])
    assert count == 3
    stats = allocator.cache_stats()
    assert stats["prefetched"] == 3
    assert all(i in allocator.vram_resident for i in (10, 11, 12))
    assert stats["slots_used"] <= 4.0
    allocator.reset()
    assert allocator.cache_stats()["prefetched"] == 0
