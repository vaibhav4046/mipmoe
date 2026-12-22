"""Tests for the 1M QSA-paged KV store, byte formulas, and budget endpoint."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.kv.qsa_paged_kv import (  # noqa: E402
    BF16_BYTES_PER_TOKEN,
    GDN_STATE_BYTES,
    INDEXER_BYTES_PER_TOKEN,
    Q4_0_BYTES_PER_TOKEN,
    Q8_0_BYTES_PER_TOKEN,
    QSAPagedKV,
    bytes_for_tokens,
    estimate_context_budget,
    pack_q4_0,
    unpack_q4_0,
)
from scripts.launch import build_llama_command  # noqa: E402
from server.guardrail_proxy import app as gateway_app  # noqa: E402
from server.hardware_probe import probe_hardware  # noqa: E402


def test_q4_0_pack_unpack_roundtrip():
    rng = np.random.default_rng(4)
    values = rng.normal(0.0, 0.5, size=320).astype(np.float32)
    packed = pack_q4_0(values)
    assert len(packed) == 10 * 18
    restored = unpack_q4_0(packed)
    assert restored.shape == values.shape
    mse = float(np.mean((restored - values) ** 2))
    assert mse < 0.01, mse


def test_exact_1m_byte_formulas():
    one_m = 1_048_576
    assert bytes_for_tokens(one_m, "bf16") / 1024 ** 3 == pytest.approx(20.0, abs=0.01)
    assert bytes_for_tokens(one_m, "q4_0") / 1024 ** 3 == pytest.approx(5.625, abs=0.01)
    assert bytes_for_tokens(one_m, "q8_0") / 1024 ** 3 == pytest.approx(10.625, abs=0.01)
    assert one_m * INDEXER_BYTES_PER_TOKEN / 1024 ** 2 == pytest.approx(320.0)
    assert GDN_STATE_BYTES == 60 * 1024 * 1024
    assert BF16_BYTES_PER_TOKEN == 20_480
    assert Q4_0_BYTES_PER_TOKEN == 5_760
    assert Q8_0_BYTES_PER_TOKEN == 10_880


def test_tier1_tier2_gather_matches_reference(tmp_path):
    total_tokens = 256
    with QSAPagedKV(tmp_path / "kv.bin", total_tokens=total_tokens,
                    quant="q4_0", hot_ram_bytes=512 * 1024) as store:
        assert store.total_blocks == 64
        payloads = {}
        for block_id in range(store.total_blocks):
            payload = bytes([block_id & 0xFF]) * store.bytes_per_block
            payloads[block_id] = payload
            store.write_block(block_id, payload)
        # Tier 1: promote blocks 0..7; Tier 2: the rest on disk.
        for block_id in range(8):
            store.promote(block_id, payloads[block_id])
        ids = [0, 3, 9, 2, 40, 1, 63, 7]
        result = store.gather(ids, promote=False)
        expected = b"".join(payloads[block_id] for block_id in ids)
        assert result == expected
        account = store.accounting()
        assert account["block_hit_rate"] == pytest.approx(0.625)  # 5 hits / 8 ids
        assert account["nvme_bytes_read_per_step"] == 3 * store.bytes_per_block
        assert account["vram_indexer_bytes"] == total_tokens * INDEXER_BYTES_PER_TOKEN


@pytest.mark.skipif(os.name != "nt", reason="uncached reads use a Windows call")
def test_uncached_windows_reads_match_buffered(tmp_path):
    path = tmp_path / "uncached_kv.bin"
    store = QSAPagedKV(path, total_tokens=64, quant="q4_0", hot_ram_bytes=64 * 1024)
    payloads = {}
    for block_id in range(16):
        payload = bytes([block_id]) * store.bytes_per_block
        payloads[block_id] = payload
        store.write_block(block_id, payload)
    store.close()

    direct = QSAPagedKV(
        path, total_tokens=64, quant="q4_0",
        hot_ram_bytes=64 * 1024, uncached=True,
    )
    try:
        ids = [0, 3, 7, 2]
        result = direct.gather(ids, promote=False)
        assert result == b"".join(payloads[i] for i in ids)
        assert direct.accounting()["uncached_reads"] is True
    finally:
        direct.close()


def test_budget_endpoint():
    client = TestClient(gateway_app)
    response = client.get("/kv/1m-budget", params={"context": 1_048_576, "quant": "q4_0"})
    assert response.status_code == 200
    body = response.json()
    assert body["context_tokens"] == 1_048_576
    assert body["kv_gib"] == pytest.approx(5.625, abs=0.01)
    assert body["indexer_mib"] == pytest.approx(320.0)
    assert isinstance(body["ram_fits"], bool)
    assert "backend_mode" in body
    bad = client.get("/kv/1m-budget", params={"context": 2_000_000})
    assert bad.status_code == 400


def test_estimate_context_budget_never_allocates():
    result = estimate_context_budget(16_384, 16.0, 6144, "q4_0")
    assert result["kv_gib"] < 0.1
    assert result["context_tokens"] == 16_384


def _fake_args(ctx_mode: str, tmp_path: Path):
    return argparse.Namespace(
        model=None, ctx=None, ctx_mode=ctx_mode, port=8080, backend_port=8081,
        slot_dir=str(tmp_path), cpu_only=False,
    )


def test_ctx_mode_builds_correct_flags(tmp_path):
    hw = probe_hardware()
    all_flags = {
        "--moe-cache-mib", "--moe-cache-cpu-share", "--slot-save-path", "-fa",
    }
    long_cmd = build_llama_command(_fake_args("long", tmp_path), hw, all_flags)
    assert "-c" in long_cmd and long_cmd[long_cmd.index("-c") + 1] == "131072"
    assert long_cmd[long_cmd.index("--cache-type-k") + 1] == "q8_0"
    assert long_cmd[long_cmd.index("--cache-type-v") + 1] == "q4_0"
    assert "--slot-save-path" in long_cmd

    one_m_cmd = build_llama_command(_fake_args("1m", tmp_path), hw, all_flags)
    assert one_m_cmd[one_m_cmd.index("-c") + 1] == "1048576"
    assert one_m_cmd[one_m_cmd.index("--cache-type-k") + 1] == "q4_0"
    assert one_m_cmd[one_m_cmd.index("--cache-type-v") + 1] == "q4_0"
    assert "-fa" in one_m_cmd
    assert "--slot-save-path" in one_m_cmd

    interactive = build_llama_command(_fake_args("interactive", tmp_path), hw, all_flags)
    assert int(interactive[interactive.index("-c") + 1]) <= 32768
