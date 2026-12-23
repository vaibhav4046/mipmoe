"""Tests for the ASTRA-ZERO inventions (QSA-MMU, CB-SEC, drafter, entropy, router)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.calibration import router_calibrator as rc  # noqa: E402
from engine.kv.qsa_mmu import QSAGeometry, QSAMMU  # noqa: E402
from engine.looping import entropy_gate as eg  # noqa: E402
from engine.repacker import gguf_dequant as gd  # noqa: E402
from engine.scheduler.cb_sec_allocator import CBSECAllocator  # noqa: E402
from engine.speculative.ngram_burst_editor import NgramBurstEditor  # noqa: E402
from engine.speculative.online_drafter_lora import smoke_test  # noqa: E402
from engine.speculative.rejection_logger import RejectionLogger  # noqa: E402


def test_qsa_geometry_matches_verified_gguf_metadata():
    g = QSAGeometry()
    assert g.total_blocks == 262_144
    assert g.top_k_blocks == 512
    assert abs(g.accounting()["fraction_attended"] - 0.001953) < 1e-6
    assert g.accounting()["total_pinned_vram_mib"] < 600
    assert g.kv_arena_bytes >= 5 * 2**30


def test_qsa_mmu_l1_hit_rate_increases_with_reuse(tmp_path):
    # Tiny geometry: the test verifies LRU reuse, not 1M-scale byte accounting,
    # so it must not allocate a multi-GiB arena.
    small = QSAGeometry(context_length=4096, qsa_layers=1)
    pager = QSAMMU(geometry=small, arena_path=tmp_path / "arena.bin", l1_cache_mib=16)
    blocks = list(range(min(512, small.total_blocks)))
    first = pager.fetch_blocks(blocks)
    second = pager.fetch_blocks(blocks)
    assert first == len(blocks) * pager.g.kv_block_bytes
    assert second == 0
    stats = pager.stats.as_dict()
    assert stats["l1_hit_rate"] == 0.5
    assert stats["blocks_examined"] == 2 * len(blocks)


def test_cbsec_coalesces_multi_token_verification():
    a = CBSECAllocator(vram_slots=8, top_k=8)
    gates = [[0.9, 0.8, 0.3, 0.2, 0.1, 0.08, 0.05, 0.02] for _ in range(4)]
    decisions = a.plan_layer(gates)
    assert len(decisions) == 4
    stats = a.stats.as_dict()
    # Same experts for all four drafts -> 8 unique loads instead of 32.
    assert stats["baseline_unique_loads"] == 32
    assert stats["coalesced_unique_loads"] == 8
    assert stats["traffic_reduction_pct"] == 75.0
    for token in decisions:
        assert token[0].bits == 4 and token[0].tier == "vram_gpu"
        assert token[1].bits == 4


def test_rejection_logger_roundtrip_and_bounds(tmp_path):
    log = RejectionLogger(tmp_path / "r.db", max_rows=3)
    for i in range(6):
        log.log("repo-a", [1, 2], [3, 4], 2, 3)
    assert log.stats()["rows"] == 3
    rows = log.recent(10, "repo-a")
    assert len(rows) == 3 and rows[0]["accepted_len"] == 2


def test_ngram_burst_drafts_exact_span():
    editor = NgramBurstEditor()
    editor.add_file("const answer = compute(value);\nreturn answer;\n")
    burst = editor.draft("const answer = ")
    assert burst.source == "ngram_prompt_lookup"
    assert burst.tokens[:3] == ["compute", "(", "value"]


def test_online_drafter_smoke_reduces_mse_and_is_lossless():
    r = smoke_test(steps=20)
    assert r["mse_decreased"] is True
    assert r["verification_lossless"] is True
    assert r["accepted_len_after"] > r["accepted_len_before"]


def test_entropy_gate_routes_boilerplate_and_high_entropy():
    gate = eg.EntropyGate()
    sharp = np.random.default_rng(0).normal(0, 6, 64)
    flat = np.random.default_rng(1).normal(0, 0.3, 64)
    assert gate.decide(sharp).loops == 1
    assert gate.decide(flat).loops >= 2
    assert gate.decide(sharp, draft_rejected=True).loops == 3
    assert eg.logit_entropy(flat).shape == ()


def test_router_calibration_reduces_kl():
    r = rc.demo()
    assert r["kl_reduced"] is True
    assert r["kl_after"] < r["kl_before"]
    assert r["router_params_full_model"] == 20_971_520


def test_think_infer_backend_config_and_parser():
    import json

    cfg = json.loads((ROOT / "configs" / "think_infer_backend.json").read_text(encoding="utf-8"))
    assert cfg["openai_base_url"] == "http://127.0.0.1:18096/v1"
    assert cfg["apex_gateway_url"] == "http://127.0.0.1:8080/v1"
    assert cfg["build_arch"] == "sm_86"

    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "launch.py"),
         "--backend", "think-infer", "--dry-run"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr[-500:]
    assert "18096" in result.stdout


def test_gguf_iq2_block_sizes_and_roundtrip():
    assert gd.IQ2XXS_BLOCK == 66
    assert gd.IQ2XS_BLOCK == 74
    rng = np.random.default_rng(5)
    raw = rng.integers(0, 256, 66 * 4, dtype=np.uint8).tobytes()
    out = gd.dequant_iq2_xxs(raw, 256 * 4)
    assert out.shape == (1024,) and bool(np.isfinite(out).all())


def test_dequant_keeps_the_gguf_axis_order():
    # GGUF writes ne0 fastest: the first ne0 values are row (0, 0), and each expert (ne2) is one contiguous block
    flat = np.arange(24, dtype="<f4")
    out = gd.dequant_tensor(flat.tobytes(), gd.GGUF_TYPE_F32, [4, 3, 2])
    assert out.shape == (4, 3, 2)
    assert out[:, 0, 0].tolist() == [0, 1, 2, 3]
    assert sorted(out[:, :, 1].ravel().tolist()) == list(range(12, 24))


def test_iq2_xxs_reads_all_four_grid_indices_from_the_first_word():
    # one block: scale 1.0, group 0 uses grid entries 1, 2, 3, 4; no signs, block scale (0.5 + 0) * 0.25
    raw = np.float16(1.0).tobytes() + bytes([1, 2, 3, 4, 0, 0, 0, 0]) + bytes(56)
    out = gd.dequant_iq2_xxs(raw, 256)[:32].reshape(4, 8)
    assert np.array_equal(out, gd._GRID_XXS[[1, 2, 3, 4]].astype(np.float32) * 0.125)
