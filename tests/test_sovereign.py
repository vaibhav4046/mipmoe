"""Tests for the ASTRA-SOVEREIGN modules: DCEP routing/sparsity and binary audit.

Heavy real-weight sweeps live in scripts/exp_domain_expert_pruning.py; these
tests pin the pure logic with tiny fixtures so regressions fail fast.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from profiler import binary_re_audit as audit  # noqa: E402

try:
    import exp_domain_expert_pruning as dcep
except ModuleNotFoundError:     # the pruning experiments use torch, which the dev extra leaves out
    dcep = None
needs_torch = pytest.mark.skipif(dcep is None, reason="torch is not installed")


@needs_torch
def test_route_masked_reroute_never_selects_outside_mask():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, 8)).astype(np.float32)
    wr = rng.normal(size=(32, 8)).astype(np.float32)
    mask = np.zeros(32, bool)
    mask[[3, 7, 11, 20]] = True
    idx, w = dcep.route(x, wr, k=2, mask=mask)
    assert set(np.unique(idx).tolist()) <= set(np.where(mask)[0].tolist())
    assert np.allclose(w.sum(axis=-1), 1.0, atol=1e-5)


@needs_torch
def test_sparsity_prefers_concentrated_distribution():
    n = 64
    conc_idx = np.array([[0, 1]] * 100)
    conc_w = np.full((100, 2), 0.5, dtype=np.float32)
    spread_idx = np.tile(np.arange(32), (10, 1))
    spread_w = np.full((10, 32), 1 / 32, dtype=np.float32)
    a = dcep.sparsity(conc_idx, conc_w, n)
    b = dcep.sparsity(spread_idx, spread_w, n)
    assert a["normalized_mass_entropy"] < b["normalized_mass_entropy"]
    assert a["experts_for_95pct_mass"] <= b["experts_for_95pct_mass"]


@needs_torch
def test_cos_summary_gate():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(40, 16)).astype(np.float32)
    near = y + 1e-4 * rng.normal(size=y.shape).astype(np.float32)
    far = rng.normal(size=y.shape).astype(np.float32)
    assert dcep.cos(y, near)["pass_0985"] is True
    assert dcep.cos(y, far)["pass_0985"] is False


@needs_torch
def test_swiglu_is_deterministic_and_shape_correct():
    rng = np.random.default_rng(2)
    n_exp, hidden, ffn = 4, 8, 4
    wg = rng.normal(0, 0.2, (n_exp, hidden, ffn)).astype(np.float32)
    wu = rng.normal(0, 0.2, (n_exp, hidden, ffn)).astype(np.float32)
    wd = rng.normal(0, 0.2, (n_exp, ffn, hidden)).astype(np.float32)
    x = rng.normal(size=(6, hidden)).astype(np.float32)
    idx = np.array([[0, 1], [1, 2], [2, 3], [0, 3], [3, 1], [1, 0]])
    w = np.full((6, 2), 0.5, dtype=np.float32)
    a = dcep.swiglu(x, idx, w, wg, wu, wd)
    b = dcep.swiglu(x, idx, w, wg, wu, wd)
    assert a.shape == (6, hidden)
    assert np.array_equal(a, b)


def test_routing_dump_parser_roundtrip(tmp_path):
    import struct
    import sys as _sys

    _sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_routing_dump as ard

    path = tmp_path / "routing.bin"
    ids = [3, 7, 11]
    w = [0.5, 0.3, 0.2]
    with path.open("wb") as f:
        f.write(struct.pack("<ii", 21, len(ids)))
        f.write(struct.pack(f"<{len(ids)}i", *ids))
        f.write(struct.pack(f"<{len(ids)}f", *w))
        f.write(struct.pack("<ii", 21, 2))
        f.write(struct.pack("<2i", 3, 7))
        f.write(struct.pack("<2f", 0.6, 0.4))
    recs = ard.parse(path)
    assert len(recs) == 2
    layer, ids_r, w_r = recs[0]
    assert layer == 21 and ids_r.tolist() == ids
    assert abs(float(w_r.sum()) - 1.0) < 1e-6


def test_binary_audit_gguf_layout_on_local_model():
    gguf = ROOT / "tools" / "models" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
    if not gguf.exists():
        import pytest

        pytest.skip("local Qwen4 GGUF not present")
    report = audit.audit_gguf(gguf)
    assert report["arch"] == "qwen4exp"
    assert report["n_experts"] == 256
    assert report["n_experts_used"] == 8
    assert report["data_offset_aligned"] is True
    assert report["tensor_count"] > 500
    assert report["expert_tensors_gib"] > 1.0
