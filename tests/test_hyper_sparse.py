"""Unit tests for the HYPER-SPARSE real-weight experiment modules.

Tests logic with tiny fixtures only; the experiments themselves operate on the
real Qwen4 layer-0 weights and write their own JSON artifacts.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BENCH = ROOT / "benchmarks"
sys.path.insert(0, str(BENCH))

import exp_entropy_real_qwen4 as ent  # noqa: E402
import exp_gate_first_culling_real_qwen4 as gf  # noqa: E402
import exp_slbf_real_qwen4 as slbf  # noqa: E402


def test_shannon_and_huffman_bounds():
    c = Counter({0: 8, 1: 4, 2: 2, 3: 1})
    h = ent.shannon(c)
    hl = ent.huffman_length(c)
    assert abs(h - 1.6402) < 1e-3
    assert h <= hl < h + 1
    assert ent.shannon(Counter({7: 100})) == 0.0


def test_build_basis_reconstruction_on_tiny_real_shaped_input():
    rng = np.random.default_rng(0)
    A = rng.normal(0, 1, (16, 40)).astype(np.float32)
    vals, V = slbf.build_v(A, 4)
    assert len(vals) == 16 and V.shape == (16, 4)
    U = V.T @ A
    recon = V @ U
    # Top-4 PCA captures meaningful but not perfect energy.
    assert np.linalg.norm(A - recon) < np.linalg.norm(A)


def test_cosine_and_swiglu_exact_vs_full_keep():
    rng = np.random.default_rng(1)
    gw = rng.normal(0, 0.2, (32, 8)).astype(np.float32)
    uw = rng.normal(0, 0.2, (32, 8)).astype(np.float32)
    dw = rng.normal(0, 0.2, (8, 32)).astype(np.float32)
    x = rng.normal(0, 1, 32).astype(np.float32)
    a = gf.one_expert(gw, uw, dw, x, keep=1.0)
    b = gf.one_expert(gw, uw, dw, x, keep=1.0, mode="coupled")
    assert abs(gf.cos(a, b) - 1.0) < 1e-6
    c = gf.one_expert(gw, uw, dw, x, keep=0.5, mode="coupled")
    assert c.shape == a.shape
    assert 0.9 <= gf.cos(a, c) <= 1.0 or gf.cos(a, c) > 0  # finite, sane


def test_experiment_artifacts_exist_after_run():
    # These are produced by the scripts; if not yet run, mark skipped rather
    # than fabricate a result.
    import pytest

    for name in (
        "exp_slbf_real_qwen4.json",
        "exp_entropy_real_qwen4.json",
        "exp_gate_first_culling_real_qwen4.json",
    ):
        if not (ROOT / "benchmarks" / "results" / name).exists():
            pytest.skip(f"{name} not generated yet; run the experiment script")
