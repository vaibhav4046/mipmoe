# HYPER-SPARSE discovery report — real Qwen4 layer-0 weights (2026-12-12)

All numbers below were **measured** on the extracted real Qwen4-35B-A3B
layer-0 expert tensors (`benchmarks/results/experts_layer0.npz`, 845.9 MB,
256 experts, all finite). No synthetic weights were used in the experiments.
Unit tests use tiny fixtures only to verify helper logic.

## Experiment 1 — SLBF cross-expert factorization: **NO-GO**

`benchmarks/results/exp_slbf_real_qwen4.json`

Measured PCA energy captured across the 256 real experts:

| projection | top-1 | top-8 | top-32 | top-64 |
|---|---:|---:|---:|---:|
| gate | 0.95% | 7.28% | 21.81% | 36.81% |
| up | 0.94% | 7.20% | 21.43% | 36.18% |
| down | 0.41% | 3.24% | 12.88% | 25.63% |

The experts are **not** strongly redundant: even rank-64 captures only ~37%
of gate/up energy. SwiGLU output cosine after rank-k reconstruction:

| budget | rank k | cosine (median) | projected full model | wall speedup |
|---:|---:|---:|---:|---:|
| 75% | 191 | 0.8061 | 9.08 GiB | 0.97× |
| 60% | 153 | 0.6619 | 7.89 GiB | 1.14× |
| 50% | 127 | 0.5670 | 7.10 GiB | 1.22× |
| 40% | 102 | 0.3939 | 6.30 GiB | 1.63× |

**Verdict:** fails the ≥0.98 cosine gate by a wide margin, and even at 40%
budget the projected footprint is 6.30 GiB — still above the claimed 4.5 GiB
VRAM target. The premise that 35B compresses to <4.5 GiB via SLBF is not
supported by these real weights.

## Experiment 2 — dtANS entropy bandwidth multiplier: **NO-GO**

`benchmarks/results/exp_entropy_real_qwen4.json`

Real IQ2_XXS bytes from `blk.0.ffn_gate_exps.weight`:

- packed-byte Shannon entropy: **7.9172 bits/byte** (near the 8-bit maximum)
- optimal Huffman length: 7.9509 bits/byte
- per-2-bit-code entropy: 1.9964 bits (near the 2-bit maximum)
- measured zlib block ratio: **0.9981**
- virtual bandwidth multiplier from measured compression: **1.002×**
- projected effective bandwidth: 104.4 GB/s (vs measured 104.2 GB/s)

The codes are already entropy-optimal. There is essentially **no** entropy
headroom: the claimed 1.35–1.60× lossless multiplier does not exist in these
bytes. (The 2.0/4.0-bit LOD entropy figures are by construction from quantile
binning, not a discovery.)

## Experiment 3 — Gate-first culling + ACE skipping: **PARTIAL GO / NO-GO**

`benchmarks/results/exp_gate_first_culling_real_qwen4.json`

Gate-first neuron keep ratio (real SwiGLU outputs, 8 prompts, top-8 experts):

| keep | naive cos | coupled cos | byte factor |
|---:|---:|---:|---:|
| 1.00 | 1.00000 | — | 1.000 |
| 0.70 | 0.99483 | 0.99490 | 0.800 |
| 0.60 | 0.98842 | 0.98830 | 0.733 |
| 0.50 | 0.97773 | 0.97815 | 0.667 |
| 0.40 | 0.96238 | 0.96173 | 0.600 |
| 0.30 | 0.94131 | 0.94311 | 0.533 |

Coupled kurtosis/column-norm importance is statistically indistinguishable
from plain `|silu(gate)|` here (Δcos ≤ 0.0004) — no reason to prefer it.

ACE-style expert skipping at matched compute (the required control):

| k_eff | cosine | byte factor |
|---:|---:|---:|
| 8 | 1.00000 | 1.000 |
| 6 | 0.87608 | 0.750 |
| 5 | 0.75416 | 0.625 |
| 4 | 0.68984 | 0.500 |

**Verdict:** gate-first culling at **keep = 0.6** is the only configuration
that passes ≥0.985 (cos 0.988, 26.7% byte reduction). keep ≤ 0.55 fails.
Expert skipping to k=6 **collapses** cosine to 0.876 — the claimed 50% expert
skip is not compatible with output parity on these real experts.

Roofline (upper bounds from measured 35 GB/s DDR5 / 104.2 GB/s GDDR6):
keep=1.0/k=8 → 0.94 GB/tok, 110.9 tok/s GDDR6;
keep=0.6/k=8 → 0.69 GB/tok (≈151 tok/s ceiling); speculation multipliers are
shown in the JSON but should not be read as achieved rates.

## Experiment 4 — CUDA gate-first kernel: **NOT BUILT**

The spec authorized building it only if `keep_ratio ≤ 0.55` holds cos ≥ 0.985.
Measured keep=0.5 gives cos 0.978 < 0.985, so the precondition **fails**.
No `gate_first_swiglu_sm86.cu` was created. A keep=0.6 kernel remains a future
option, but it would deliver only 26.7% byte reduction, not the claimed 36.7%.

## Final Go/No-Go on breaking 100 tok/s

| invention | real-weight evidence | verdict |
|---|---|---|
| SLBF basis | cos 0.57 at 50%; ≥6.3 GiB footprint | **No-Go** |
| dtANS entropy | 1.002× measured multiplier | **No-Go** |
| Gate-first culling | keep=0.6 → cos 0.988, 26.7% bytes saved | **Go (limited)** |
| Coupled importance | Δcos ≤ 0.0004 vs naive | **No benefit** |
| ACE expert skipping | k=6 → cos 0.876 | **No-Go** |
| Loop4 / speculative stacks | not measured on real weights here | **Unproven** |

**Unvarnished verdict:** none of the three physics-breakers achieves a quality-
preserving path under 4.5 GiB or below 0.25 GB/token on the real layer-0
weights. The only measured quality-safe lever is gate-first neuron culling at
keep≈0.6, worth ~27% active-byte reduction. Combining it with the already
verified 59.67× contiguous-repack win is the honest next engineering step;
claiming 100+ tok/s from SLBF/dtANS/ACE is not supported by this evidence.

## Quality gate status

- `tests/test_hyper_sparse.py`: helper-logic tests pass (3 passed, 1 artifact
  check skipped until all three experiment JSONs exist — they now do, so the
  skip will resolve on the next run).
- No compression knob is merged into C++/CUDA: all remain research artifacts.
