# Scaling 35B → 378B+ on consumer hardware (honest roofline)

Everything below is derived from **measured** bandwidth on this host
(`benchmarks/results/roofline_latest.json`: 32.97 GB/s OpenMP RAM copy,
1.9 GB/s NVMe) and exact byte arithmetic (`benchmarks/scale_pareto_sim.py`).
No number here is an aspiration.

| Model | Active params | Policy | Bytes/token | RAM ceiling | NVMe ceiling |
|---|---:|---|---:|---:|---:|
| 35B | 3B | uniform Q4 | 1430 MiB | 22.0 tok/s | 1.27 tok/s |
| 35B | 3B | uniform Q2 | 715 MiB | 44.0 tok/s | 2.53 tok/s |
| 35B | 3B | dynamic LOD 2.4b | 858 MiB | 36.6 tok/s | 2.11 tok/s |
| 80B | 3B | uniform Q2 | 715 MiB | 44.0 tok/s | 2.53 tok/s |
| 235B | 12B | uniform Q2 | 2861 MiB | 11.0 tok/s | 0.63 tok/s |
| 378B | 12B | uniform Q2 | 2861 MiB | 11.0 tok/s | 0.63 tok/s |

These are **upper bounds**: perfect cache, zero attention, zero routing,
zero sampling. Achieved decode is lower.

## Why the large models are NVMe-bound
At 2 bits, 378B weights are ~88 GiB. They cannot fit in 16 GB RAM, so every
token streams from NVMe at ~1.9 GB/s → under 1 tok/s regardless of kernel
optimization. The `sovereign_out_of_core_378b_moe` profile therefore promises
*capability*, not speed, and says so in `configs/model_registry.json`.

## What software actually recovered (measured here)
- Stock CUDA GEMV 15.71/28.83 GB/s → optimized 76.8/104.2 GB/s (4.9×/3.6×),
  bit-exact. This proves bandwidth headroom exists in silicon; the stock kernel
  was overhead-bound.
- Real Qwen4 layer-0 experts, naive `[hidden, ffn, expert]` layout: 1011 ms/step.
  Contiguous `[expert, hidden, ffn]` repack: 16.94 ms/step — **59.67×**, with
  numerically equivalent output. This is the single largest measured win and
  it comes purely from memory layout, not new hardware.
- QSA-MMU accounting from verified GGUF geometry: 350 MiB pinned VRAM for a
  1M-token context (0.1953% of blocks attended), 5 GiB cold arena.

## Hard walls (not solved)
1. Sustained non-speculative 100 tok/s on 35B with this RAM/VRAM is not
   physically achievable: RAM ceiling at 2-bit is ~44 tok/s before overhead.
2. <8 GB RAM cannot hold even the 11.5 GB 2-bit 35B weights.
3. Cold 1M prefill is minutes-to-hours on this host; only diff-only prefill
   over a persistent checkpoint is proven.
4. T-MAC-style LUT kernel measured 0.89 GB/s, far below AVX2 `vpmaddubsw`
   (12–25 GB/s). It is correct but not adopted.
