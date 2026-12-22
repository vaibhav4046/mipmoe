# Software as the hardware substitute — measured, 2026-12-11

## The question
Can a "decent config" laptop (RTX 3050 6 GB / 16 GB RAM) reach ~100 tok/s and a
usable 1M context through software/physics optimization, rather than by buying
24 GB VRAM / 64 GB RAM? This document records what is **measured** in that direction.

## The real bottleneck was not memory bandwidth — it was kernel overhead
The stock bit-plane GEMV (`engine/kernels/lod_bitplane_gemv.cu`) achieves only
**15.71 GB/s (2-bit)** and **28.83 GB/s (4-bit)** on sm_86 — 11–20% of the RTX
3050's 144 GB/s GDDR6 peak. Its 5 MB working set is partly L2-resident, so this
is an **instruction/overhead-bound** kernel, not a DRAM wall. Three software
defects caused it:

1. A runtime `use_lod1` branch inside the fully-unrolled 16-weight inner loop.
2. `scales[meta]` / `zero_points[meta]` reloaded for every one of 16 weights.
3. A per-weight float dequantization (`z + s*q`) instead of one algebraic
   factorization per word: `sum((z+s*q)*x) = z*sum(x) + s*sum(q*x)`.

## Measured fix
`engine/kernels/lod_bitplane_gemv_opt.cu` applies all three fixes and stages the
activation vector in 16 KB of shared memory:

| Kernel | 2-bit | 4-bit | % of 144 GB/s peak |
|---|---|---|---|
| Stock | 15.71 GB/s | 28.83 GB/s | 11% / 20% |
| Optimized (warm) | **76.8 GB/s** | **104.2 GB/s** | 53% / 72% |
| Speedup | 4.9× | 3.6× | — |

Correctness is bit-exact: 0/4096 mismatches, max absolute error 0.0, both modes
(element-wise comparison against the verbatim stock kernel).

## What this means for the 100 tok/s goal
At 2-bit, Qwen4-35B-A3B has ~3B active params = **0.75 GB/token**. The optimized
kernel's 76.8 GB/s gives a **kernel-level roofline of ~102 tok/s** — the GPU's
bandwidth is sufficient in principle. The stock kernel gave only ~21 tok/s at
the same assumption. **The hardware was not the wall; the software was.**

This is a kernel-level result, not end-to-end. A real MoE decode step still needs
expert routing, scattered expert-weight gathers, per-expert kernel launches and
dequant metadata reads. Those are the next software layers to optimize; they are
not measured here.

## The 1M context side
The demonstrated path is persistent NVMe QSA KV checkpoint + diff-only prefill
(`persistent_prefix_latest.json`): 4,226/4,769 tokens cached, prefill 114.35 s →
5.95 s (19.2×). Async top-512 recall cut per-step stall 3.00 → 0.19 ms and lifted
compute utilization 37% → 95%. Cold single-shot 1M prefill remains minutes, and
a true 1M run has not been performed. The strategy is proven at small scale; the
full 1M demonstration is still open.

## Honest status
- Software optimization recovered 4.9× on the core kernel and crossed the
  100 tok/s *kernel roofline* — a real, measured result.
- End-to-end decode is still 12.07 tok/s (RAM-bound llama-server path).
- Goal is **not** fully achieved; this is evidence that it is not blocked by
  silicon, and the remaining work is integration of these kernels into the live
  MoE inference path plus a full 1M-context run.
