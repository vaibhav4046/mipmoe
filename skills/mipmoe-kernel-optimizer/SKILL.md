---
name: mipmoe-kernel-optimizer
version: 3.0.0
description: Optimize group-wise bit-plane CUDA sm_86+ and CPU AVX2/FMA GEMV kernels against a measured roofline.
---

# MipMoE Kernel Optimization Rules (Phase 1–2 rules)

- **Canonical layout.** `scales` / `zero_points` are `[M, num_groups]` with `group_size=128`; LOD-0 and LOD-1 are packed 4 codes per uint8 byte. Never regress to per-row metadata.
- **Parity first.** `cpu_avx2_lod_bench --verify` (scalar vs AVX2+FMA) and `--parity <fixture>` (vs Python `bitplane_gemv`) must both report max_abs_err < 1e-4 before any speed number is trusted.
- **Coalesced loads.** CUDA uses 32-bit `uint32_t` loads (16 two-bit codes/word) and `__shfl_down_sync` warp reduction; CPU decodes in registers with OpenMP row parallelism.
- **No materialization.** Never write dequantized FP16 weights back to VRAM or RAM.
- **Measure the real pipe.** Use `--stream` (>=256 MB, OpenMP) for the host roofline; report achieved % of that number. Python `np.copyto` and C++ STREAM are reported separately, never averaged.
- **Windows headroom.** Keep VRAM below `total - 1536 MiB` on 6–8 GB WDDM GPUs.

## Evolved Failure Patches
- [v3.0.0] Baseline: MSVC OpenMP requires signed loop indices; MRS cache admission must handle first-time (not-yet-resident) experts.
