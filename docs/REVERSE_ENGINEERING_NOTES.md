# Reverse-engineering notes: MipMoE vs. verified upstream designs

All numbers below are from commands executed on this Lenovo LOQ (i5 / 16 GB DDR5 /
RTX 3050 6 GB) and stored in `benchmarks/results/`. The routing trace is synthetic;
no `llama-server`, CUDA, or model weights were used.

## Source status

| Source | Status | URL |
|---|---|---|
| `ggml-org/llama.cpp` MoE cache / hybrid offload | Verified repo live 2026-12-04; exact flag names must still be checked against the installed build with `probe_llama_server_flags()` | https://github.com/ggml-org/llama.cpp |
| `martianacademy/deimos-stream` | Verified live 2026-12-04 (MIT; disjoint TinyLFU VRAM slots, zero-PCIe CPU miss engine, MTP/n-gram drafting) | https://github.com/martianacademy/deimos-stream |
| `PKU-SEC-Lab/HybriMoE` / arXiv:2504.05897 | Verified live 2026-12-04 (DAC 2025; 1.33x prefill, 1.70x decode) | https://arxiv.org/abs/2504.05897 |
| `IbrahimSiddiqui007/moe-cache` (MIT) | Verified live 2026-12-05: RAM-resident hot-expert cache with direct SSD streaming to defeat OS `mmap` page-cache thrashing; its README makes **no speed claims** for the current release and reports no win on an 8 GB laptop for models that fit RAM | https://github.com/IbrahimSiddiqui007/moe-cache |
| `magnitudedev/magnitude` (Apache 2.0) | Verified live 2026-12-06: Rust inference engine, expert tiers across VRAM/RAM/NVMe, predictive prefetch, per-chip kernel tuning, speculative drafter pairing, KV flexing + shared prefix cache, OpenAI-compatible API; supports NVIDIA Ampere (RTX 3050 sm_86). **Not installed or benchmarked here** | https://github.com/magnitudedev/magnitude |
| MixMoMo / DPA-MoE / PagedMoE / Rimuru / ReSkill papers | **[confirm before citing]** — leads from prior context, not opened in this run | see `docs/PROVEN_REPOS_REVERSE_ENGINEERING.md` |

## Measured baseline (this host)

From `benchmarks/results/trace_replay_latest.json`, 40 layers x 256 experts, top-8,
2000 steps, seeded Zipfian with prose/code phase shifts:

| Policy | 32 slots | 64 slots | 96 slots | 128 slots |
|---|---:|---:|---:|---:|
| LRU hit rate % | 60.81 | 61.08 | 61.08 | 61.08 |
| MRS hit rate % | 60.82 | 61.08 | 61.08 | 61.08 |
| TinyLFU-sketch hit rate % | 60.70 | 61.08 | 61.08 | 61.08 |

All policies produced 2.415 effective bits/param, 39.64% active-byte saving vs
uniform 4-bit, and 743–751 GB of simulated PCIe bytes avoided by executing cold
misses on the CPU. Above 64 slots/layer the hit rate saturates: with only 8 active
experts per layer, extra capacity buys nothing on this trace.

From `benchmarks/results/roofline_latest.json`: C++ OpenMP STREAM copy ~39–40 GB/s,
NumPy 256 MB copy ~26–29 GB/s, storage ~2.4 GB/s. Native AVX2+FMA GEMV runs at
~0.8–1.1 GB/s (1–3% of STREAM) with scalar/AVX2 speedup around 1.0x — this kernel
is bound by 2-bit byte unpacking, not by FMA throughput.

## Concrete diffs to close next

1. **Deimos-stream: zero-PCIe miss engine.** Our `DynamicLODAllocator` routes cold
   misses to `ram_cpu` but does not yet ship the C++17 AVX2 in-place `cas_mmap`
   miss engine. Next: fuse the AVX2 kernel against an mmap-backed expert shard so
   no weight bytes cross PCIe.
2. **Deimos-stream: TinyLFU admission quality.** Our sketch is a single decaying
   frequency counter plus recency; upstream uses a disjoint TinyLFU cache with
   EMA-decayed heat profiles persisted across sessions. Next: persist
   `.mipmoe_heat` and compare hit rate on a recorded (not synthetic) OpenCode trace.
3. **HybriMoE: impact-driven 3-layer lookahead.** Our allocator is reactive per
   layer. Next: add cross-layer gate lookahead (L+1/L+2) and measure whether the
   saturated 61% hit rate improves.
4. **llama.cpp: real VRAM cache telemetry.** `benchmarks/moe_cache_sweep.py` now
   parses `llama_moe_cache:` at `-lv 4` and flags configs slower than uncached or
   likely to spill into Windows Shared GPU Memory — but it has NOT been run live
   because `llama-server` is absent. This is the first gate after authorization.
5. **CUDA bit-plane kernel.** Source is aligned to `group_size=128` with 32-bit
   coalesced loads, but `nvcc` is absent; no speed or overlap claim is made.

## Honesty boundary

The 60.70–61.08% hit rates are **simulation outputs**, not llama.cpp cache hit
rates. No model output parity, KLD, or sustained tok/s has been measured here.

## Live Failure Analysis (Phase 8, measured 2026-12-05)

Source: `benchmarks/results/diagnose_bottleneck_latest.json` � six live runs of
local `llama-server` b13002 with the local 11.06 GiB `UD-IQ2_XXS` GGUF, 528-token
prompt, 128-token decode, 250 ms sampling. No downloads were used.

| Config | Prefill tok/s | Decode tok/s | Offload | Cache hit | Prefill disk MB/s peak | Decode disk MB/s peak | Min RAM (GB) | GPU util prefill/decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a baseline uncached | 7.96 | 6.83 | 42/42 | � | 292.06 | 170.20 | 0.21 | 100 / 100 |
| b cache 1024 / cpu-share 0.95 | 7.83 | 5.59 | 42/42 | 45.72% | 192.63 | 118.21 | 0.16 | 100 / 54 |
| c GGML_CUDA_DISABLE_GRAPHS=1 | 10.54 | 6.64 | 42/42 | � | 229.02 | 130.74 | 0.22 | 100 / 53 |
| d `-b 2048 -ub 1024` | 10.22 | **11.21** | 42/42 | � | 515.18 | 149.58 | 0.29 | 100 / 60 |
| e `-ngl 99` | 5.47 | 6.68 | 42/42 | � | 158.66 | 78.80 | 0.15 | 100 / 0 |
| e `-ngl 0` | 6.52 | 3.16 | 0/42 | � | 262.84 | 66.30 | 0.10 | 94 / 0 |

### Which hypothesis won?

- **(a) Disk page-cache thrashing � CONFIRMED, dominant.** Free RAM before load
  was 7.20 GB; during prefill/decode it fell to 0.10�0.35 GB in every arm, while
  disk reads ran at 66�515 MB/s. An 11.06 GiB model on 15.71 GB RAM leaves almost
  no file cache; Windows repeatedly faults model pages back in. This is the
  prefill wall. `IbrahimSiddiqui007/moe-cache` targets exactly this with
  RAM-resident hot experts plus direct SSD streaming instead of OS mmap.
- **(b) Missing `-ngl` GPU offload � REJECTED.** Baseline already offloaded
  42/42 layers; `-ngl 0` dropped decode from 6.83 to 3.16 tok/s and GPU util to
  0%, proving trunk/attention layers were on the GPU.
- **(c) CUDA graph regression � PARTIAL.** Disabling graphs raised prefill from
  7.96 to 10.54 tok/s (+32%) but slightly lowered decode (6.83 -> 6.64). Kept
  graphs enabled by default; documented as an optional prefill-only switch.
- **(d) PCIe / CPU-miss stalls � CONFIRMED as a loss, not a win.** The cached arm
  reached 45.72% hit rate with 21,313 misses computed on CPU, yet decode fell
  from 6.83 to 5.59 tok/s (-18%) and GPU util from 100% to 54%. Cache uploads +
  CPU miss path cost more than the hits saved on this 6 GB laptop.
- **Measured winner:** larger physical micro-batch (`-ub 1024`) � decode
  6.83 -> 11.21 tok/s (+64%), prefill 7.96 -> 10.22 tok/s (+28%). Applied to
  `scripts/launch.py` interactive mode. The higher disk peak (515 MB/s) did not
  hurt: batching amortizes per-token overhead faster than the extra IO costs.

No number in this section comes from a paper or a previous log; all are from the
six runs above.
