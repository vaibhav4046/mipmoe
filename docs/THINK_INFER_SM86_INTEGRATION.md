# think-infer sm_86 integration & kernel comparison (2026-12-12)

## Source state
`think-infer` (MIT, `y442108983-png/think-infer`) was shallow-cloned into WSL2
`Ubuntu-24.04` at `/root/think-infer`. Its engine is the Strata lineage already
partly inspected in `tools/strata`. Hot paths verified by reading source:

- `engine/src/core/verify.cpp:157-218` — `STRATA_ROUTE_RESIDENT=<margin logits>`
  and `STRATA_ROUTE_RESIDENT_RANKS=lo-hi` (**default ranks 6–9**, margin 0 = off).
  Residency-biased routing applies after the router; per-GPU 8-word counters
  report tail non-resident swaps. This is the same idea as our gate-margin
  router prototype, with a different rank window (ours: 5–8).
- `engine/src/core/verify.cpp:83,2226-2319,2873-2878` — `native_mmvq()` and
  `native_mmvq_il()` are the native quantized GEMV kernels used for experts and
  projections. `STRATA_MMVQ_IL=0` disables the interleaved activation copy.
- `engine/src/qwen35/q36_engine.cu:1278,1429` — VRAM resident expert slots and
  `native_mmvq_supported()` gating.
- `engine/src/core/load_main.cpp:103` — documents per-token expert stream
  E = 663.6 MB and hit-rate h.

## Our kernel vs upstream hot path
| Item | MipMoE measured | think-infer upstream | Delta |
|---|---|---|---|
| 2-bit GEMV | 76.8 GB/s (bit-exact) | `native_mmvq` (not benchmarked here) | cannot claim superiority without a same-host A/B |
| 4-bit GEMV | 104.2 GB/s (bit-exact) | `native_mmvq_il` | upstream has interleaved activation path we lack |
| Residency routing | gate-margin prototype, ranks 5–8 | `STRATA_ROUTE_RESIDENT`, ranks 6–9, off by default | upstream is configurable and already merged |
| Expert miss | T-MAC LUT 0.89 GB/s, NOT adopted | host-body doorbell / non-resident experts | upstream is more complete |
| KV 1M | QSA-MMU 350 MiB pinned, Python prototype | `qsa_block_topk_long` / long-context QSA select | upstream has CUDA long-context kernels |

## Honest conclusion
No PR/patch is justified from our side yet: `native_mmvq` was NOT benchmarked on
this host, so the 76.8/104.2 GB/s numbers cannot be compared numerically. The
correct next step is a same-day A/B on sm_86 with identical weights and meters,
not a claim. The concrete upstream hook that overlaps our work is
`STRATA_ROUTE_RESIDENT` (ranks 6–9); our prototype's 5–8 window should be
re-tested through that flag before proposing any change.

## Blockers to the live arm
- Active `%UserProfile%\.wslconfig` caps WSL2 at 3 GB / 4 cores; recommended
  12 GB / 12 cores is in `configs/wslconfig.recommended` and was NOT applied.
  A 21.79 GiB GGUF cannot load under a 3 GB cap.
- Default distro `OmniRushBox` has a broken disk path; use `Ubuntu-24.04`.
- Build with `-j4` crashed the 3 GB VM; single-threaded retry in progress.
- No draft acceptance or GPU-resident slot count is exposed by our harness yet;
  `bench_think_infer_live.py` records `None` rather than inventing values.
