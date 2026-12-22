# Architecture study: Strata 0.2.37, Magnitude 0.3.47, vLLM main, against MipMoE

Read-only source study, 2026-12-21. Nothing was run, built or loaded; no upstream code is reproduced. `[V]` = vendor claim, not reproduced here.
`ESTIMATE` = arithmetic on cited inputs, not a measurement. `[M: path]` = measured on this host.
Companion documents: `docs/REA_SYNTHESIS.md` (earlier audits, not repeated), `docs/BREAKTHROUGH_RADAR.md`.

## 0. What was read, versions, licences

| Tree | Version actually found | Licence (file read) | Code reuse |
|---|---|---|---|
| `tools/strata` | git checkout `5e99cab09`, engine 0.1.88, app 0.2.36 (the radar's "0.2.28" is wrong: `git log` shows the 0.1.88 bump on 2026-12-20) | MIT, `tools/strata/LICENSE:1-3` | Allowed with notice. None copied. |
| `tools/strata_0.2.37` | release binaries only: installer (sha256 matches `SHA256SUMS.txt`, checked), `strata-q4-lite-0.1.89` CUDA13 tarball, `latest.json`. `BUILD.json`: engine 0.1.89, commit `eeafb7efee3c`, archs 75/86/89/120, `verify_max_t` 128, `kqp_fix` 1. No source. No exe was run or disassembled. | Source repo MIT. The tarball also bundles NVIDIA CUDA runtime DLLs (`licenses/nvidia-cuda-runtime.txt`): not reusable. | Binary: not reusable. |
| Strata source for 0.1.89 | Not on disk. Read through the GitHub compare API `5e99cab09...v0.2.37` (7 commits, 300 files, patch text returned for 211; the large `.cpp/.cu` bodies come back without a patch).  | MIT | Ideas only here. |
| `tools/magnitude_0.3.47` | git `174521b` "Version Packages (#763)", CLI/launcher 0.3.47 (`packages/launcher/package.json:4`) | Apache-2.0, `package.json:4` and `LICENSE` | Allowed with NOTICE. None copied. |
| `tools/vllm_src` | git `0122acd15`, 2026-12-21 | Apache-2.0, `LICENSE` | Same. None copied. |

Magnitude and vLLM were read by two delegated read-only passes; I re-opened `vllm/model_executor/offloader/prefetch.py:557-562`,
`vllm/v1/hisparse/runtime.py:155-168`, `inference/seismic/topology/src/aperture.rs:30-45` and `domain/mod.rs:1082-1083`.
Other citations are marked "(delegated)".

## 1. Strata and PolyStrata

### 1.1 What the 0.1.88 to 0.1.89 diff contains

The 7 commits: a Qwen4-35B-A3B engine overhaul (universal spill, flagship kernels), the 0.2.37 bump, a `__dp4a`
guard, cross-OS build fixes with BF16 `blk.40` MTP quantization, an AMD WDDM prefill fix, and CPU vision by default on
NVIDIA cards under 23 GB. Memory-relevant additions are new header-only policy files under `engine/include/strata/`
(`kv_auto_spill.hpp` 380 lines, `cpu_moe_pool.hpp` 145, `async_promo.hpp` 137, `pp_pool_tracker.hpp` 147,
`ckpt_cow.hpp` 106, `swarm_mtp.hpp` 240, `pf_alias.hpp` 198, `mtp_slim.hpp` 184, `batch_window_planner.hpp` 258).
Line numbers below are lines of the v0.2.37 file.

### 1.2 Mechanisms, with evidence

| Topic | What Strata does (own words) | Evidence |
|---|---|---|
| `.strata` format | A "pack" is either raw bytes or a small text map: ordered source files, then segments of `(dst offset, length, src, src offset, conversion)` with conversions copy / q8_0 to bf16 / f32 to bf16 / bf16 to f16. A model can run from the files as downloaded, without a second copy on disk. Compact/Balanced/Ultra tiers: dense half converted once at install, routed experts run in place from the file, those that do not fit the card stay in host RAM and run on a CPU pool. | `engine/include/strata/artifact/pack_file.hpp:1-12`; `tools/strata/docs/QWEN4_35B.md:13` |
| Per-layer heterogeneous placement | The release notes say the 12 GB WDDM unlock makes `Q4sExpertSource::pin_tier()` page-lock heterogeneous per-layer `.strata` caches (100% DMA against 0% before) [V]. The body of `pin_tier()` and of `strata_reader.cpp` is not in the compare patch, so I could not read what changed. | release notes v0.2.37 "12 GB Windows WDDM Unlock" [V]; `engine/src/artifact/strata_reader.cpp` listed as modified, no patch |
| Pin ceiling on Windows | Pin-by-need registers the profile's non-resident experts by rank up to a cap. Default Windows cap 29 GiB; `auto` derives it from a probe and falls back to 29 GiB when the probe returns 0. The engine keeps 640 MiB then 160 MiB of page-lockable memory free while pinning. | `core/pin_by_need_cap.hpp:10,61-79`; `docs/DETAILS.md` patch, "STRATA_PIN_RESERVE_MIB" paragraph |
| KV spill ceiling | The safe host-pinned KV budget is the minimum of: available RAM minus (expert arena + OS reserve), where the OS reserve is 4 GiB on hosts up to 34 GiB RAM and 6 GiB above; the Windows commit headroom minus the reserve; the DXGI non-local budget minus current usage minus 3 GiB; or about half of physical RAM minus headroom when DXGI is unknown. If the expert arena does not fit in RAM anyway, a 4 GiB bounce floor applies and KV gets at most 40% of the non-OS remainder. | `program/kv_auto_spill.hpp:63-117` |
| KV window choice | Candidate resident windows 64K, 32K, 16K, 8K and the minimum. Pass 1 picks the largest window that lets every expert stay VRAM-resident. Pass 2 picks the largest window within 192 (solo) or 256 (batch) expert slots of the best recoverable count. It refuses when host RAM cannot hold even the startup KV copy. A floor of `min(experts/4, 2048)` hot slots is never starved. | `kv_auto_spill.hpp:232-237,244-246,287-326,327-373,281-285` |
| CPU-miss MoE | When fewer than 99% of expert pairs are VRAM-resident, misses are split between CPU workers (computed in place from host RAM) and PCIe DMA, with an online self-calibrated share. Below a 20 GB/s measured host link it always favours the CPU. Fully resident: zero threads, zero overhead. | `core/cpu_moe_pool.hpp:2-14,45-52`; vendor: 40.6 to 198.8 tok/s at 25-40% spill on a 96 GB card [V] |
| Hot-expert promotion | Candidates ranked by decayed heat per byte, admitted only if they beat the victim by a 1.25 margin and a minimum heat of 2.0, with a 2-round cooldown after promotion, copied in small per-round budgets on a side stream and landed by event query (no compute stall). Prefill routing counts seed the heat table at weight 0.5 so turn 1 starts warm. | `core/async_promo.hpp:34-41,3-23`; "+18% to 33% turn-1 decode" [V] |
| Prefill memory | Prefill borrows tail slots of the expert cache for its workspace and staging ring. A tracker records every byte range written. On restore, slots whose range was never written are returned with zero PCIe copies. Double-buffered layer-major read-ahead and staging-slot tracking cover chunk switch, cancel and error. | `prefill/pp_pool_tracker.hpp:3-13,27`; 2.05x at 32K on a spilled RX 7900 XT [V] |
| Prefill aliasing | Opt-in aliasing of dead prefill buffers: about 768 MiB less GDN scratch at T=32K, 208 MiB less QSA scratch. | `core/pf_alias.hpp:3-25` |
| MTP/swarm memory | MTP draft state slimmed (dead indexer rows dropped, shared scratch across slots), direct D2D admission of slot MTP K/V, a shared prefix arena with cross-slot prefix attention that reads shared pages once. All default off. | `core/mtp_slim.hpp:3-14`; `core/swarm_mtp.hpp:3-10` |
| Checkpoints | Two budgets bound a conversation checkpoint chain: a count and a byte budget; copy-on-write sharing of checkpoint payloads removes per-slot deep copies (about 118 MiB x 5-6 per slot, about 20.8 GiB of memcpy at B=32) [V]. Off by default. | `program/checkpoint_budget.hpp:2-18`; `core/ckpt_cow.hpp:3-11` |
| Usage profile | A static 40 x 256 ranking ships with the pack; `make_profile.py` builds one from a routing dump; the cache's learned profile can be saved and reloaded across restarts (opt-in). `--resident-budget-gib N` copies the N GiB hottest non-VRAM experts into RAM and reads the rest from files, leaving 4 GiB headroom. | `tools/strata/docs/QWEN4_35B.md:76`; `tools/strata/docs/DETAILS.md:85-86,268,444-447` |
| PLE | FIFO replaced by an 8-way packed LRU with software prefetch and parallel direct-I/O decoding [V, release notes]. `pin_cache_complement()` now pins the whole host RAM complement even with 0 VRAM expert slots (the 4 GB laptop cliff, #10531) [V]. | release notes v0.2.37 |
| Mapped pages | Releases file-mapped pages of copied-out ranges from the working set. Strata's own doc says it does not reduce committed memory or SSD reads. | `core/mapped_pages.hpp` header comment; `docs/DETAILS.md:291-293` |
| Spec decoding | DFlash 2 drafter and a suffix drafter are default; verification width planned by `verify_max_t` (128 in `BUILD.json`); all modes claimed bit-exact against plain decoding [V]. `batch_window_planner.hpp` is an opt-in planner for T=17..32 fused verify. | release notes [V]; `program/batch_window_planner.hpp:1-32` |

Not visible in the compare: MTP acceptance logic, the WDDM `pin_tier()` change and the swarm scheduler (all in large
`.cpp/.cu` files). A body-level diff needs a shallow clone of the tag, which `tools/` read-only status prevented.

## 2. Magnitude 0.3.47

### 2.1 What is engine and what is agent

The engine is not llama.cpp. It is an in-house Rust stack ("Seismic"): a kernel language, compiler and runtime that
emit CUDA (compiled at runtime with NVRTC), Vulkan, Metal and CPU code. About 1.5M of 1.75M source lines are Rust
(1,597 `.rs` files, `inference/`). The `ggml` crate is only tensor-type geometry (`inference/ggml/src/lib.rs:1-5`).
The TypeScript parts (`cli/` 91 files, `packages/` 992 files including the 52-file agent, `web/`, `desktop/`)
do not move weights, experts or KV. (delegated; file counts from the pass)

### 2.2 Bank, HostTier, HostOverflow

- Expert bank: device-resident per-expert records in a slab pool, allocated at the floor (one decode step's routed
  experts per layer) and grown after load; a bank that already holds everything never resizes.
  (`inference/engine/executor/src/experts/bank/mod.rs`, `resize.rs`, delegated)
- HostTier: pinned host RAM holding experts already converted to the bank's resident form, with its own storage
  thread, ceiling = every expert, and bound 0 when the device bank is whole. Registered with `DEVICEMAP` and without
  `PORTABLE`. Growth waits for a 500 ms idle gap because registration holds a context lock that stalls decode.
  (`experts/host_records.rs`, `resize.rs`, `cuda/src/registered.rs`, delegated)
- HostOverflow: a third, pageable tier for converted experts when the driver's pinned aperture (WDDM non-local, about
  half of RAM) is full; restore about 35 us [V]; it yields before the pinned tier does. (`experts/overflow.rs`, delegated)
- The three tiers are disjoint in steady state. One forward-looking ranking decides every residency move: expected uses
  inside a measured turnover, admit only if the newcomer displaces an expert with fewer expected uses. (`experts/reuse.rs`,
  `watcher/prefetch.rs`, delegated)
- Bank size is recomputed at every memory reading from what is left after committed claims, by binary search over a
  step-function charge, with one pool block of hysteresis (`bank/derived.rs:1-14`, delegated).

### 2.3 WDDM sensing (this is the part most relevant to a 6 GB card)

- Live `IDXGIAdapter3::QueryVideoMemoryInfo` for both local and non-local groups, adapter matched by LUID
  (`seismic/discovery/src/adapters.rs`, delegated).
- On CUDA the free figure is the minimum of `cuMemGetInfo` and NVML free, because VidMm lowers an idle process's budget
  lazily (`seismic/backends/cuda/src/executor.rs`, delegated). The query itself can fail with an out-of-memory error
  under pressure; it then falls back to NVML or DXGI and defers growth.
- VRAM cache reserve on WDDM: `min(1 GiB, budget/4)`. Pinned-host reserve below the non-local budget:
  `clamp(budget/16, 256 MiB, 1 GiB)`; the doc comment tabulates 8 GiB shared as 512 MiB reserved, 7.5 GiB usable
  (`inference/seismic/topology/src/aperture.rs:30-45`, read). DXGI usage lags a fresh registration, so usage is
  floored at the bytes this process registered.
- Windows commit: every `cuMemAlloc` consumes commit one to one under WDDM, so growth is also bounded by commit headroom
  including expandable pagefile capacity (changelog 0.3.28 [V]).
- Growth refusal latch: when the allocator refuses growth, regrowth is suppressed until non-bank memory falls by a block,
  the budget rises, or a backoff of 4, 8, 16 s elapses (`inference/engine/executor/src/domain/mod.rs:1078-1170`;
  constants at lines 1082-1083 read). Reads run every 50 ms to 1 s, at most 250 ms apart in steady decode, plus a live
  query before every growth slot (`scheduler/src/owner.rs`, delegated).
- Windows timer: sub-millisecond condvar waits were quantised to 15.6 ms; the fix blocks on the semaphore and requests
  `timeBeginPeriod(1)`, quoted as about 10x streamed decode (`packages/launcher/CHANGELOG.md:640`, delegated) [V].
- HostTier starvation (#413, #418) was fixed in 0.3.25, before the 0.3.27 baseline; its diff is not in the shallow
  checkout, so the mapping to current code is inference.

### 2.4 Prefetch, prefill, speculation

- Interest ledger: every producer (exact route, MTP front rows, lookahead router) publishes expert interests with a
  source-calibrated precision; reads are ordered soonest-wanted then likeliest; a read is cancelled when the exact route
  passes it. "Front rows" use the MTP guess chain only to prefetch; they are never accepted
  (`experts/interest.rs`, `inference/docs/engine/generation.md:44-95`, delegated).
- Prefill is a group-wise wavefront: each cold expert is read once per prompt group through a conveyor of lent
  records, then seeds the bank (`experts/conveyor.rs`, delegated).
- Uncached overlapped reads on Windows (`NO_BUFFERING | OVERLAPPED | RANDOM_ACCESS`) so model bytes never enter the file
  cache (`seismic/io/src/disk/platform.rs`, delegated).
- No KV spill to host or disk exists in the tree; prefixes are evicted by value and recovered by replaying tokens.
  MipMoE's host KV tier is ahead of this.

## 3. vLLM main

- Qwen4-35B-A3B exists in vLLM (`vllm/model_executor/models/registry.py:672-674`, delegated), targeting datacenter
  GPUs and AMX CPUs. Nothing targets sm_86 or 6 GB; Windows is unsupported natively
  (`docs/getting_started/installation/gpu.md:31`).
- Weight offload is layer-granular only: a ring of static GPU slots refilled from pinned host memory on one copy
  stream with per-layer events, and a hard assert that the host source is pinned because an unpinned async copy
  silently synchronises the stream (`vllm/model_executor/offloader/prefetch.py:529-569`, assert at 557-562, read).
  The UVA path reads host memory over PCIe every forward. There is no per-expert offload and no routing-aware prefetch;
  EPLB rebalances experts across GPUs only (`vllm/distributed/eplb/`).
- KV offload to CPU: chunked copies on per-transfer streams chained in order, a separate lane for urgent loads, LRU or
  ARC eviction, and a `store_threshold` admission filter (a chunk is stored only after it was offered N times)
  (`vllm/v1/kv_offload/cpu/worker.py:408-535`, `cpu/spec.py:296-306`, delegated). A GDN/Mamba group is a one-chunk
  window with checkpoints (`distributed/kv_transfer/kv_connector/v1/offloading/config.py:70-88`, delegated).
- HiSparse (sparse-KV offload, supports Qwen4 QSA): host pages are the source of truth, the GPU keeps a hot buffer of
  `(max verify query length + 1) x top_k` rows, which covers the worst-case union of every verify row's top-k plus one
  top-k of LRU slack (`vllm/v1/hisparse/runtime.py:155-168`, read). This is the closest published match to MipMoE's
  KVQSA work.
- PLE offload: needed rows are read with positional reads into fixed pinned staging buffers; no resident table
  (`docs/features/engram.md:117-150`, delegated).
- Speculative decoding: MTP is mapped for DeepSeek, Qwen3-Next, Qwen3.5 and Qwen4Exp; ngram and suffix drafters need no
  weights. Adaptive verification picks the draft budget that maximises expected accepted tokens per millisecond from a
  startup-profiled cost table, with online acceptance calibration (`vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:531-595`,
  delegated). There is no expert-union term for MoE verify (absence found by grep, inference).
- ReplaySSM for GDN: keep a ring of recent SSM inputs and one checkpoint, replay on rollback instead of storing a state
  per draft token; the docs say 3-7% slower at one request [V] (`vllm/config/cache.py:352-368`, delegated).
- MoE kernels: Marlin is the realistic sm_86 route (`quantization/utils/marlin_utils.py:61`); no tuned config exists for
  any GeForce 30-series card; CPU MoE needs AMX, which the i5-12450HX lacks. Transferable idea only: shrink the tile grid
  to `tokens x top_k` experts at small batch (`fused_moe/fused_moe.py:826-838`).

## 4. Comparison with MipMoE as it stands

| Area | MipMoE today | Source |
|---|---|---|
| Residency | CRF cache with a fixed 128-token half-life; no prefill transient marking, no hysteresis; large-batch hit rate 14.95% against 68.29% overall at 1024 MiB (radar, from the Dec 5 sweep) | `tools/llama_src/src/llama-moe-cache.cpp:51-56`; `benchmarks/results/moe_cache_sweep_latest.json` |
| Windows sensing | Observer only: shared-GPU counter sampled and compared with a baseline; no DXGI budget, no NVML minimum, no commit headroom, no sizing from them | `mipmoe/daemon/probes.py:5,66,203`; `mipmoe/daemon/policy.py:87-89` |
| Host KV tier | Present: 1M single stream 1.57 to 6.4-7.1 tok/s | `CLAUDE.md`; `mipmoe/daemon/profiles.py:46-55` |
| PLE | Row reader and prefetcher exist in the engine runtime; whether the llama-server path uses them was not checked | `engine/runtime/ple_reader.cpp`, `ple_prefetcher.cpp` |
| Spec decoding on this hybrid model | `ngram-mod` is the winning drafter; see 5.1 for what rollback costs | `benchmarks/results/resident_code_edit.json` |
| Batching | llama-server `-np N`; PolyStrata engine 0.1.66 batches natively; Strata 0.1.89 not benchmarked | `benchmarks/results/backend_shootout.json` (`polystrata_swarm`: "engine 0.1.66") |
| Prompt cache | llama-server default `--cache-ram` 8192 MiB, `--ctx-checkpoints` 32 per slot | `tools/llama_src/common/common.h:682-685` |

The PolyStrata numbers in `backend_shootout.json` come from engine 0.1.66 (`polystrata_swarm`), 23 engine versions
before 0.1.89, so they predate every Strata mechanism in section 1.

New host measurements that drive the ranking:

- `benchmarks/results/resident_swarm.json` (REAP96, fails the quality gate): decode aggregate 43.66, 104.81, 136.98
  tok/s at 1, 4, 8 streams; peak RAM used 15.09, 15.29, 15.24 GB; minimum available RAM 0.62, 0.43, 0.48 GB; pagefile
  delta 154.5, 700.1, 1167.9 MiB.
- `benchmarks/results/resident_code_edit.json`: REAP96 plain 44.07, `ngram-mod` 127.3 tok/s decode (one run per task);
  REAP128 `-ncmoe 10` `ngram-mod` 106.99, 3/3 exact, minimum available RAM 0.54 GB; unpruned `-ncmoe 25` `ngram-mod`
  11.27, 3/3 exact, minimum available RAM 0.017 GB, shared GPU growth 794.8 MB.

## 5. Ranked design changes

Ranking follows the coordinator's order: (1) host RAM and pagefile pressure during decode, (2) unpruned or lightly pruned
model behaving as if resident, (3) long-draft verification and recurrent-state rollback, (4) batching across subtasks.
All tests need the GPU, so none was run; `doom-strata-bench` owns the card. Formulas and pass bars are designs, not results.

### 5.1 Strongest evidence (group 3), build first

**Item 3a (build first): give `ngram` drafters snapshot or replay rollback instead of full-state checkpoints.**
- Evidence. In the local llama.cpp fork, the number of recurrent snapshots `n_rs_seq` is requested only for the MTP,
  EAGLE3, DFlash, DSpark, DFlash2 and LiliCorr drafters (`tools/llama_src/common/common.h:427-437`). `ngram-mod` and
  `ngram-simple` get 0, so the sequence-removal type for this hybrid model is "full" and each speculative round saves a
  recurrent-state checkpoint (`tools/llama_src/tools/server/server-context.cpp:4208-4222`; the timing lines around
  4216-4222 are commented out). On partial acceptance the server loads the checkpoint, truncates the draft and sets
  `spec_is_replay`, so the accepted tokens go through another forward pass (`server-context.cpp:5231-5262`, 5278-5281).
  The fork already has a replay mode for `QWEN4EXP` that keeps one state plus the last ubatch's inputs and replays
  them (`tools/llama_src/src/llama-context.cpp:203-207`; `llama-memory-recurrent.cpp:107-113`). It is simply not
  enabled for the drafter that wins on this host.
- Mechanism. Make `need_n_rs_seq()` return `draft.n_max` for the ngram types as well, so partial acceptance rolls back
  by snapshot or replay inside the graph instead of a state copy plus a second forward. Same idea as vLLM ReplaySSM
  (`vllm/config/cache.py:352-368`).
- Files. `tools/llama_src/common/common.h`, possibly `tools/llama_src/tools/server/server-context.cpp`; nothing in
  `mipmoe/` changes except the profile flags.
- ESTIMATE. Per round, saved bytes moved = recurrent state 63.09 MiB (`docs/SESSION_HANDOFF.md`, hardware facts) at 12.9
  GB/s H2D/D2H = about 5.1 ms for the save, the same again for a restore on rejection, plus one extra forward on
  rejection. Gain = (5.1 ms + p_reject x (5.1 ms + t_forward)) / t_round. With the REAP96 plain step of 22.9 ms
  (1/43.66 s) and an assumed t_round of 30 ms and p_reject of 0.5, that is about 5.1 + 0.5 x 28 = 19 ms of 30, an upper
  bound near 2x. It collapses to about 5.1/30 = 17% if the state is not copied through host memory or p_reject is near
  0. Unmeasured inputs: p_reject, whether the partial-only save goes through host memory, t_round.
- Risk. Replay correctness for `ngram` verify widths larger than `n_rs_seq`, extra VRAM for snapshot rows
  (`n_rows = mem_size x (1 + n_rs_seq)` without replay, one row with replay, `llama-memory-recurrent.cpp:113`).
- Test (falsifiable). Step 1, no code change: enable the commented timing at `server-context.cpp:4216-4222` and count
  "restore checkpoint" trace lines over the 8 code-edit tasks to get p_reject and checkpoint ms. If checkpoint ms per
  round is under 1 ms, the lever is dead. Step 2: build with the change. Pass bar: `decode_tok_s_median` at least +10%
  over the same-model `ngram-mod` baseline (REAP96 127.3 [M: resident_code_edit.json], 3-run medians, 8 tasks), exact
  matches not lower, VRAM peak within +150 MiB.

### 5.2 Group 1: host RAM and pagefile pressure

**Item 1a: Windows memory governor that sizes the run, not just observes it (Magnitude, Strata).**
- Evidence. The unpruned run ended with 0.017 GB available and the REAP96 swarm drove pagefile delta from 154.5 to
  1167.9 MiB as streams went from 1 to 8 [M]. MipMoE's daemon samples the shared-GPU counter after the fact
  (`mipmoe/daemon/probes.py:66`).
- Mechanism. Before launch and on a slow timer, compute a host budget from live numbers: pinned cap = non-local budget
  minus `clamp(budget/16, 256 MiB, 1 GiB)` (`aperture.rs:30-45`); OS reserve 4 GiB for RAM up to 34 GiB
  (`kv_auto_spill.hpp:66-68`); commit headroom including expandable pagefile; VRAM reserve `min(1 GiB, budget/4)`
  with `min(cuMemGetInfo, NVML free)`. Use the result to choose `-np`, context per stream, `-ncmoe` and `--cache-ram`,
  and refuse a launch whose predicted headroom is under a floor. Re-read before each admission, latch refusals with
  backoff (`domain/mod.rs:1078-1170`).
- Files. New `mipmoe/daemon/budget.py`; consumers `mipmoe/daemon/preflight.py`, `profiles.py`, `policy.py`, swarm
  scheduler.
- ESTIMATE. Pinned cap on 15.71 GiB RAM is about 15.71/2 minus 0.49 = 7.4 GiB if the non-local budget is half of RAM
  (Strata assumes that when DXGI is unavailable, `kv_auto_spill.hpp:101-105`; Magnitude's table uses the same ratio);
  the 9.3 GiB expert set therefore cannot be fully pinned, which the budget must encode. Effect on tok/s is not
  estimated; the claim is stability: no run below 1 GiB available.
- Risk. Magnitude's constants were tuned on 8-16 GB cards; make every constant a measured knob.
- Test. Re-run `bench_resident_swarm.py` at 8 streams with the governor choosing `-np`. Pass bar: minimum available RAM
  at least 1.0 GiB, pagefile delta at most 300 MiB, aggregate at least 116 tok/s (0.85 x 136.98 [M]); otherwise the
  governor over-restricts and the constants are wrong.

**Item 1b: cap the host prompt cache and per-slot checkpoints from the same budget (vLLM store threshold, Strata
checkpoint budgets).**
- Evidence. llama-server defaults to an 8192 MiB host prompt cache and 32 checkpoints per slot
  (`tools/llama_src/common/common.h:682-685`) on a 15.7 GiB machine whose model already leaves about 0.4 to 0.6 GB free
  [M]. The swarm and code-edit benches do not set `--cache-ram`, so that ceiling is untested here.
- Mechanism. Set `--cache-ram` to `clamp(available after model - 2 GiB, 0, 2 GiB)`; admit a prefix to the cache only
  after it was offered twice (`vllm/v1/kv_offload/cpu/spec.py:296-306`); bound the checkpoint chain by bytes, not count
  (`checkpoint_budget.hpp:2-18`).
- Files. `mipmoe/daemon/profiles.py` (launch flags), possibly a small patch in `server-context.cpp`.
- ESTIMATE. Upper bound on RAM reclaimed is the ceiling difference, 8 GiB minus the cap; actual saving depends on
  how many distinct prompts an agent session produces and is unmeasured.
- Test. 30-minute agent trace with default versus capped; record RSS, minimum available RAM, pagefile delta and prompt
  cache hit rate. Pass bar: minimum available RAM up by at least 1 GiB with cache hit rate down by no more than 10
  points; otherwise drop the admission filter and keep the cap.

**Item 1c: measure whether the 10,986.57 MiB PLE table is resident (vLLM engram, Strata PLE LRU).**
- Evidence. PLE is 49% of the tensor bytes (`docs/SESSION_HANDOFF.md`, model facts). MipMoE has a row reader in
  `engine/runtime/ple_reader.cpp`; whether llama-server uses it, or maps the table, was not checked.
- Mechanism. If pages of the table stay in the working set, read rows with positional reads into fixed staging
  (`engram.md:117-150`) and let a small LRU be the only residency.
- ESTIMATE. None; the quantity is unknown. If private + mapped resident bytes of the PLE tensor after 128 decoded tokens
  are under 0.5 GiB, the lever is dead.
- Test. Sample working set per memory region (psutil full info or VMMap) after a 128-token decode, with and without
  mmap. Pass bar to proceed: more than 1 GiB attributable to PLE pages.

### 5.3 Group 2: make the unpruned model behave as if resident

**Item 2a: profile-guided per-expert placement with CPU execution of the misses (Strata `CpuMoeMissPool`).**
- Evidence. Per-layer `-ncmoe` moves all 256 experts of a layer to the CPU; REAP prunes by usage and fails the quality
  gate (`resident_swarm.json`: PPL +23.29%). Strata's policy runs misses on CPU workers concurrently with VRAM hits
  and always prefers that below a 20 GB/s host link, which is this host (12.9 GB/s) (`cpu_moe_pool.hpp:45-52`). MipMoE
  already has an AVX2 expert kernel at 26.18 GB/s (`CLAUDE.md`, `engine/kernels/repack_vnni`).
- Mechanism. Rank experts per layer from a routing trace, keep the top k per layer in VRAM, compute the rest on the
  CPU in place from the repacked copy, and learn the ranking online and save it across restarts
  (`tools/strata/docs/DETAILS.md:444-447`). Not CASE skipping: every routed expert is still computed.
- Files. A ggml op split in `tools/llama_src` (mul_mat_id by expert subset), `engine/kernels/repack_vnni`, a routing-trace
  tool in `benchmarks/`.
- ESTIMATE. Expert bytes per token are about 0.29 GB (derived: 2.07 GB active per token minus 1.78 GB dense,
  `docs/SESSION_HANDOFF.md`). CPU service time = 0.29 GB x (1 - C) / 26.18 GB/s, where C is the fraction of routed
  activations covered by the VRAM-resident experts. C = 0.9 gives about 1.1 ms per token, C = 0.8 about 2.2 ms, against
  a 22.9 ms REAP96 plain step. The shared-RAM ceiling (31.57 GB/s) bounds any PCIe-plus-CPU split to about +20% over
  CPU alone (31.57 / 26.18).
- Risk. High: a custom op, two kernels per layer, in-graph sync; C may be low out of profile.
- Test. Step 1 (no engine work): from routing traces of 8 code tasks, fit the ranking on 4 and report C(k) on the other
  4 for k = 64, 96, 128 of 256. Pass bar to continue: C(128) at least 0.90 on the held-out tasks. Step 2: end-to-end
  decode at least 0.8 x the REAP128 figure under identical flags (REAP128 used `-ncmoe 10`, so match that), exact 3/3.

**Item 2b: prefill-seeded heat, a hysteresis admit rule and prefill transient marking in the CRF cache (Strata
`async_promo`, ps5 patch already in the radar).**
- Evidence. Hit rate is 14.95% for large batches against 68.29% overall, so prefill pollutes the cache
  (`moe_cache_sweep_latest.json`, radar entry 2). The local cache has a fixed half-life of 128
  (`llama-moe-cache.cpp:51-56`). Strata's rule set is in `async_promo.hpp:34-41`.
- Mechanism. Admit a candidate only when its heat density exceeds the victim's by 1.25, protect a just-promoted slot for
  2 rounds, seed decode heat from a decayed summary of prefill routes at weight 0.5, mark prefill-filled slots as
  recycle-first.
- Files. `tools/llama_src/src/llama-moe-cache.cpp`.
- ESTIMATE. Strata reports +18% to 33% turn-1 decode [V] on a different stack; no ESTIMATE for this host is defensible
  until the pollution cost is measured. The sweep that showed it also showed the uncached baseline ahead of every cached
  row (radar), so the policy must beat that baseline first.
- Test. Replay a recorded routing trace through the policy offline (CPU only). Pass bar: decode-phase hit rate +5
  points over CRF-128 on turn 1 of a 4K prompt, then at least +3% decode tok/s end to end.

### 5.4 Group 3: draft width and rollback cost

**Item 3b: choose draft length from a cost curve that includes expert bytes (vLLM adaptive verification, Magnitude
cost model).**
- Evidence. vLLM maximises expected accepted tokens per millisecond from profiled draft and verify costs
  (`adaptive_verification.py:531-595`); it has no expert-union term. On this host a verified token that routes to a
  non-resident expert adds PCIe or CPU time, which a flat curve hides. The unpruned run (11.27 tok/s) is the case where it
  matters; REAP96 is nearly flat.
- Mechanism. `c_verify(T) = base + bytes(experts of the T-token union not resident) / BW`, fitted from the first
  requests; pick `n_max` per request by argmax of `(1 + sum of top-b acceptance estimates) / (c_draft + c_verify(b))`.
- Files. `tools/llama_src/common/speculative.cpp`, `mipmoe/daemon/profiles.py`.
- ESTIMATE. None without the union size per layer; the measurement in Step 1 gives it.
- Test. Step 1: log routed-expert union size against verify width T on the unpruned model. If the union at T=8 is
  under 1.3x the union at T=1, the lever is dead. Step 2 pass bar: at least +10% decode over the best fixed `n_max` on
  the 8-task set.

### 5.5 Group 4: batching across agent subtasks

**Item 4a: admit streams by marginal gain and RAM headroom (Strata batch planner idea, vLLM chunked-prefill budget).**
- Evidence. Marginal decode gain per added stream is (104.81 - 43.66)/3 = 20.4 tok/s from 1 to 4 streams and
  (136.98 - 104.81)/4 = 8.0 from 4 to 8, while pagefile delta rises 154.5, 700.1, 1167.9 MiB [M: resident_swarm.json].
- Mechanism. Admit stream k+1 only if the last measured marginal gain is above a floor and the governor of item 1a
  reports headroom. Per-stream speed falls from 43.7 to 17.1 tok/s over the same range, which is the latency a
  subtask pays.
- Files. Swarm scheduler under `mipmoe/` (not read here), `mipmoe/daemon/budget.py`.
- ESTIMATE. Not a speed gain; it caps cost per added tok/s.
- Test. 8-subtask agent workload, with and without the rule. Pass bar: total completion time within 10% of the
  unrestricted run with minimum available RAM at least 1 GiB.

### 5.6 Cheap and measurement-first items

**Item 5: Windows timer resolution check (Magnitude 0.3.30 [V]).** The vendor quotes about 10x for a streamed path that
used sub-millisecond waits. A grep of `tools/llama_src/src` and `ggml/src` found no `timeBeginPeriod`. Test: call it
at server start and A/B the unpruned `-ncmoe 25` run (11.27 tok/s). Pass bar: at least +5% decode, else close it.
ESTIMATE: 0 to a few percent; on Windows 11 the setting may be ignored for background processes, to be verified.

**Item 6: decode-time VRAM reclaim from prefill workspace (Strata `pp_pool_tracker`).** Strata lends expert-cache
slots to prefill and returns them untouched without PCIe copies. llama.cpp keeps a compute buffer sized for `-ub` for
the life of the process. `-ub 512` versus 128 is closed for TTFT, but the VRAM left for experts was not recorded.
ESTIMATE: freed slots = (compute buffer at 512 minus at 128, MiB) / about 0.91 MiB per expert (9,312 MiB over
10,240 pairs, `docs/SESSION_HANDOFF.md`). Test: read both "compute buffer size" log lines and the decode tok/s at
equal `-ncmoe`; pass bar: at least +3% decode from the extra VRAM.

## 6. Not recommended, or not transferable

- Mapped-page release (`mapped_pages.hpp`): the vendor's own text says it does not reduce committed memory or reads.
- vLLM per-layer offload ring: layer granularity copies far more bytes than top-8 routing needs; copy only the event
  discipline and the pinned-source assert.
- vLLM MoNE constant substitution (near closed CASE), HostOverflow converted tiers (no conversion to save in GGUF form),
  Strata/vLLM kernels (different formats, datacenter targets), HiSparse hot buffer (KVQSA work, not decode).

## 7. What could not be determined

- Strata's `pin_tier()` change, MTP acceptance and swarm scheduler (no patch bodies); Strata 0.1.89 on this host (not run).
- Checkpoint copy path, p_reject and the PLE resident set: none measured.
- Magnitude's 0.3.25 HostTier starvation diff (shallow checkout) and the Windows non-local budget on this machine (the
  half-of-RAM figure is vendor-stated).
