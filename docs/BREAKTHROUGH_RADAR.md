# Breakthrough radar: open-source work relevant to 30B+ sparse MoE on 4-6 GB VRAM

Compiled 2026-12-21. Every "seen" date below is 2026-12-21 unless stated. Companion to
`docs/REA_SYNTHESIS.md` (mechanism audits) and `docs/PAIN_POINTS_SOLVED.md`.

Target host: RTX 3050 6 GB (163.5 GB/s), i5-12450HX, 15.7 GiB RAM, PCIe H2D 12.9 GB/s, NVMe, Windows 11.

## Rules used

- **Existence** means a URL or `gh api` call was actually fetched in this session. Where a name or a
  detail could not be confirmed it is marked UNVERIFIED and no value is filled in.
- **[V]** = vendor-claimed number, quoted as the source states it, on the hardware the source names.
  It is never a MipMoE number. **[M: path]** = measured on this host.
- Licence is read from the API licence field or the LICENSE file. A repository with no LICENSE file
  is treated as all-rights-reserved: ideas only, no code. Copyleft (GPL) code is never copied into
  MIT MipMoE; only mechanisms are summarised, in this document's own words.
- Closed levers from `CLAUDE.md` are not re-proposed (scalar requant, raw INT4 indexer, exact LM-head
  shortlist, CASE skipping, T-MAC CPU LUT, naive ngram, naive AVX2 bitplane, MoBE-Delta-1Bit, MTP at
  raw 1M, S1 copy-stream overlap, ubatch 512 vs 128, and the rest of that list). Two tickets sit next
  to a closed lever; each says why it differs and gates on a measurement first.

## Table

| # | Item | URL fetched | Exists | Licence | Seen | Relevance to this host |
|---|---|---|---|---|---|---|
| 1 | llama.cpp PR #35007 `--moe-cache-prefetch` (read-ahead of expert tensors during large-batch prefill) | github.com/ggml-org/llama.cpp/pull/35007 | yes, open, opened 2026-12-17 | MIT (llama.cpp) | 12-21 | prefill; precondition needed |
| 2 | `fernandoislas91/ps5-linux-moe-stream` (llama.cpp patch: pread expert stream, LRFU cache changes, shadow-router prefetch, PLE row streaming) | github.com/fernandoislas91/ps5-linux-moe-stream (via `gh api`) | yes, created 2026-12-07, 1 star | **no LICENSE file** (README claims MIT/Apache-2.0; UNVERIFIED) | 12-21 | cache policy + prefetch ideas; names an RTX 3050 6 GB row |
| 3 | Strata 0.2.37 (`Niko1221/Strata`) | releases/tag/v0.2.37 | yes, released 2026-12-21 | MIT | 12-21 | Windows WDDM pinned-DMA fix, prefill readahead; local clone is 0.2.28 |
| 4 | PolyStrata (`simplexai-labs/PolyStrata`) | repo + releases | yes, latest `v0.2.20-poly.16` 2026-12-17, not a GitHub fork | MIT | 12-21 | already measured here; local clone is current |
| 5 | Magnitude (`magnitudedev/magnitude`) | releases + `CHANGELOG.md` raw | yes, CLI 0.3.47 (2026-12-21); local clone is 0.3.27 | Apache-2.0 | 12-21 | WDDM memory sensing, elastic bank, HostTier fixes |
| 6 | Mantissa (`Rccrd12/mantissa`) | releases | yes, latest release v2.0.4 (2026-12-16); local `VERSION` file says 2.1.0 (which is ahead of the latest release; reason UNVERIFIED) | MIT | 12-21 | already measured here |
| 7 | Betelgeuse (`Betelgeuse-AI/Betelgeuse`) | repo + releases | yes, v0.10.1 (2026-12-21) | MIT | 12-21 | needs 12 GiB VRAM; no transfer |
| 8 | DeimosStream (`martianacademy/deimos-stream`) | repo | yes, pushed 2026-11-28, 0 stars | MIT | 12-21 | ideas only; no releases |
| 9 | vLLM KV offloading connector and `vllm preload` | docs.vllm.ai `kv_offloading_usage`, `features/preload.html` | yes | Apache-2.0 | 12-21 | mirrors MipMoE's host KV tier; not a backend for this host |
| 10 | kvqsa / KVmem (`kvmem/kvqsa`) | repo + `docs/KVQSA_REA.md` | yes, initial release 2026-12-21 | **no LICENSE file** (UNVERIFIED) | 12-21 | already audited in `docs/KVQSA_REA.md` |
| 11 | Pack of Pups (Hugging Face `loyalai/pack-of-pups`, GGUF at `dogukanurker/pack-of-pups-ptq1_s-gguf`) | huggingface.co pages | yes; no GitHub repo linked; the card says "ternary" and does not say "1.58-bit" (label UNVERIFIED) | Apache-2.0 (model); runtime patch on a MIT fork | 12-21 | rejected, see notes |
| 12 | llama.cpp PR #25294 stream MoE routed experts from disk (O_DIRECT, wave-partitioned prefill) | pull/25294 | yes, open since 2026-07-04, 34 comments | MIT | 12-21 | prefill idea, large effort |
| 13 | llama.cpp discussion #23324 (RFC: MoE offload with on-demand paging) | discussions/23324 | yes; PoC in a fork, nothing merged | MIT | 12-21 | negative data point on SLRU |
| 14 | llama.cpp PR #31709 release mapped pages from Windows working set | pull/31709 | yes, closed unmerged 2026-12-17 | MIT | 12-21 | Windows RAM accounting; no measured speed effect |
| 15 | BigMoeOnEdge (`Helldez/BigMoeOnEdge`) | repo + `docs/benchmarks.md` | yes, 1,702 stars, pushed 2026-12-20 | Apache-2.0 | 12-21 | planner/auto-tune idea; GTX 1650 row has 62 GB RAM |
| 16 | Ollama 0.40+ launch UX | releases (v0.40.25, 2026-12-19) | yes | MIT | 12-21 | no new mechanism since `REA_SYNTHESIS.md` section 8.3 |
| 17 | Meta-Harness (arXiv:2603.28052) and `stanford-iris-lab/meta-harness` | arxiv.org + `gh api` | yes; repo MIT, last push 2026-12-20 | MIT | 12-21 | already integrated, `docs/META_HARNESS_STUDY.md` |
| 18 | Mixture of Self-Improving Branches (arXiv:2609.37834) | arxiv.org/abs/2609.37834 | yes, submitted 2026-09-29; no code repository found | paper | 12-21 | already studied, `docs/META_HARNESS_STUDY.md` section 5 |
| 19 | OSDI'26 hybrid MoE SLO paper (arXiv:2606.10493) | arxiv.org/html/2606.10493 | yes; no code link or licence stated | paper | 12-21 | 2x RTX 5090 + 1.15 TB RAM; no transfer |
| 20 | Edge0 (`Edge0-AI/Edge0`), flash-moe (`danveloper/flash-moe`) | `gh api` metadata only; mechanism not read | yes; Edge0 Apache-2.0, flash-moe no licence field | mixed | 12-21 | Edge0 ships its own latent-MoE models (not Qwen4); flash-moe is macOS-oriented per search snippet (UNVERIFIED) |

Counts: 20 entries, all 20 exist (verified). Sub-claims left UNVERIFIED: ps5 repo licence, kvqsa
licence, Pack of Pups "1.58-bit" label, Mantissa 2.1.0 versus release 2.0.4, flash-moe platform.
Not reached: no entry was inaccessible, but several GitHub pages were read through `gh api` or a
summarising fetch, not as raw source.

## Per-entry notes

### 1. llama.cpp #35007: `--moe-cache-prefetch`

Mechanism: in a prefill batch, the host reads the other expert tensors of the current layer, and the
same tensor of the next layer, into a host buffer with direct I/O while the GPU computes, instead of
reading each expert tensor while the GPU waits. It reads only experts that are not cached, and only
when the current layer used at least half its experts. The buffer exists only during large batches
(peak host memory 7.32 to 7.86 GiB in the PR's setup). It needs the direct-I/O reader and a single GPU.
Vendor-claimed: Qwen4-35B-A3B UD-Q4_K_M on a 16 GB Mac mini M4, prompt processing 96.6 to 119.2 t/s
at 4k (+23.4%) and 97.7 to 119.3 t/s at 16k (+22.1%), identical outputs; a second reporter got +19.0%
at 4k, +12.3% at 16k, +13.1% at 120k on a 16 GB Mac mini "M6". Tested on Metal only; CUDA untested.
The discussion #34818 reports GPU-busy 12.9 s against 27.5 s of disk wait with an idle GPU.
Licence: MIT; code could be ported, but this repo's rule is to re-derive and attribute.
**Why it may not transfer:** the gain exists because the Mac is SSD-read-bound. On this host the
model file is about 11 GiB in 15.7 GiB RAM, so many reads may come from the page cache, and direct I/O
would bypass that. Whether cold prefill here (41.47 tok/s [M: `benchmarks/results/persistent_prefix_latest.json`])
waits on NVMe, on PCIe, or on compute is not measured. This is also next to the closed lever "S1
copy-stream overlap", which overlapped device copies; #35007 overlaps host SSD reads and is a different
stage, but the same precondition applies.

### 2. ps5-linux-moe-stream

A patch (866,879 bytes, 60+ files, no LICENSE) on llama.cpp commit `d2bceda`, derived by its own
README from "PS5LM" by Nicholas Tindle. It was read statically (diff text, nothing built or run).
Mechanisms found in the diff, summarised:
1. **Parallel `pread` into GPU-mapped memory** (`--moe-stream`, `LLAMA_PREAD_THREADS`). On PS5 the GDDR6
   is unified, so reads land directly in GPU memory. The README's "zero-copy" claim applies to that
   unified-memory APU; on a discrete card with a Vulkan driver the desktop script still names
   `--moe-cache-mib` as VRAM cache and uploads misses, so I do not credit zero-copy for the discrete case.
2. **LRFU cache changes.** The patched file turns the cache's hard-coded decay half-life (128 tokens)
   into a runtime setting (`LLAMA_MOE_CRF_HALF_LIFE`, clamped 8 to 2048, patch default 1024) and adds
   transient marking: slots filled by a prefill batch while the cache is full are recycled before warm
   decode experts (`LLAMA_MOE_PREFILL_PROTECT`). The local `tools/llama_src` (commit `630552e`,
   2026-12-18) has the CRF cache with the fixed 128-token half-life and none of the two additions
   [R: `tools/llama_src/src/llama-moe-cache.cpp`, grep].
3. **Shadow-router speculative prefetch.** The patch declares tensors that hold a predicted router top-K
   for layers il+1 and il+2, computed from layer il's state, plus an online layer-to-layer conditional
   probability predictor and a confidence-gated top-K prefetch during decode only.
4. **PLE row streaming** (`LLAMA_STREAM_ROWS=1`): read only the PLE rows each ubatch needs. MipMoE already
   has this (`engine/runtime/ple_reader.cpp`, `ple_prefetcher.cpp`; benchmark `engram_speed_cache1024.json`).
Vendor-claimed (README table, Linux): RTX 3050 6 GB + Core i5-6500 + 32 GB RAM + Optane, Qwen4-35B-A3B-Heretic
Q4_K_M with 2.4 GiB MoE cache: 3.9 t/s prompt, 9.4 t/s generation; Qwen3.6-35B-A3B Q4_K_M with a 2.5 GiB
cache: 13.5 t/s. The Optane read latency (about 0.40 ms) and 32 GB RAM are not this host. The README gives
no ablation, so the effect of items 2 and 3 alone is UNVERIFIED. Licence: no LICENSE file, so ideas only.
Reviewing it as untrusted input: no scripts were run, the patch was not applied.
Local evidence the prefill-pollution problem exists here: in the Dec 5 sweep at 1024 MiB cache the overall
hit rate was 68.29% but the large-batch hit rate was 14.95%; at 512 MiB 53.75% against 5.09%
[M: `benchmarks/results/moe_cache_sweep_latest.json`]. In that sweep the uncached baseline (4.82 tok/s)
was faster than every cached row, so a policy change alone has to beat a baseline that is already ahead
of the cache; the file is an older, interrupted run.

### 3. Strata 0.2.37

Vendor release notes dated 2026-12-21 (MIT; "340 community pull requests from 178 contributors").
Items relevant here, all vendor-claimed on named hardware:
- "12 GB Windows WDDM Unlock": page-locked DMA on heterogeneous per-layer `.strata` caches, 100% DMA
  against 0% before; RTX 5070 12 GB prefill 223 to 1,431 tok/s (6.41x) and decode 47.2 to 111.5 tok/s (2.36x).
- Auto KV spill with a pinned-host ceiling that respects "Windows WDDM commit ceilings": R9700 C16 at 128K,
  24.2 to 297.3 tok/s (12.30x); 32 GB CUDA C1 at 512K, 3.78x.
- Double-buffered async prefill readahead (2.05x at 32K prompt on a spilled RX 7900 XT) and
  **prefill-warmed expert usage seeding**: "+18%-33%" turn-1 decode.
- Discrete NVIDIA cards under 23 GB default the vision tower to CPU, reclaiming about 1.5 GiB VRAM.
- The fleet includes a 6 GB GTX 1660 Ti; no row for a 6 GB card is quoted in the notes.
The local Strata clone is 0.2.28, so none of this has been read or run here. Two mechanisms transfer as
ideas without Strata: seeding the decode cache's usage statistics from prefill, and keeping the vision
tower off the GPU. Whether MipMoE's llama-server loads an mmproj was not checked (grep of `mipmoe/cli.py`
for `mmproj` or `vision` found nothing).

### 4. PolyStrata, 6. Mantissa, 7. Betelgeuse, 8. DeimosStream

No new mechanism beyond `REA_SYNTHESIS.md` sections 4 to 6. PolyStrata is a separate repository with its
own engine, not a fork of Strata, and its latest release is the local one. Mantissa's local `VERSION`
(2.1.0) and public release (2.0.4) disagree; treat the local build as unreleased. Betelgeuse remains
below this host's VRAM minimum. DeimosStream still has no releases.

### 5. Magnitude 0.3.47

The local clone is 20 releases behind. From the public `CHANGELOG.md` (vendor statements, no numbers
measured here): live DXGI/Vulkan budget tracking kept beside physical VRAM; Windows WDDM CUDA free VRAM
bounded by live NVML with stale-reading refresh; fallback to NVML when `cuMemGetInfo` fails under WDDM
pressure; a fix for a WDDM growth-refusal sawtooth in the elastic expert bank; accounting for WDDM
"Shared GPU Memory" ceilings in the memory budget; and HostTier starvation fixes (issues #413, #418).
MipMoE's watchdog read dedicated memory from `nvidia-smi` and did not see shared GPU memory
(`REA_SYNTHESIS.md` section 11.1, Layer 6), which is the gap these fixes address. Licence Apache-2.0.

### 9. vLLM

The KV offloading connector (`OffloadingConnector`, `cpu_bytes_to_use`, multi-tier variants) is the
datacentre analogue of MipMoE's measured host KV tier (6.024 against 1.598 tok/s at 1M [M]). No ticket.
`vllm preload` keeps post-quantised weights resident in GPU memory across engine restarts through IPC and
now lists a Qwen4Exp PLE table offload option; vendor docs give no timings. The `/features/kv_offload.html`
URL returned 404; the real page is `kv_offloading_usage`.

### 11. Pack of Pups: rejected

Model card: Qwen4-35B-A3B base, weights stored as -1/0/+1, 11.6 GB weights plus a 4.4 GB "Engram" lookup
table that may stay on SSD. The only speed number is on the community GGUF (`ptq1_s`): 17.1 GB file, needs a
patched PrismML llama.cpp fork, "36 to 37.5 tok/s" short chat on an RTX 3060 12 GB with `--n-cpu-moe 11`
(vendor-claimed, measured 2026-12-19), CUDA and AVX2 only, and the author states no benchmark of quality
was run on that file. Reasons to reject: the file is larger than the current IQ2_XXS model, so NVMe and PCIe
traffic per expert goes up on a bandwidth-bound host; the CPU side of ternary is the closed T-MAC LUT and
bitplane territory; the Engram table is the same idea as the existing PLE direct stream. Re-open only if
a ternary GGUF under 12 GB loads in unmodified llama.cpp with a CUDA kernel.

### 12 to 14. llama.cpp streaming PRs

- #25294 (open): O_DIRECT streaming of routed experts and "wave-partitioned prefill", which runs the expert
  GEMMs in W waves so each touched expert is loaded once per ubatch and the ubatch clamp is lifted.
  Vendor-claimed: GLM-5.2 on a 128 GB GB10, prefill 2.28 to 5.65 tok/s at 64 slots (no-waves to waved).
  Not a 6 GB result. Large effort; revisit only if ticket 1 proves prefill is expert-load-bound.
- #23324 (RFC): LRU with a compact slot pool, `pread` sidecar thread, Metal. Reports that an SLRU
  variant showed no improvement over LRU, and an independent Windows/CUDA run on an RTX 4080 16 GB where a
  24 GiB RAM tier on a 32 GB machine collapsed to 0.12 t/s. That second figure is a useful caution for a
  15.7 GiB host: oversized RAM caches lose to the OS.
- #31709 (closed unmerged): `VirtualUnlock` of mapped pages after offload; working set at ready fell from
  22.75 GB to about 0.5 GB with full GPU offload, but a heavy expert-offload test showed no reduction.
  Ideas only; no speed claim.

### 15. BigMoeOnEdge

Apache-2.0 engine on llama.cpp with tiered placement and an `--auto` planner that measures memory,
storage and compute, picks placement and cache sizes, then times the first answer and keeps the faster
setting. Vendor-claimed: GTX 1650 4 GB + 62 GB RAM, Qwen4-35B-A3B 3-bit, 9 to 13 tok/s; an RTX 3060-class
12 GB card 15.5 tok/s on a different model. The 62 GB RAM row does not describe a 16 GB host. The
self-timing idea overlaps MipMoE's per-request router and Meta-Harness; no ticket.

### 17, 18. Meta-Harness and Mixture of Self-Improving Branches

Both exist and are already analysed in `docs/META_HARNESS_STUDY.md`. The MoSIB abstract claims relative
gains over Meta-Harness of 34.8% (Olympiad math), 11.6% (Terminal-Bench 2.0) and 3.8% (SWE-bench Lite);
authors' numbers, no independent replication found, no public code found. No new ticket.

## Ranked tickets

Ranking is expected benefit on this host times confidence, divided by effort. Each success metric is
falsifiable: if the number is not met, the ticket is recorded as a negative result with its artifact.

| Rank | Ticket | Effort | Falsifiable success metric |
|---|---|---|---|
| 1 | **MoE-cache policy A/B: prefill-transient recycling, tunable half-life, prefill-seeded usage** | S to M (about 60 lines in a local llama.cpp build; harness `benchmarks/moe_cache_sweep.py` exists) | Median of 3 runs: large-batch hit rate up by at least 10 points at 1024 MiB and turn-1 decode tok/s after a 4k prompt up by at least 5% against the current build, decode hit rate not lower, output byte-identical at temperature 0. Else record negative. |
| 2 | **Routing-trace predictability gate for speculative expert prefetch** | S (log router top-8 per layer for 2k decoded tokens; offline analysis; llama.cpp PR #28544 `moe-trace` is a reference) | Layer-L top-8 recall from layer L-1 routing history (online conditional-probability predictor) of at least 50% on held-out tokens. Below that, kill the shadow-router build (it would be a large effort). At or above, scope a prefetch build. |
| 3 | **Refresh Strata and Magnitude and rerun the shootout** | S (needs user approval to download or clone; installer is 102 MB) | On this host, median of 3, Strata 0.2.37 single-stream Qwen4 tok/s above 11.85 (best llama.cpp single stream [M: `llama_128k_sustained.json`]) with VRAM at most 6,144 MiB and shared GPU memory growth under 200 MiB; otherwise record the row and the reason in `backend_shootout.json`. |
| 4 | **Live Windows memory sensing in the watchdog (DXGI `QueryVideoMemoryInfo` budget and usage, NVML fallback)** | S to M | In a forced overcommit run, spill into shared GPU memory is flagged within 2 s of crossing 500 MiB, zero false alarms over a 10-minute idle run, and the idle KV shrink hook brings shared GPU memory back under 200 MiB within 10 s. Protects against silent slowness; it is not a throughput claim. |
| 5 | **Prefill expert read-ahead (port the idea of #35007)** | M, and only after the precondition | Precondition: a profile shows the GPU idle waiting on host reads during cold prefill (GPU-busy below 60% of wall time). If met: cold prompt eval median of 3 on the 4,742-token prompt rises from 41.47 tok/s to at least 46 tok/s (+10%) with identical output and decode within 5%. If the precondition fails, close as already covered by the closed lever "S1 copy-stream overlap". |

Not ticketed, with reasons: Pack of Pups (rejected above), vLLM offloading (already shipped locally),
Ollama launch UX (no change since the last audit), BigMoeOnEdge planner (overlaps existing router),
Meta-Harness and MoSIB (already integrated), OSDI'26 hybrid paper (hardware class unrelated).

## Notes for the project owner

- `CLAUDE.md` says `nvcc` is not installed on this host. In this session a bash `which nvcc` resolved to
  `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc` and `nvcc --version` reported
  release 13.5, V13.5.37. Nothing was built. `CLAUDE.md` or the PATH may be stale; if CUDA kernels can be
  built, tickets 1 and 5 need no CUDA code anyway (the MoE-cache policy lives in host C++ in `libllama`;
  grep of `ggml/src` and `ggml/include` for `moe_cache` found no match, which is inference [I], not proof).
- `CLAUDE.md` gives the model as 22,302 MiB of tensors; `REA_SYNTHESIS.md` section 10.1 gives an 11.061 GiB
  model file. They may describe different files; not reconciled here.
