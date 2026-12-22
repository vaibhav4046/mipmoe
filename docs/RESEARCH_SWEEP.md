# Research sweep: fewer bytes per token and more tokens per weight read, on a 6 GB card

Compiled 2026-12-21 by `doom-scout-papers`. CPU only: no GPU, no model loaded, nothing downloaded. Every source below
was fetched on 2026-12-21 unless marked otherwise. Companion to `docs/BREAKTHROUGH_RADAR.md` (repos, engines and
llama.cpp PRs already covered by `doom-hunter`; not redone here) and `docs/REA_SYNTHESIS.md` (engine mechanisms).

## 0. Rules and tags

| Tag | Meaning |
|---|---|
| **[V]** | Vendor- or author-claimed number, quoted as the source states it, with the hardware the source names. Never a MipMoE number. |
| **[M: path]** | Measured on this host; the path holds the number. |
| **[S]** | Seen only in a search-result snippet; the page was not fetched. Treated as a lead, not evidence. |
| **ESTIMATE** | Arithmetic from tagged inputs; formula and inputs are shown. Not a measurement. |
| **UNVERIFIED** | A claim, id or number that could not be confirmed at a primary page. No value is filled in. |

Source numbers `[S#]` refer to the ledger in section 9. arXiv ids of the form 26xx.xxxxx were read live from
arxiv.org on 2026-12-21; they postdate the author's training data, so each was checked by fetching its abstract page.
Hardware named by a source is never this host. One fetch (ProQuant PDF [S48]) returned unreadable binary: only its title
and authors are used and no number from it is cited.

Closed levers from `CLAUDE.md` are not re-proposed. Where a mechanism sits next to one, the entry says what differs.

## 1. Host facts used (all [M] unless marked)

| Fact | Value | Source |
|---|---|---|
| Active weight bytes per token | 2022 MiB: lm_head 333.4, DeltaNet dense 877.2, QSA dense 304.6, shared experts 129.5, **routed experts 291.0**, router 82.0, other 4.3 | `benchmarks/results/p0_byte_audit.json`, quoted in `docs/LESSONS_FROM_THE_ROOFLINE.md` |
| Routed share of active bytes | 291 / 2022 = **14.4%**. Dense + shared + router + head = 85.6% | same |
| Geometry | 40 layers, 256 experts, top-8, 0.887 MiB per expert (9312 MiB / (256 x 41)) | `docs/REA_SYNTHESIS.md` line 457; arithmetic |
| VRAM peak read | 163.54 GB/s; PCIe H2D 12.9 GB/s; STREAM 31.57 GB/s | `CLAUDE.md` |
| Weights-only roofline | 78.9 tok/s at 2.0723 GB/token | `docs/PHASE0_EXECUTION_LOG.md` |
| Full model, single stream, 32K | 14-15 tok/s (this is 5.3x below roofline) | `docs/SESSION_HANDOFF.md` |
| 128K sustained single stream | 11.85 tok/s | `benchmarks/results/llama_128k_sustained.json` |
| 1M single stream, host KV tier | 6.024 client / 6.4-7.1 server | `benchmarks/results/measure_1m_kvtier_needle_check.json` |
| 1M extra bytes | indexer scan 1440 MiB/token; attention KV 5760 MiB resident | `p0_byte_audit.json`; `docs/SESSION_HANDOFF.md` |
| REAP96 (96 of 256 experts kept), VRAM-resident 4979 MiB | 41.72 / 44.18 / 25.9 tok/s at 4K / 32K / 128K, no speculation | `benchmarks/results/bench_reap_vram_reap96_ctx.json` |
| REAP96 + MTP, draft n=1 | 53.14 tok/s, draft acceptance 0.868 (tokens per round 1.868) | `bench_reap_vram_reap96_mtp1.json` |
| REAP96 + MTP, n=2 / 3 / 4 | 40.2 / 45.0 (wall 37.4) / 39.1 tok/s; acceptance 0.728 / 0.412 / 0.309 | `bench_reap_vram_reap96_spec.json` |
| REAP96 quality | PPL +23.29%, 1 of 3 coding cases pass; REAP128 PPL +9.42%, min-layer cosine 0.9371 at layer 21 | `docs/RESEARCH_PLAN_1M_100TPS.md` (cites `VERIFICATION_EVIDENCE.json`) |
| DFlash2 drafter for this model | `RadixArk/Qwen4-35B-A3B-Dflash2`, 790,326,352 bytes; 542 MiB at Q8_0, 414 MiB at Q4_0 on Metal | `docs/REA_SYNTHESIS.md` section 4.1 (upstream claim) |
| Local llama.cpp (`tools/llama_src`, commit 630552e, 2026-12-18) | has `draft-dflash` and `draft-dflash2` spec types | grep of `common/speculative.cpp` |
| DFlash2 measured on this host | **never** (no artifact under `benchmarks/results/`; `VERIFICATION_REPORT.md` line 8077 says no real drafter weights were loaded) | grep |

## 2. The central arithmetic: why the expert-union cost matters less here, and where it still bites

Two facts decide everything. (a) 85.6% of the bytes a token reads are dense and are read once however many tokens
share a pass. (b) 14.4% are routed experts, whose cost grows with the number of **distinct** experts a pass touches.
A pass that verifies `w` tokens therefore reads

    bytes(w) = B_dense + B_routed x u(w) / 8,   B_dense = 1731 MiB, B_routed = 291 MiB (one token's 8 experts)

where `u(w)` is the mean number of distinct experts per layer over `w` verified positions.

**Measured `u(w)` on other models.** [S4] Table 3 (K = 3, so 4 positions, H100): Qwen3-30B (128 experts, top-8)
19.5 distinct experts empirically, against 26.9 under independence and 29.1 under uniform routing; Qwen2-57B
(64, top-8) 24.6; Kimi-K2.5 (384, top-8) 23.3; Mixtral (8, top-2) 5.0. Adjacent-token overlap (Table 2, step 1):
Qwen3-30B 0.431 against 0.119 under independence (72.4% of the overlap is temporal); Kimi-K2.5 0.296; overlap falls
from 35.1% at step 1 to 26.4% at step 3 averaged over eight models. [S3] (A100, FP16) OLMoE (64 experts, top-8): a
31-token tree touches about 39 experts per layer, a 127-token tree 54 of 64. [S7] (RTX 6000 Ada) Mixtral top-2:
verification overhead 3x (math), 2.3x (code), 2.6x (extraction) at K = 7, against 3.5x predicted by uniform routing.

**ESTIMATE of `u(w)` for Qwen4-35B-A3B (256 experts, top-8).** No routing trace of this model for `w > 1` exists in
the repo. I use `u(w) = 256 x (1 - (1 - 8/256)^w) x f`, with `f = 0.67` for `w <= 8` and `0.75` for `w = 16`.
`f = 0.67` is the empirical/uniform ratio of Qwen3-30B at `w = 4` (19.5 / 29.1) from [S4], transplanted to a model
with twice the experts; `w = 2` uses `8 x (2 - 0.431)`. This is the single largest unmeasured input in this document.

| w | u(w) | u/8 | verify pass bytes (MiB) | bytes per verified token (MiB) |
|---:|---:|---:|---:|---:|
| 1 | 8.0 | 1.00 | 2022 | 2022 |
| 2 | 12.6 | 1.57 | 2188 | 1094 |
| 4 | 20.5 | 2.56 | 2475 | 619 |
| 8 | 38.5 | 4.81 | 3130 | 391 |
| 16 | 76.5 | 9.56 | 4513 | 282 |

**Bytes per accepted token** with a block drafter at `w = 8` (1 anchor + 7 proposals) and accepted length `tau`:

    B_acc = (bytes(8) + B_draft) / tau,   B_draft = drafter weights + lm_head read once = 1087 (BF16) | 875 (Q8_0) | 747 (Q4_0) MiB

| drafter | tau = 3.0 | tau = 3.9 | tau = 4.66 |
|---|---:|---:|---:|
| BF16 | 1406 MiB (1.44x fewer than 2022; weights-only ceiling 111 tok/s) | 1081 (1.87x; 144) | 905 (2.23x; 172) |
| Q8_0 | 1335 (1.51x; 117) | 1027 (1.97x; 152) | 860 (2.35x; 181) |
| Q4_0 | 1292 (1.56x; 121) | 994 (2.03x; 157) | 832 (2.43x; 187) |

All rows are ESTIMATE. `tau = 3.91` is the vendor figure on 80 SPEED-Bench coding prompts and `4.664` the pooled greedy
figure for the Qwen4 drafter, both on an **NVFP4 target, one GB300, 40,960-token context** [S23, S24] [V]. Acceptance
against a 2-bit IQ2_XXS target is unmeasured. The weights-only ceilings use 163.54 GB/s and ignore everything but weight bytes.

**Two regimes, and why the ceilings above are not reachable on the full model.**

1. *Everything resident in VRAM* (REAP96, 4979 MiB). Calibrate effective bandwidth from [M] 44.18 tok/s = 22.6 ms for
   2022 MiB: 93.7 GB/s, 57% of peak (fixed overhead and kernel efficiency). Check against the one measured speculative
   point: MTP n = 1 predicts 29.0 ms per round and 64.5 tok/s with the same model, against **53.1 measured**, so the model
   overpredicts by 17% and I apply x0.83 below.
2. *Experts streamed over PCIe* (the full 22.3 GB model; the baseline here is 14-15 tok/s = 69 ms/step). Routed-expert
   miss traffic per accepted token is `(1 - h) x 291 MiB x (u(w)/8) / tau`. At `w = 8, tau = 3.9` the factor
   `u/8/tau` is 4.81 / 3.9 = **1.23**: speculation moves *more* expert bytes per accepted token over PCIe than plain
   decoding does, at equal hit rate. Speculation can only amortize the dense and shared bytes. With `T = 69 ms`, an
   expert-streaming share `s` of the step, dense kernels 1.15x slower at width 8 (ASSUMPTION), and 8 ms of drafting:
   `speedup = T / ((T(1-s) x 1.15 + T s x 4.81 + 8) / tau)`.

   | expert-stream share s of the 69 ms step | tau = 3.0 | tau = 3.9 |
   |---|---|---|
   | 25% | 1.38x (19.9 tok/s) | 1.79x (25.9) |
   | 50% | 0.97x (14.0) | 1.26x (18.3) |
   | 75% | 0.75x (10.8) | 0.97x (14.1) |

   The share `s` is **not measured**; the repo has no per-step time breakdown of the full model at 32K. That is why
   test 1 in section 7 measures it first. This table agrees in direction with [S27] (BigMoeOnEdge, 8-core desktop, 14.8 GB
   RAM, DRAM-bound, Qwen3.6-35B-A3B MXFP4): MTP draft 2 gave +7.6% and draft 3 +15.1%, flash bytes per token rose
   19.7 -> 30.3 -> 33.7 MiB, and on a 12 GB phone streaming from flash MTP lost (5.82 -> 5.59 -> 4.38 tok/s) [V].

**1M context adds a term that speculation does amortize.** The indexer scan reads every key once per query position;
a verify pass of `w` queries can read the key store once and score `w` queries (ESTIMATE; this needs a batched indexer
kernel that does not exist in the repo). Per verify pass the 1440 MiB is then paid once, not `w` times:
`(1731 + 291 x 4.81 + 1440 + 1087) / 3.9 = 1460 MiB` per accepted token against `2022 + 1440 = 3462` for plain decoding:
**2.37x fewer bytes** (1.82x at `tau = 3.0`). With the 64 MiB KVQSA indexer [M: `benchmarks/results/w2_kvqsa_64m.json`,
prototype only, not in the engine] the ratio is 1.88x but the absolute floor drops: plain 2086 MiB (74.8 tok/s weights-only
ceiling) against 1107 MiB (141 tok/s).

## 3. Speculative decoding on MoE, and the expert-union cost

### 3.1 Literature map

| Source | Claim | Hardware / model | Tag |
|---|---|---|---|
| [S1] Lan, arXiv:2610.34440, submitted 2026-10-25 | Step time = requested bytes / effective bandwidth + overhead. A kernel that reads each distinct expert once has *lower* bandwidth than a per-slot kernel (bandwidth ratio 0.32 to 0.75), so dedup wins only at about 5 to 8 tokens per pass, or never. Best draft length is a staircase in acceptance rate. | llama.cpp (Metal, CUDA), MLX-LM; DeepSeek-V2-Lite on CUDA predicted within one of measured at all 22 acceptance values | [V] |
| [S2] Amankulov and Mamatin, arXiv:2609.22156, 2026-08-26 | Offline oracle for speculation budget; rejected candidates sit on a linear boundary in "delta space": marginal cost per marginal expected progress. No numbers on the page. | Qwen3-Coder + EAGLE-3 | [V] |
| [S3] McDanel et al., MoE-Spec, arXiv:2602.16052, 2026-02-17 | Cap experts per layer at verification; throughput 10-30% above EAGLE-3. Speedups over autoregressive (tau): Qwen3-30B-A3B GSM8K 2.4x (3.2), MATH500 2.2x (2.9); Mixtral MBPP 2.3x (3.1); acceptance length 1.4% lower on average. Tree size 63. | A100 80 GB, FP16 | [V] |
| [S4] Ranjan et al., arXiv:2610.38981, 2026-10-28, NeurIPS 2026 | Fine-grained MoEs peak at batch size 1, not mid-batch. Table 5 (H100, batch 1): Qwen3-30B FP8 target efficiency 0.82 observed vs 0.51 predicted by independence. IPF model predicts unique experts within 4%. | H100; 10 models, 30B-1T, 8-512 experts | [V] |
| [S5] Pan et al., EVICT, arXiv:2605.00342, 2026-05-01 (v2 2026-09-05) | Lossless: truncate the draft tree before verification to the cost-effective prefix, using drafter signals and an offline cost profile. Up to 2.35x over autoregressive, average 1.21x over EAGLE-3. | SGLang | [V] |
| [S6] Han, DraftExpert, arXiv:2607.24434, 2026-07-27 | Self-speculation with one resident draft expert per layer; 1.45x average decode, acceptance 84-87%, prefetch hit 86-88%. Requires self-distillation training. | DeepSeek-V2-Lite, Moonlight-16B-A3B; CPU-GPU and Flash-NPU | [V] |
| [S7] Cascade, arXiv:2506.20675 | Static speculation slows MoE: up to 1.5x slowdown; worst static cases 26/38/54% for K = 1/2/3; 18 of 35 model-task pairs degrade. A utility controller caps slowdown at 5%. | RTX 6000 Ada 48 GB, vLLM 0.6.6; Mixtral, Phi-3.5-MoE, OLMoE, DeepSeekV1, Qwen-1.5 | [V] |
| [S12] MoESD, arXiv:2505.19645 (NeurIPS 2025) | Medium-batch MoE gains more than dense: up to 2.29x for Qwen2-57B-A14B. Search snippet only. | various GPUs | [S] |
| [S8] Huang, Prefetch-Steered Routing, arXiv:2610.34721, 2026-10-26 | Routing uses a deterministic logical cache seeded with next-layer predictions; 2.2-2.3x vs exact routing with LRU on OLMoE at 50%/25% residency; 1.9x on Moonlight; quality deltas +0.1/+0.5 points. Qwen3.6-35B-A3B with a block drafter: 2.1-2.9x faster than any autoregressive config within its GPU memory. | RTX 4090 | [V] |
| [S9] MoE-SpAc, arXiv:2603.09983; [S10] SpecMoEOff, arXiv:2508.21706; [S11] Specter, arXiv:2511.14102 (ASPLOS 2027) | Use speculation as a lookahead for expert movement: 42% over the best speculative baseline, 4.04x over standard baselines [S9]; up to 2.5x over offloading SOTA [S10]; average 1.50x TPOT, maximum 1.88x, with a quantized on-device drafter [S11]. Hardware and models not on the pages. | n/a | [V] |

### 3.2 What the union literature changes for this host

- The papers measure the union on models with 8 to 64 routed experts' worth of bytes per token as a large share of the
  step. Here routed experts are 14.4% of active bytes, so the union penalty is real only where experts are *streamed*
  (regime 2 above) and nearly irrelevant where they are resident (regime 1).
- [S4] says routing overlap between positions makes the union 2.4x k instead of 3.6x k at four positions for
  Qwen3-30B. If Qwen4 behaves the same, `u(8)` is about 38 (table above). The first test measures it.
- Dedup is not free in practice [S1]: reading each expert once needs a gather kernel that ran at 32-75% of the per-slot
  kernel's bandwidth. The host's `ggml` MoE matmul-id path is per-slot per-token; whether dedup would win here is open.

### 3.3 Entry M1: block-diffusion drafter (DFlash / DFlash2) as the draft source

- **Sources.** [S13] Chen, Liang, Liu, arXiv:2602.06036, 2026-02-05 (ICML 2026); [S19] z-lab Hugging Face card for
  Qwen3.6-35B-A3B; [S20] llama.cpp PR #22105 (merged 2026-06-28); [S21] Intel blog; [S22] NYU Shanghai article on Luce
  DFlash (2026-04-28); [S23] RadixArk model page for Qwen4-35B-A3B; [S24] MindStudio post (2026-12-07; single
  secondary source, product promotion on the page, cites an unlinked model card); [S25] LMSYS blog (2026-06-15).
- **What it claims [V].** A 5-layer drafter conditioned on hidden states from five target layers proposes a whole block in one
  forward pass; the target verifies the block in one pass (lossless). Block 16, temperature 0: Qwen3-8B average tau 6.49,
  4.86x on H200 (Transformers) [S13]. Qwen3-Coder-30B-A3B, batch 1, one B200 (SGLang): tau 6.42 to 8.09, **2.6x to 3.5x**,
  gains smaller than dense [S13]. z-lab Qwen3.6-35B-A3B drafter: 0.4B parameters, Apache-2.0, up to 3.61x at concurrency 1,
  mean accept length 7.629 on math500, block 16, B200 [S19]. Intel laptop (Core Ultra X7 368H, Arc B390, 64 GB, int4
  target and drafter): baseline 41 tok/s; HumanEval 89.8 tok/s (tau 6.4, 2.2x), MT-Bench 54.7 (tau 4.0, 1.3x), GSM8K 68.5
  (tau 5.0, 1.6x) [S21]. RTX 3090 24 GB, Q4_K_M Qwen3.5-27B: 38.0 -> 207.6 tok/s peak (5.46x), HumanEval mean 129.5 (3.43x),
  DDTree budget 22 and custom CUDA tree-aware SSM rollback kernels [S22]. For **Qwen4-35B-A3B**: `RadixArk/Qwen4-35B-A3B-Dflash2`,
  395,158,784 parameters, block 8, taps at target layers 19/23/27/31/35, 2048-token sliding window, pooled tau 4.354 (T = 1.0)
  and 4.664 (greedy), coding 3.91; evaluated on an NVFP4 target, one GB300, SGLang patched build [S23, S24].
- **Negative data.** llama.cpp PR #22105 itself reports GPT-OSS-20B (MoE, bf16) at **0.61x to 1.27x**, "often slower
  than baseline", attributed to more experts activating in parallel verification; Qwen3.6-27B Q4_K_M on a DGX Spark
  12.57 -> 33.76 tok/s (2.69x, acceptance 0.2516) [S20] [V]. HybridSpec [S30] profiled Qwen3.6-35B-A3B with DFlash:
  verification time rose **71% from length 4 to 16**, against 4-6% for a dense Qwen3-4B [V].
- **Mechanism.** One drafter pass emits `w - 1` proposals, so the draft cost does not grow with block length the way an
  autoregressive drafter's does. The drafter reads target hidden states, so its quality tracks the target. Verification
  needs the hybrid recurrent state to be restored on rejection (see M2).
- **Arithmetic.** Section 2: at `w = 8`, `tau` 3.0-4.66, Q4_0 drafter, bytes per accepted token fall 1.56x to 2.43x
  (ESTIMATE); on the resident REAP96 regime the calibrated model gives **55.7 to 79.2 tok/s** (`tau` 3.0 to 3.9, BF16
  or Q4_0 drafter, x0.83), against 44.2 measured without speculation; on the full streamed model 14.0 to 25.9 tok/s
  depending on the unmeasured expert share.
- **Main risk.** (1) Acceptance against an IQ2_XXS target is unmeasured; the vendor target is NVFP4. (2) The drafter file
  adds 414-542 MiB of VRAM that the host does not have spare at 1M (REAP96 resident leaves about 1.1 GB at 6 GB). (3) The
  llama.cpp hybrid path snapshots and replays on rejection (M2). (4) A GGUF converter architecture-name mismatch
  (`dflash-draft` vs `dflash`) was reported in llama.cpp issue #25116 [S20 search result; issue not fetched].
- **Closed-lever overlap.** Not the closed "naive ngram speculation" and not "MTP at raw 1M": the drafter has a 2048-token
  window, so it has no 1M draft KV. MTP with n = 1 *was* measured here (53.1 tok/s, +27% on REAP96).
- **Test.** With llama-server `--spec-type draft-dflash2` and the drafter converted from the RadixArk safetensors file
  (needs approval to download about 0.79 GB; not done), 3 runs each, ctx 4K and 32K, coding prompt set already used for
  `code_edit_ab_*`: record accepted length, tok/s, VRAM, shared-GPU spill. **Pass:** tau >= 3.0 on coding prompts and
  median tok/s >= 1.3x the no-speculation run of the same model file with identical greedy output. Fail (record as negative)
  if tau < 2.0 or tok/s < 1.0x.

### 3.4 Entry M2: hybrid (Gated DeltaNet) verification and rollback

- **Sources.** [S30] HybridSpec, arXiv:2611.04055, 2026-11-02; [S31] TreeWY, arXiv:2608.20961, 2026-08-21 (v2 2026-10-22);
  [S20] PR #22105 notes; [S22] Luce kernels. Other lead titles seen in search snippets and **not fetched [S]**: STree
  (arXiv:2505.14969), LumoTree (2609.23900), SpecLA (2607.16673), DForkTree (2611.12356), Multi-Future Drafting (2611.13017).
- **Claims [V].** HybridSpec: block-parallel GDN kernels that do not store a state per token and rebuild each layer's
  accepted state in one launch; kernel benchmarks at lengths 4-16 1.54x-4.04x faster than default; three GDN-MoE targets,
  single-request greedy, **1.75x-1.88x over autoregressive and 1.30x-1.33x over DFlash**. TreeWY: a tree-structured WY
  transform computes all draft-node outputs with one triangular solve and stores a pseudo-value matrix instead of
  per-node states; Qwen3.5 35B and 397B; costs "a few percent" where memory does not bind; no numbers on the page.
  A search snippet attributed a figure of up to 12.3 GiB of state per round at 256 nodes to SGLang's snapshot approach
  [S, UNVERIFIED].
- **Mechanism.** A GDN state summarizes the whole prefix and cannot be truncated like a KV cache. Snapshot-and-replay
  copies state before verification and re-runs the accepted prefix on any rejection; fused kernels return the accepted
  state without the copy or the replay.
- **Arithmetic.** The recurrent state at 1M is 63.09 MiB [M, `docs/SESSION_HANDOFF.md`], so a snapshot is cheap in bytes;
  the cost is the replay forward pass. If rejection probability per round is `r` and a replay costs one extra target pass
  of `bytes(1)`, expected bytes per round rise by `r x 2022 MiB` (ESTIMATE; `r` unmeasured, and with `tau` near 4 of 8,
  `r` is close to 1). That would erase the gain in section 2: `(3130 + 1087 + 2022) / 3.9 = 1600` MiB per accepted token,
  1.26x fewer than 2022, instead of 1.87x.
- **Main risk.** The engine here is llama.cpp's checkpoint path. Whether `ssm` rollback in the CUDA build used by
  PolyStrata/Mantissa is cheaper is unknown.
- **Test (S, no model needed beyond the run in M1).** Instrument rounds: count rejections per round and the extra forward
  passes the checkpoint path issues. **Pass for building fused kernels:** replay passes account for >= 15% of verify
  time. Otherwise drop M2 as not worth its L effort.

### 3.5 Entry M3: lossless verification-width control

- **Sources.** [S5] EVICT; [S7] Cascade; [S2] oracle analysis; [S30] HybridSpec's length selection.
- **Mechanism.** Per round pick `w` so that marginal cost of one more verified token (union bytes plus any dense-kernel
  slowdown) stays below its marginal expected accepted length. Inputs: drafter confidence per position and an offline
  cost table `cost(w)` measured on the host. Lossless: only the number of verified tokens changes.
- **Arithmetic.** From the table in section 2 the marginal cost of widening from 4 to 8 is 3130 - 2475 = 655 MiB for
  four more positions; worthwhile only if the expected extra accepted tokens exceed 655 / (bytes per accepted token
  of about 1000) = 0.66. With acceptance decaying along the block (MTP chain measured 0.868 at depth 1 and 0.412 at
  3 [M]) the later positions of an 8-block pay for themselves only above roughly 0.17 acceptance each. [V] EVICT: average
  1.21x over EAGLE-3 [S5]. ESTIMATE for this host: +5% to +15% over a fixed `w = 8`.
- **Risk.** Small gain if the drafter's confidences are poorly calibrated for a 2-bit target.
- **Closed lever.** None. **Test:** record per-position acceptance in M1's run; replay offline to compute the best fixed
  `w` and the oracle width. **Pass:** oracle-width tok/s >= 1.10x best fixed width using measured `cost(w)`; else skip.

### 3.6 Entry M4: reduce the union at verification (lossy)

- **Sources.** [S3] MoE-Spec (cap experts per layer, 10-30% over EAGLE-3); [S33] DES for MoE diffusion LLMs (distinct
  experts "grow nearly linearly" with parallel tokens; block-level selection cuts unique expert activations by over 55%,
  latency by up to 38%, keeps 99% of accuracy [V]); [S8] PSR (block-level expert selection with speculative decoding).
- **Mechanism.** At verification, route the whole block against a shared expert set per layer instead of per token. This
  *changes the target's distribution*, so it is not lossless speculation; the drafter's acceptance is judged against a
  perturbed target.
- **Arithmetic.** Budget `B = 32` of 256 at `w = 8` gives `u = min(38.5, 32)`, so `u/8` 4.0 rather than 4.81: expert
  bytes per round 1164 MiB instead than 1400 MiB, 7.5% of the round. Real value only in regime 2 where it also cuts PCIe
  miss traffic by 17%.
- **Risk.** Quality: the repo already measured that restricting experts statically is costly (REAP96 +23.3% PPL); a
  per-block set is softer but unmeasured. Overlaps closed lever CASE (best +5.7% PPL, no speed gain) in spirit; the
  difference is that CASE skipped experts per token to save compute, this caps the *union* to save PCIe.
- **Test.** Needs M1's trace. Offline replay of logged routing: for each verify block compute the fraction of routing
  mass outside the top-32 union. **Pass:** mean excluded mass <= 3% at `B = 32` (proxy for PPL delta <= 3%). Then a PPL
  check at `w = 8` blocks on `ppl_corpus.txt`: **pass** delta <= 3%.

### 3.7 Entry M5: parallel and diffusion decoding (dLLM) and consistency decoding

- **Sources.** [S32] Fast-dLLM, arXiv:2505.22618 (ICLR 2026): block-wise approximate KV cache plus confidence-threshold
  parallel decoding, up to 27.6x throughput on LLaDA and Dream [V], hardware not on the page. [S33] DES (above).
  [S34] Lu et al., "Bitter Lesson", arXiv:2601.12979 (ACL 2026): dLLMs are not reliable agentic backbones (repeat
  attempts, break strict JSON). [S18] CLLM, arXiv:2403.00835 (ICML 2024): 2.4x-3.4x, needs fine-tuning of the target.
  [S17] Medusa, arXiv:2401.10774: 2.2x (Medusa-1), 2.3x-3.6x (Medusa-2), needs head training. Search snippets only [S]:
  SDAR (arXiv:2510.06303), LLaDA-MoE, TEAM (2602.08404), TIDE (2605.20179).
- **Verdict: drop as a model change; keep only the drafter use.** There is no block-diffusion weight set for
  Qwen4-35B-A3B that this host could run, the dLLM expert union is worse than speculative verification (every parallel
  position routes independently, DES), and the agentic evidence is negative. DFlash (M1) is the form of block diffusion
  that keeps the AR target and exactness. CLLM and Medusa need training of the 35B target or heads on this host's
  hardware and are dominated by M1's published drafter.

### 3.8 Entry M6: model-free drafting for agent loops

- **Source.** [S16] SuffixDecoding, arXiv:2411.04975 (v3 2025-10-07): suffix trees over previous outputs and the current
  request; up to **5.3x on agentic benchmarks**, about 2.8x faster than EAGLE-2/3 and 1.9x faster than Token Recycling,
  on SWE-Bench and text-to-SQL [V]; hardware not on the page.
- **Overlap.** The closed lever is "naive ngram speculation". The repo already has a suffix drafter prototype
  (`engine/runtime/suffix_drafter`, 0.092 us per lookup, `suffix_drafter_test.log`). What is new is using it as a
  *second proposer beside a block drafter* and letting the tree return long matches (tens of tokens) for code edits,
  at zero drafter bytes.
- **Arithmetic.** On edit-heavy rounds with a verified match of length 16, `w = 16` costs 4513 MiB for up to 16 tokens
  (282 MiB per verified token, table above). **Test:** replay the Meta-Harness coding traces (`meta_harness/candidates/*/traces`,
  read-only) through the suffix drafter offline and record the distribution of match length. **Pass:** >= 25% of rounds
  have an exact match of >= 8 tokens. Otherwise drop.

## 4. Expert caches, prefetch, merging and pruning

### 4.1 Entry E1: expert prediction and prefetch

- **Sources.** [S35] HOBBIT, arXiv:2411.01433 (llama.cpp implementation; up to 9.93x decode vs offloading SOTA [V]; a
  search snippet gave 96% next-layer top-1 prediction accuracy [S]); [S36] ProMoE, arXiv:2410.22134: average 2.07x
  decode, up to 5.02x [V]; [S37] "Speculating Experts", arXiv:2603.19289: up to 14% lower TPOT than on-demand CPU
  loading [V]; [S38] Cache-Aware Joint Router Adaptation, arXiv:2609.04895: hit rate +1.15 to +18.03 points over the best
  prefetch baseline, expert traffic -4.6% to -53.3%, needs post-training [V]; [S40] ReMoE, arXiv:2605.27081 (ICML 2026):
  router fine-tuning, expert reuse +26%, llama.cpp on Jetson Orin NX decode 1.77x-1.99x [V]; [S39] Cache-Conditional
  Experts, arXiv:2412.00099: training-free cache-aware routing, "2x speedups on mobile" [V]; [S41] SliceMoE, arXiv:2512.12990
  (DAC 2026): bit-sliced expert caching, decode latency up to 1.81x/1.64x [V].
- **Overlap.** `docs/BREAKTHROUGH_RADAR.md` ticket 2 already gates a shadow-router prefetch on a routing-trace
  predictability measurement (recall >= 50%), and ticket 1 covers cache policy. Not repeated. New here: the *interaction*
  with speculation: with `w = 8` the union is 4.8x, so prefetch must predict a set of about 38 experts per layer per
  round, and the useful metric is union recall, not top-8 recall. Cache-aware *routing* (S38-S40) is a different lever
  from prefetch: it changes which experts are chosen, so it is lossy and needs a quality gate.
- **Arithmetic.** Regime 2 only. Miss bytes per accepted token are `(1 - h) x 291 x u/8 / tau` MiB; at `h = 0.6`,
  `w = 8`, `tau = 3.9`: 0.4 x 291 x 4.81 / 3.9 = 144 MiB, or 11.1 ms over PCIe at 12.9 GB/s, against 116 MiB (9.0 ms)
  without speculation. Raising `h` from 0.6 to 0.8 cuts this to 72 MiB (5.6 ms). Each hit-rate point is worth about
  0.28 ms per accepted token at that setting.
- **Main risk.** The repo's own sweep found cached rows slower than the uncached baseline (4.82 tok/s) and large-batch
  hit rate 14.95% at 1024 MiB [M: `benchmarks/results/moe_cache_sweep_latest.json`, interrupted older run per the radar].
- **Test.** Run the radar's ticket 2 on a `w = 8` block trace: **pass** union recall >= 60% from layer L-1 state at a
  fetch size <= 1.5 x u(8). Cache-aware routing (S39 style, training-free): **pass** PPL delta <= 3% and decode hit rate
  +10 points at 1024 MiB cache.

### 4.2 Entry E2: expert pruning and merging

- **Sources.** [S42] REAP, arXiv:2510.13999 (ICLR 2026; Lasby et al., Cerebras): on Qwen3-30B-A3B at 50% compression,
  code average (EvalPlus + LiveCodeBench) 0.541 against baseline 0.558, MC average 0.503 against 0.721; HC-SMoE 0.364 code,
  M-SMoE 0.397 code at 50%; mean coding drop 1.9% at 25% and 6.9% at 50%; pruning works on already-quantized models
  [V]. [S43] REAM, arXiv:2604.04356 (2026-04-06): merging claimed to improve on pruning;
  the page gives no numbers. Search snippets only [S]: D2-MoE (arXiv:2502.17298), MoEWeaver (2612.13719), dynamic expert
  clustering (2510.02345).
- **Host evidence [M].** REAP128 +9.42% PPL; REAP96 +23.29%; both fail the 3% bar; MC-style degradation in [S42] (0.721 ->
  0.503) matches the pattern. Task-calibrated pruning is what [S42] reports as near-lossless: **coding accuracy**
  survives 50% pruning when calibration is coding data, general accuracy does not.
- **Opening this suggests.** A *profile* model for the coding harness: REAP with code-only calibration at M = 128 of 256
  (50%), resident in about 4.7 GiB, evaluated on coding tasks only and labelled as a profile, not a general model.
  The repo's traffic-derived mask result (mask covers 2.1x more held-out routing than the static REAP mask at M = 128,
  Jaccard 0.33, but PPL 7.56 vs 5.06 on the general corpus, `ASTRA_BUILD_LEDGER.json` lines 1188-1202) is consistent:
  it helps the domain and hurts the general corpus.
- **Arithmetic.** Pruning does not change active bytes per token (still 8 experts); it changes residency. REAP96-resident
  gave 44.2 vs 14-15 tok/s [M], a 3x gain, purely from removing PCIe streaming.
- **Test (needs GPU, not run).** REAP calibrated on the repo's coding traces, M = 128, evaluate 40 coding tasks from the
  existing `code_edit_ab_*` set plus the 1/3-pass cases that failed under REAP96. **Pass:** pass rate >= baseline minus
  3 percentage points on coding tasks, with PPL on the *general* corpus reported but not gated. Fail if layer-21 cosine
  stays below 0.97 (the existing gate).

## 5. Weight compression and bytes per token

### 5.1 Entry Q1: sub-3-bit quantization (QTIP, VQ, ternary)

- **Sources.** [S44] QTIP, arXiv:2406.11235 (NeurIPS 2024): Llama-2 WikiText2 PPL with fine-tuning, 7B/13B/70B,
  FP16 5.12/4.57/3.12; 2-bit QTIP 5.86/5.11/3.70 against QuIP# 6.19/5.35/3.91 and AQLM 6.14/5.33/3.83; 3-bit QTIP
  5.28/4.69/3.26; batch-1 decode on RTX 6000 Ada (960 GB/s): 2-bit QTIP 188 tok/s, QuIP# 186, AQLM 81.5 on Llama-2-7B,
  FP16 55.9; the paper reports no result below 2 bits [V]. [S45] KBVQ-MoE, arXiv:2602.11184 (ICLR 2026): 3-bit
  Qwen1.5-MoE-A2.7B average accuracy 67.99 against 68.07 FP16 [V]. [S47] BitsMoE, arXiv:2606.00079: Qwen3-30B-A3B at 2 bits,
  64.29% average over seven tasks, 2.80 points above GEMQ, up to 6.46x GPTQ decode throughput; no PPL on the page [V].
  [S46] MoBiE, arXiv:2604.06798: **withdrawn by the first author** (derivation errors in one section); its claimed 52.2%
  PPL reduction and 2x speedup on Qwen3-30B-A3B must not be used. [S48] ProQuant, arXiv:2610.30779: title and authors
  only; no numbers read. [S49] QMoE, arXiv:2310.16795: 0.8 bits per parameter on a 1.6T SwitchTransformer, runtime overhead
  under 5% [V]; depends on 2048 experts' redundancy.
- **Overlap.** Closed levers: scalar dense requant (uniform -48%: PPL 6.1366 vs 4.8899; guided -11.4%: 4.6981 vs 4.3840),
  MoBE-Delta-1Bit, dtANS. QTIP is a *quality-per-bit* improvement over the QuIP#-class lattice code that IQ2_XXS resembles;
  it does not remove bytes below 2 bits. It would help only if it let the dense layers run at about 1.75 bpw at IQ2_XXS
  quality, and no source reports that.
- **Arithmetic.** The dense target is a 21% cut (2022 -> 1635 MiB for 100 tok/s weights-only). Dense layers are 1731 MiB; a
  uniform 21% overall cut needs 24.6% off the dense part, i.e. 2.06 -> 1.55 bpw. No fetched source shows that at
  acceptable quality. For MoE expert weights the per-token saving is at most 291 x 0.25 = 73 MiB (3.6%); the real benefit
  is residency (more experts in VRAM), not bytes read.
- **Verdict.** Does not duplicate a closed lever exactly (trellis codes are new here) but has no measured path to a byte
  cut. Rank low. **Test if pursued:** quantize one DeltaNet projection family with a QTIP-style code at 1.6 bpw on CPU
  and compare layer-output cosine on the imatrix calibration set; **pass** min cosine >= 0.99 and whole-model PPL
  delta <= 3% after replacing that family only. The existing dense-requant artifacts show which families tolerate it.

### 5.2 Entry Q2: lossless coding of weights while streaming

- **Sources.** [S58] DFloat11, arXiv:2504.11651 (NeurIPS 2025): ~30% smaller BF16, bit-identical, 2.3x-46.2x over CPU
  offload [V]; a package note says batch-1 is about 2x slower than uncompressed BF16 [S]. [S59] ZipMoE, arXiv:2601.21198
  (ICML 2026): lossless compression plus cache-affinity scheduling for on-device MoE, up to 72.77% lower latency, 6.76x
  throughput [V]. [S60] IsoMoE, arXiv:2611.27604: lossless 12-bit experts, 1.26x average and 1.54x maximum decode speedup
  [V]. Cloudflare Unweight (~22% model size, BF16 MLP, Hopper) [S, search snippet].
- **Why it does not transfer.** All of these exploit that the 8-bit BF16 exponent carries about 2.6 bits of information.
  This model's weights are IQ2_XXS codes, whose bits are close to uniform; the closed lever dtANS already tried
  entropy coding on this model. Only the BF16/F16/Q8 tensors would compress, and the byte audit does not give their share.
- **Verdict: drop**, unless a per-tensor census of the GGUF shows more than 150 MiB of higher-precision tensors read per
  token. **Test (CPU, free):** `gguf` tensor-type census, and Shannon entropy of the code bytes per type. **Pass to
  reopen:** any tensor family read per token with entropy <= 85% of its stored bits and size >= 150 MiB.

### 5.3 Entry Q3: activation sparsity (TEAL-style, intra-expert)

- **Sources.** [S50] TEAL, arXiv:2408.14690 (ICLR 2025 spotlight): 40-50% model-wide sparsity on Llama-2/3 and Mistral,
  decode speedups up to 1.53x at 40% and 1.8x at 50%; compatible with weight quantization [V]; hardware and PPL not on the
  page. [S51] Park et al., arXiv:2605.08575, 2026-05-09: intra-expert sparsity on eight MoEs, up to 90% within each expert at
  95% of baseline accuracy; **Qwen3.5-35B-A3B: 67.5% average at 85% target sparsity against 70.9% dense, 65.7% at 87%**
  (below the 95% bar); MoE-layer speedup up to 2.5x on RTX 4090, end-to-end up to 1.2x on H200 and 1.1x on MI355X; single
  request 1.04x (MI355X) and 1.18x (H200); multi-token verification not addressed [V]. Search snippets only [S]:
  DualSparse-MoE (2508.18376), BlockFFN (2507.08771).
- **Arithmetic: experts.** Routed experts are 291 MiB of 2022. The sparse execution of [S51] gathers only active neurons
  of up/down (gate stays dense), so at 50% sparsity it skips `0.5 x 2/3 = 33%` of expert bytes: 48 MiB, **2.4% of
  active bytes**. Immaterial. And IQ2_XXS blocks run along the input dimension in 256-weight super-blocks, so neuron-level
  skipping of down-projection columns would need a repacked layout.
- **Arithmetic: dense (TEAL's actual target).** 58% of bytes (DeltaNet + QSA, 1182 MiB) are projections of a hidden state.
  40% input-column sparsity would skip 473 MiB (23% of 2022): weights-only ceiling 78.9 -> 102.6 tok/s. That is exactly the
  size of the gap, so this is the one weight-byte lever in this sweep that closes it on paper. Two blockers:
  1. **TEAL is a batch-1 trick and conflicts with speculation.** A column is skippable only if it is small for *every*
     token in the pass. If each token independently has 40% of columns skippable the fraction skippable for 8 tokens is
     about `0.4^8` (ESTIMATE, independence assumed) which is nearly zero. It is an alternative to M1, not a complement,
     and it is the fallback when acceptance is low.
  2. Quality at 2-bit weights, and on DeltaNet recurrences, is unmeasured. [S50] does not give a result on a 2-bit model.
- **Closed-lever overlap.** None exactly. Neighbours: CASE expert skipping (expert level) and the exact LM-head shortlist.
- **Test (CPU possible).** Hook activations of one calibration batch and, per dense matrix, measure the output relative
  error when the smallest 25% / 40% of input magnitudes are zeroed. **Pass:** mean relative error <= 2% at 25%
  sparsity across DeltaNet and QSA projections, then PPL delta <= 3%. Kill if DeltaNet projections fail it.

### 5.4 Entry Q4: layer skipping and early exit

- **Source.** [S52] LayerSkip, arXiv:2404.16710 (ACL 2024): up to 2.16x (summarization), 1.82x (coding), 2.0x (semantic
  parsing) with layer dropout and early-exit loss training; a search snippet gave 1.34x-2.16x overall [V].
- **Verdict: drop.** It requires continued pretraining or fine-tuning of the 35B target; the repo's Depth-Flux/layer
  redundancy audit (`benchmarks/results/w2_layer_redundancy.json`, `docs/DEPTH_FLUX_STUDY.md`) is the local test. Self-speculative
  drafting from a skipped-layer pass also reads the same dense weights again (no new bytes saved on a bandwidth-bound host)
  and DFlash's drafter already supplies a cheaper draft at 0.4B parameters.

## 6. Long context (KV, indexers, hybrids) and bytes per token at 1M

- **Sources.** [S53] DeepSeek-V3.2, arXiv:2512.02556 (2025-12-02): DSA, a lightning indexer plus fine-grained top-k
  selection; the abstract page gives no top-k or cost numbers (a search snippet said 2048 tokens [S, UNVERIFIED]). [S54] HISA,
  arXiv:2603.28458 (COLM 2026, v5 2026-11-03): two-stage block-then-token indexer, "up to speedup at 64K" (figure missing
  from the page), quality "closely matches" DSA on needle and LongBench without finetuning [V]. [S55] ShadowKV,
  arXiv:2410.21465 (ICML 2025): low-rank key cache on GPU, values on CPU, up to 6x batch and 3.04x throughput on an A100 [V];
  a later paper reports recall and selection still take about 73% of latency [S, FreeKV, not fetched]. [S56] Kimi Linear,
  arXiv:2510.26692: hybrid KDA + MLA, 48B total / 3B active, "up to 75%" KV cache reduction and "up to 6x" decode throughput
  at 1M [V], hardware not on the page. [S57] TurboQuant, arXiv:2504.19874: KV at 3.5 bits "absolute quality neutrality",
  2.5 bits "marginal degradation" [V]. Search snippet only [S]: KIVI 2-bit (arXiv:2402.02750; a 2025 paper reports it
  degrades reasoning LLMs).
- **What the hybrid architecture already did.** Qwen4 is 30 DeltaNet + 10 QSA layers, so KV is 10 layers' worth
  (5760 MiB at 1M, q4_0) plus a 63 MiB recurrent state [M]. Kimi Linear's 75% KV saving is the same trick this model
  already has; it is not an available lever.
- **Overlap.** Closed: raw INT4 indexer (cosine 0.9821 < 0.99), the exact two-level indexer scan (112 MiB/token), and
  "hierarchy adds nothing (bound slack 2-5x)". HISA is an *approximate* pooled-block first stage, which is the same
  structure as the 4-token pooled blocks of the KVQSA prototype that already measured 64.0002 MiB at 1M. It adds no new
  mechanism to this repo; its value is the independent quality evidence on needle/LongBench [V]. **Genuinely new at 1M:**
  amortizing the indexer scan over the verify width (section 2), which none of these papers addresses.
- **Arithmetic at 1M.** Per accepted token (ESTIMATE): plain 3462 MiB -> 1460 MiB with a block drafter (2.37x fewer
  bytes at `tau` 3.9); with KVQSA-64M plain 2086 -> 1107 (1.88x). Selected attention KV per token is small once the
  indexer returns top-k: 10 layers x 2048 tokens x 576 B = 11.8 MiB (ESTIMATE; k = 2048 assumed from [S53] snippet).
  The scan and residency are the binding terms, which is what [M] already shows (indexer tiers: decode graph 168.5 -> 84.4 ms).
- **Prefill at 1M.** Dense prefill at the measured cold 41.47 tok/s [M: `persistent_prefix_latest.json`, per radar] is
  1,048,576 / 41.47 = 25,286 s = **7.0 hours**. FlashPrefill [S62] (arXiv:2603.06199: 27.78x on 256K, 1.71x at 4K [V], hardware
  and TTFT not on the page) and SpecPrefill [S63] (arXiv:2502.02789: 7.66x TTFT on Llama-3.1-405B-FP8 [V]) cut attention
  cost; here only 10 of 41 layers are attention and MoE weight traffic dominates short prompts, so sparse attention helps
  only past about 64K. Even a 10x gain leaves 42 minutes. The only real answer for 1M TTFT is never to re-prefill:
  persistent KV/state snapshots on NVMe keyed by prefix (already in the repo's `persistent_prefix` work). Prefill
  read-ahead of experts is radar ticket 5. [S61] KTransformers (SOSP 2025): AMX CPU kernels, prefill 4.62x-19.74x and decode
  1.25x-4.09x, expert deferral up to 1.45x with <= 0.5% accuracy drop [V]; the host CPU has AVX2 + AVX-VNNI, no AMX, and
  CPU kernels are a closed area (T-MAC LUT 0.89 GB/s), so it is noted and dropped.
- **Test.** Batched indexer scan: read the 1440 MiB key store once for `w = 8` queries. **Pass:** time(8 queries) <=
  1.5 x time(1 query) at the measured scan bandwidth; else the amortization claim fails and the 1M ratio drops from
  2.37x to about 1.5x.

## 7. Ranked build list (top 10)

Ranking is expected gain on this host times confidence over effort. Effort: S = days, M = 1-2 weeks, L = a month or more.
Every pass bar is falsifiable; a miss is recorded as a negative result with its artifact.

| Rank | Build | Effort | Why this rank | Pass bar |
|---:|---|---|---|---|
| 1 | **Measure DFlash2 + routing union on the host** (M1 and the `u(w)` trace): convert the RadixArk drafter, run `--spec-type draft-dflash2` on the full model and REAP96, log distinct experts per layer per verify block, rejection count, per-step time breakdown | S (needs approval to download about 0.79 GB; CPU-side work and the run are about two days) | Everything else depends on `tau`, `u(w)` and the expert-stream share `s`, all unmeasured. The local binary already supports it. | tau >= 3.0 on coding prompts; tok/s >= 1.3x baseline median of 3, identical greedy output; `u(8)` <= 45 |
| 2 | **Drafter residency and precision**: Q4_0 vs Q8_0 vs BF16 drafter, sliding window 2048, VRAM accounting at 128K and 1M | S | Drafter bytes are 25-35% of a round (section 2); 414 vs 754 MiB changes tau-adjusted bytes 22% | tau loss <= 5% relative at Q4_0; total VRAM <= 6,144 MiB with shared-GPU growth < 200 MiB |
| 3 | **Lossless verification-width controller** (M3) with a measured `cost(w)` table | M | Lossless; EVICT reports +21% over EAGLE-3 on other hardware | oracle width >= 1.10x best fixed width in offline replay |
| 4 | **Rollback cost audit, then fused GDN verify/commit kernels** (M2) | S audit, L kernels | HybridSpec reports 1.30x-1.33x over DFlash on GDN-MoE; llama.cpp's current path replays | replay >= 15% of verify time before building |
| 5 | **Batched indexer scan amortized over the verify width, plus KVQSA-64M into the engine** (section 6) | L | Only mechanism that improves 1M specifically; weights-only ceiling 75 -> 141 tok/s | time(8 queries) <= 1.5 x time(1); needle recall intact at 1M |
| 6 | **Cache-aware routing / union-capped verification**, training-free (E1, M4) | M | Cuts PCIe miss bytes in regime 2; lossy so gated | PPL delta <= 3%; decode hit rate +10 points at 1024 MiB |
| 7 | **Model-free suffix proposer beside the block drafter** (M6) | S to M | Zero drafter bytes on edit-heavy agent traffic; [V] up to 5.3x on SWE-bench-like tasks | >= 25% of rounds with an exact match >= 8 tokens on harness traces |
| 8 | **Task-calibrated REAP profile for the coding harness** (E2) | M | Only route found to a resident model with possible quality; gain is residency (44 vs 14-15 tok/s [M]) | coding pass rate within 3 points of baseline; layer-21 cosine >= 0.97 |
| 9 | **Dense-layer activation sparsity as the non-speculative fallback** (Q3) | L | On paper the only weight-byte cut that reaches the 100 tok/s ceiling (78.9 -> 102.6), but exclusive with speculation | mean relative error <= 2% at 25% sparsity on DeltaNet and QSA; PPL delta <= 3% |
| 10 | **Per-tensor GGUF census** (Q2) | S (free, CPU) | Closes the lossless-coding question with data | a family >= 150 MiB per token with entropy <= 85% of stored bits |

Dropped with reasons: diffusion LLMs as a model change (no weights for this host, worse union, negative agent evidence);
CLLM, Medusa, LayerSkip (need training of the target); QTIP-class VQ and sub-2-bit MoE quantizers as a byte lever (no
sub-2-bit result in the sources, dense requant closed; MoBiE withdrawn); BF16 lossless coders (wrong number format);
KTransformers/AMX (no AMX); vision-tower style tricks (nothing found); Kimi Linear (the model is already a hybrid).

## 8. Combination, and the verdict on 100 tok/s

**Most promising combination.** Items 1 + 2 + 3 + 4 together: a Q4_0 DFlash2 drafter at `w = 8`, a lossless width
controller, fused GDN verify/commit, running on a model whose active experts mostly stay resident (item 8's coding
profile, or the full model with item 6). Bytes per accepted token fall 1.6x-2.4x (section 2 table). Add item 5 for
1M.

**ESTIMATE of what each regime could reach** (inputs and caveats in section 2; none of these is a measurement):

| Regime | Measured today | Best-case estimate with the combination | What would have to be true |
|---|---:|---:|---|
| Full-quality IQ2 model, 32K, streamed experts | 14-15 tok/s | **18-26 tok/s** | expert-stream share of step <= 50%, `tau` >= 3.9 |
| Same, with union cap and cache-aware routing | 14-15 | at most 15% above the row above (union 4.81 -> 4.0 and fewer misses) | PPL delta <= 3% holds |
| Coding profile or REAP96-class resident model, 4K-32K | 41.7-44.2 (REAP96, no spec); 53.1 (MTP n=1) | **56-79 tok/s** (calibrated, `tau` 3.0-3.9) | acceptance against a 2-bit pruned target >= 3.0; quality gate fails for REAP96 as measured |
| 128K, full model | 11.85 | 17-21 (1.4-1.8x) | as row 1 |
| 1M, full model | 6.0-7.1 | **11-17** (1.8-2.4x fewer bytes if time tracks bytes); 20-30 only if KVQSA-64M and a batched indexer land and spill disappears (no measurement behind that range) | batched indexer scan, drafter fits beside a 1.4 GB indexer |

**Verdict.** A stable 100 tok/s single stream at 1M context with the full-quality model on this hardware is **not
plausible**. Three reasons, each from a number above. (1) The weights-only ceiling is 78.9 tok/s; only a bytes-per-token cut
of at least 21%, or more than one accepted token per weight read, passes it, and the host sits at 14-15 tok/s, 5.3x below
that ceiling, because experts stream over a 12.9 GB/s link. (2) Speculation amortizes only the 85.6% dense share; the
expert-union cost makes the streamed 14.4% worse per accepted token (1.23x at `w = 8`), so the full model's best case is
about 1.3-1.8x, not 7x. (3) At 1M the measured baseline is 6-7 tok/s, so 100 tok/s needs 14-16x and the byte arithmetic
tops out near 2.4x.

What is plausible: about 56-79 tok/s at 4K-32K on a *resident* pruned or profiled model if tau holds, with the quality gate
(PPL +9% to +23% at REAP128/96) the open question; about 18-26 tok/s for the full model at 32K; and 11-17 tok/s at 1M.
Aggregate throughput over several streams (PolyStrata 27.6 tok/s measured at 128K b4) is a different quantity and is the
more credible route to a "100 tok/s" headline, but it must be reported as swarm aggregate, never as single stream.
`CLAUDE.md` is right that 100 tok/s has never been measured; nothing in this sweep changes that.

## 9. Source ledger

65 WebFetch calls covering 63 distinct documents (62 usable; ProQuant PDF unreadable) and 35 WebSearch queries, all on
2026-12-21. "A" = arXiv abstract page, "H" = arXiv HTML full text (partly read; long pages were read to character
100,000 only), "P" = project or vendor page.

| S | URL | Read |
|---|---|---|
| S1 | arxiv.org/abs/2610.34440 | A |
| S2 | arxiv.org/abs/2609.22156 | A |
| S3 | arxiv.org/abs/2602.16052; arxiv.org/html/2602.16052v1 | A, H |
| S4 | arxiv.org/abs/2610.38981; arxiv.org/html/2610.38981 | A, H (to char 100,000) |
| S5 | arxiv.org/abs/2605.00342 | A |
| S6 | arxiv.org/abs/2607.24434 | A |
| S7 | arxiv.org/html/2506.20675v1 | H |
| S8 | arxiv.org/abs/2610.34721 | A |
| S9 | arxiv.org/abs/2603.09983 | A |
| S10 | arxiv.org/abs/2508.21706 | A |
| S11 | arxiv.org/abs/2511.14102 (page title: Specter; search listed the earlier title MoE-SpeQ) | A |
| S12 | arxiv.org/abs/2505.19645 | search snippet only |
| S13 | arxiv.org/abs/2602.06036; arxiv.org/html/2602.06036v1 | A, H |
| S14 | arxiv.org/abs/2604.12989 (DDTree; no numbers on page) | A |
| S15 | arxiv.org/abs/2503.01840 (EAGLE-3: up to 6.5x, 1.38x at batch 64 in SGLang [V]) | A |
| S16 | arxiv.org/abs/2411.04975 | A |
| S17 | arxiv.org/abs/2401.10774 | A |
| S18 | arxiv.org/abs/2403.00835 | A |
| S19 | huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash | P |
| S20 | github.com/ggml-org/llama.cpp/pull/22105 | P (to char 100,000) |
| S21 | huggingface.co/blog/ofirzaf/intel-dflash-ptl | P |
| S22 | rits.shanghai.nyu.edu/ai/luce-dflash-brings-2x-speculative-decoding-to-qwen3-6-27b-on-a-single-rtx-3090/ (2026-04-28) | P |
| S23 | huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | P |
| S24 | mindstudio.ai/blog/qwen4-35b-dflash2-speculative-decoding/ (2026-12-07) | P, flagged secondary |
| S25 | lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2 | P |
| S26 | dev.to/rosgluk/qwen-36-27b-and-35b-mtp-vs-standard-on-16gb-gpu-42jd (RTX 4080 16 GB, UD-IQ3_S; MTP max 1: 186 vs 146 tok/s at q8 KV, +27%; author calls it net negative at 16 GB because usable context collapses to 10-15K) | P |
| S27 | raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/mtp.md | P |
| S28 | forums.developer.nvidia.com/t/mtp-llama-cpp-a-look-at-qwen3-6-27b/370298 (DGX Spark; dense 27B Q4_K_M 13.1 -> 28.3 tok/s at c1; 35B MoE Q5_K_M "acceptance never above 70%") | P |
| S29 | arxiv.org/abs/2609.35188 (A10G, 2-token MTP: 1.91-2.19x throughput, mean acceptance 2.37-2.60; the dominant MTP GEMM was not faster than the AR GEMV) | A |
| S30 | arxiv.org/abs/2611.04055 | A |
| S31 | arxiv.org/abs/2608.20961 | A |
| S32 | arxiv.org/abs/2505.22618 | A |
| S33 | arxiv.org/abs/2602.00879 | A |
| S34 | arxiv.org/abs/2601.12979 | A |
| S35 | arxiv.org/abs/2411.01433 | A |
| S36 | arxiv.org/abs/2410.22134 | A |
| S37 | arxiv.org/abs/2603.19289 | A |
| S38 | arxiv.org/abs/2609.04895 | A |
| S39 | arxiv.org/abs/2412.00099 | A |
| S40 | arxiv.org/abs/2605.27081 | A |
| S41 | arxiv.org/abs/2512.12990 | A |
| S42 | arxiv.org/html/2510.13999v2 | H (to char 100,000) |
| S43 | arxiv.org/abs/2604.04356 | A |
| S44 | arxiv.org/html/2406.11235v4 | H (to char 100,000) |
| S45 | arxiv.org/abs/2602.11184 | A |
| S46 | arxiv.org/abs/2604.06798 (withdrawn) | A |
| S47 | arxiv.org/abs/2606.00079 | A |
| S48 | arxiv.org/pdf/2610.30779 | unreadable; metadata only |
| S49 | arxiv.org/abs/2310.16795 | A |
| S50 | arxiv.org/abs/2408.14690 | A |
| S51 | arxiv.org/html/2605.08575v1 | H (to char 100,000) |
| S52 | arxiv.org/abs/2404.16710 | A |
| S53 | arxiv.org/abs/2512.02556 | A |
| S54 | arxiv.org/abs/2603.28458 | A |
| S55 | arxiv.org/abs/2410.21465 | A |
| S56 | arxiv.org/abs/2510.26692 | A |
| S57 | arxiv.org/abs/2504.19874 | A |
| S58 | arxiv.org/abs/2504.11651 | A |
| S59 | arxiv.org/abs/2601.21198 | A |
| S60 | arxiv.org/abs/2611.27604 | A |
| S61 | madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/ | P |
| S62 | arxiv.org/abs/2603.06199 | A |
| S63 | arxiv.org/abs/2502.02789 | A |

**Seen only in search snippets, not fetched (leads; nothing above depends on them except where marked [S]):** MoESD
2505.19645; SP-MoE 2510.10302; SDAR 2510.06303; TEAM 2602.08404; TIDE 2605.20179; dInfer 2510.08666; DualSparse-MoE
2508.18376; BlockFFN 2507.08771; D2-MoE 2502.17298; MoEWeaver 2612.13719; dynamic expert clustering 2510.02345; KIVI
2402.02750; PowerInfer-2 2406.06282; Fate 2502.12224; PreScope 2509.23638; ExpertFlow 2410.17954; SpecMD 2602.03921;
ELDR 2607.00466; Paging the Experts 2609.29032; Ferry 2612.14885; STree 2505.14969; LumoTree 2609.23900; SpecLA
2607.16673; DForkTree 2611.12356; Multi-Future Drafting 2611.13017; FlexPrefill 2502.20766; RBS-Attention 2609.20971;
UniPrefill 2605.06221; QTIP follow-ups RoleQ 2610.21808 and CurveTQ 2610.09212; Prox 2607.27591; FreeKV 2505.13109;
llama.cpp PR #22673 (MTP) and issue #25116; Cloudflare Unweight blog. Note on one id inconsistency: the page for
arXiv:2603.09983 [S9] lists a v1 date of 2026-02-12, earlier than its id prefix implies; the date is quoted as the page gave it.

## 10. What was not done

- No measurement. No model, GPU or download was used, so every number tagged ESTIMATE is arithmetic from the inputs shown.
- The routing-union factor `f = 0.67` for a 256-expert model, the dense-kernel slowdown at width 8 (1.15), and the
  expert-stream share `s` are assumptions; section 7 item 1 replaces all three with measurements.
- The calibration point (REAP96, MTP n = 1: predicted 64.5, measured 53.1 tok/s) is one sample; the x0.83 factor is not
  a fitted constant.
- Long arXiv HTML pages were read to character 100,000 only (S4, S42, S44, S51); results beyond that were not seen.
