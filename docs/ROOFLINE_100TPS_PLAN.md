# Roofline and the 100 tok/s question

Date: 2026-12-21. Host: RTX 3050 6 GB (163.54 GB/s read peak), i5-12450HX, 15.71 GiB RAM
(31.57 GB/s STREAM), PCIe H2D 12.9 GB/s, NVMe. Research only: no GPU was used, no model was
loaded, nothing was downloaded. Every MipMoE number is quoted from a file under
`benchmarks/results/` or from a doc that cites one. Everything else is arithmetic with the
formula and inputs shown.

Labels: **[M: path]** measured on this host. **[V]** vendor or paper claim on other hardware, not
reproduced here. **ESTIMATE** arithmetic from stated inputs, not a measurement. **[R]** read from repo
files. **[API]** read from a Hugging Face API or `config.json` response fetched 2026-12-21.
**[I]** inference.

## 1. Verdict

1. **100 tok/s single-stream at 1M context is not reachable on this host with any verified lever,
   and the arithmetic leaves only a narrow, unproven path.** The best measured 1M single stream is
   6.0 tok/s (host KV tier, short prompt) and 8.6 tok/s (Mantissa, 46-token prompt); no run has a
   filled 1M context (sections 3.3, 5.5).
2. **No candidate model exceeds 100 tok/s single-stream without speculation, at any overhead
   observed anywhere.** The best weights-only ceiling at the kernel's 153 GB/s is 110-134 tok/s
   (LFM2.5-24B-A2B, a 24B model) and 90-110 (Qwen3-30B-A3B). Adding the per-token overhead that
   every engine pays, the best candidate reaches 80-92 tok/s at the lowest overhead derived from any
   vendor number and 52-57 tok/s at the overhead measured here (section 5.2).
3. **Speculation is the only route, and it needs a near-free drafter.** The embedded MTP head costs a
   fitted 9.2 ms per draft pass and cannot reach 100 at any draft length (it needs 5.8 accepted tokens
   per pass at n=3, where 4 is the maximum). A free drafter (n-gram, suffix) needs 2.4-3.0 accepted
   tokens per pass at n=3 on Qwen4 (60-75% of the window), more on small-dense models (section 5.3).
4. **100 tok/s aggregate (several streams) is arithmetically plausible at short context** for a fully
   VRAM-resident model: ESTIMATE 123 tok/s at 4 streams. It is a different claim from single-stream,
   it has not been measured, and it is not available at 1M because one 1M slot already holds 7.0 GiB
   of KV before tiering (section 5.4).
5. **The physical bound for unpruned Qwen4-35B-A3B at the current quantization is 92 tok/s** even if
   VRAM and host RAM were read in perfect balance (2.120 GB per token over 195.1 GB/s combined).
   100 tok/s needs fewer bytes per token (-22.9% at peak bandwidth, -27.7% at the kernel rate) or
   more than one token per weight pass. Every verified bytes lever misses that cut (section 5.1).
6. **The decisive term is per-token overhead, not bandwidth.** The resident Qwen4-REAP96 decode takes
   23.97 ms per token; its bytes need 13.86 ms at the measured 153 GB/s. About 10.1 ms is not memory
   traffic. The 100 tok/s budget is 10 ms in total. A vendor engine on a faster host implies at most
   4.1 ms [V + ESTIMATE]. Measuring where this host's 10 ms goes needs the GPU and was not done here.
7. **A vendor claim exists that Qwen3.6-35B-A3B UD-Q2_K_XL writes 123 tok/s on an 8 GB / 256 GB/s
   laptop card with 32 GB RAM** [V: `tools/polystrata/docs/models/qwen36.md`]. Scaled linearly by
   bandwidth to this host that is 79 tok/s (ESTIMATE); 6 GB VRAM and 16 GB RAM make even that
   optimistic. It is the best evidence that 60-80 tok/s on a Qwen3.6-class model is an engineering
   target here, and it is not 100. Testing it is the cheapest decisive experiment (section 8).

## 2. Inputs, and two corrections to older docs

| Constant | Value | Source |
|---|---|---|
| VRAM read peak | 163.54 GB/s | CLAUDE.md, [M: `cuda_kernel_v3_latest.json` stream_peak 163.36] |
| Best GEMV kernel | 153.02 GB/s = 93.6% of peak | [M: `cuda_kernel_v3_latest.json`]; CLAUDE.md rounds to 93.7% |
| Host RAM | 31.57 GB/s STREAM | CLAUDE.md |
| PCIe H2D | 12.9 GB/s | CLAUDE.md |
| Repacked AVX2 expert GEMV | 26.18 GB/s | CLAUDE.md (`engine/kernels/repack_vnni`) |
| Qwen4-35B-A3B active bytes per token | 2,120,256,128 B = 2022.0 MiB = **2.120 GB** | [M: `p0_byte_audit.json`, sum of `bytes_per_token`] |
| of which dense + shared experts (every token) | 1.811 GB (85%) | same: lm_head 0.350, DeltaNet 0.920, QSA 0.319, router 0.086, shared experts 0.136 |
| of which routed experts | 0.305 GB (14%) | same |
| 1M indexer scan | 1440 MiB per token | same |

**Correction 1.** The repo says "2.02 GB per token". The audit sums to 2022.0 MiB, which is
2.120 GB. The 2.02 figure is the MiB number relabelled. The ceiling at 163.54 GB/s is 77.1 tok/s,
not the ~79 quoted in `SESSION_HANDOFF.md` and `LESSONS_FROM_THE_ROOFLINE.md` (that one uses a
2.0723 GB figure from `PHASE0_EXECUTION_LOG.md` that is not reconciled with the audit). The needed
cut for 100 tok/s is 22.9%, not "about 21%".

**Correction 2.** `SCALING_35B_TO_378B.md` and `PHYSICS_TARGET_ANALYSIS.md` price an A3B model at
3B active parameters times the expert bit width (0.75-1.4 GB). The byte audit shows why that is wrong
for the Unsloth dynamic quants: the dense tensors are stored at about 5.5-8.6 bits (lm_head 5.50 bpw,
DeltaNet projections about 7.3 bpw, shared experts about 8.6 bpw, from config dimensions) and are 85% of
the bytes read. Routed experts are 2.43 bpw (305,135,616 B x 8 / 1.0066e9 parameters). Compressing
experts further cannot move the roofline much; the dense tensors are the target.

## 3. Roofline tables

### 3.1 Short-context decode

Formulas, ESTIMATE for every row except Qwen4:

    bytes/token = (dense_params x b_dense + active_expert_params x b_expert) / 8
    b_expert = 2.4 bpw (Qwen4 measured 2.43 for UD-IQ2_XXS; MXFP4 = 4.25 for gpt-oss)
    b_dense  = 5.5 to 7.5 bpw (Qwen4 measured 5.50 lm_head, about 7.3 DeltaNet); 8.5 to 16 for gpt-oss
    time/token = bytes / 153.02 GB/s + T0,   T0 = per-token overhead = a x layer applications
    a = 0.2525 ms per layer measured here (10.1 ms / 40 layers, section 5.2)
    a = 0.0854 ms per layer, upper bound derived from a vendor run on a faster host (section 5.2)

`dense_params` and `active_expert_params` come from each model's `config.json` [API]; the formulas
reproduce the published total parameter count within 4% for every row (Kimi-Linear 49.1B, LFM2.5
24.0B, Qwen3-30B 30.5B, gpt-oss 20.9B). Inkling counts three applications of its 12 core layers.

| Model (smallest GGUF quant, [API] size) | Total / active params | Bytes per token | tok/s at 163.54 | at kernel 153.02 | + T0 measured here | + T0 vendor-derived |
|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** UD-IQ2_XXS (21.79 GiB, 10.7 GiB of it PLE table not read) | 35B / 3.0B (name) | **2.120 GB [M]** | **77.1** | 72.2 | 42 (41.7 measured on REAP96) | 58 |
| Qwen3.6-35B-A3B UD-IQ2_XXS (10.02 GiB) | 35.95B / 3.0B | 2.12 (identical `config.json` dims to Qwen4; taken from its audit) | 77 | 72 | 42 | 58 |
| Inkling-2-Mini UD-IQ2_XXS (7.90 GiB) | 26.4B / 5.4B at 3 passes [V card] | 1.87-2.22 | 74-87 | 69-82 | 38-41 | 54-61 |
| Nemotron-3.5-Lightning-30B-A3B UD-IQ2_XXS (18.09 GiB) | 31.6B / ~3B | 1.68-2.15 | 76-97 | 71-91 | 37-41 | 54-65 |
| Qwen3-30B-A3B-Instruct-2507 UD-IQ2_XXS (9.63 GiB) | 30.5B / ~3B | 1.39-1.70 | 96-118 | 90-110 | 43-47 | 66-76 |
| GLM-4.7-Flash UD-IQ2_XXS (9.79 GiB) | 31.2B / ~3.6B (config) | 1.79-2.25 | 73-92 | 68-86 | 38-42 | 53-64 |
| Kimi-Linear-48B-A3B IQ2_XXS (11.30 GiB) | 49.1B / ~3.1B | 1.57-1.98 | 83-104 | 77-98 | 51-59 | 66-80 |
| LFM2.5-24B-A2B UD-IQ2_XXS (6.96 GiB) | 24.0B / ~2.5B | 1.14-1.40 | 117-144 | 110-134 | 52-57 | 80-92 |
| Trinity-Mini IQ2_XXS (6.11 GiB) | 26.1B / ~2.9B | 1.38-1.72 | 95-118 | 89-111 | 52-58 | 72-85 |
| Gemma4-26B-A4B UD-IQ2_XXS (9.24 GiB) | 25.8B / ~3.8B | 2.07-2.66 | 61-79 | 58-74 | 40-47 | 50-62 |
| gpt-oss-20b MXFP4 (11.28 GiB) | 20.9B / ~3.6B | 2.57-3.71 | 44-64 | 41-60 | 33-44 | 38-53 |

T0 per row (measured-here / vendor-derived, ms): Qwen4 10.1 / 3.4; Inkling 12.1 / 4.1; Nemotron
13.1 / 4.4; Qwen3-30B 12.1 / 4.1; GLM 11.9 / 4.0; Kimi 6.8 / 2.3; LFM2.5 10.1 / 3.4; Trinity 8.1 /
2.7; Gemma4 7.6 / 2.6; gpt-oss 6.1 / 2.0. Scaling T0 by layer count is an assumption.

Inkling dense parameters (attention 24 layers x 18.9M, applied 48 times, plus the 0.463B output head)
are 1.384B; routed active parameters 48 x 8 x 7.96M = 3.06B. This agrees with the model card: each
extra pass adds about 1.0B (12 layers x 83M) and the card's 3.4B and 5.4B include the embedding
lookup (0.46B) and the vision tower, which a text decode does not read [V card, API config; the
attribution of the 0.46B and the vision tower is my reading].

Not a candidate: DeepSeek-V4.1-Flash (763B tensors, GGUF shards of 150-195 GiB), Nemotron-3.5-Bolt
74B-A9B, Granite-4.2-30B (dense: `config.json` has no experts), Muse-Glimmer-1.5-30B (dense, per
the registry).

### 3.2 Which models can exceed 100 tok/s single-stream

- **Without speculation: none.** The kernel-rate ceiling clears 100 only for LFM2.5-24B-A2B
  (110-134); Qwen3-30B-A3B (90-110) and Trinity-Mini (89-111) clear it only at the low-byte end of
  the band. Once T0 is added, the best row is LFM2.5 at 80-92 tok/s (vendor-derived T0, low-byte end)
  and 52-57 (T0 measured here). Qwen4, Qwen3.6, Inkling, Nemotron, GLM, Gemma4, gpt-oss and
  Kimi-Linear cannot reach 100 without speculation under any assumption in the table.
- **With speculation and every active weight in VRAM**, section 5.3 gives the accepted tokens per
  verify pass needed for 100. At the lowest overhead: LFM2.5 1.9, Trinity-Mini 2.1, Kimi-Linear 2.2,
  Qwen4/Qwen3.6 2.3, Qwen3-30B 2.4, Nemotron 2.4, Gemma4 2.5, GLM 2.6, **Inkling 3.3** (n=3). At this
  host's measured overhead: Kimi 2.7, Trinity 2.6, LFM2.5 2.6, Qwen4 3.0, Qwen3-30B 3.2, Nemotron 3.3,
  GLM 3.4, Gemma4 3.0, **Inkling 4.1 of a maximum 4**. Inkling is the worst candidate for speculation:
  128 experts with top-8 and a small dense share make the expert-union penalty large.
- **The residency requirement removes most of these.** No candidate file fits in about 5.2 GiB of
  usable VRAM (section 3.4). Pruned or very low-bit variants of the 24-26B models (6.1-7.0 GiB) are
  the closest; none has been run here.

Five of the models in the table are below the 30B target (Inkling 26.4B, LFM2.5 24.0B, Trinity-Mini
26.1B, Gemma4 25.8B, gpt-oss 20.9B). Among 30B+ sparse models only Qwen3-30B-A3B has a band that touches
100 at the kernel rate, and Kimi-Linear (49B, 1M native context, seven KV-bearing layers) is the only
30B+ model with a small 1M KV.

### 3.3 Context length 1M

KV bytes at 1M tokens from each `config.json` [API], q4_0 K and V (0.5625 B/element), ESTIMATE.
"Host scan ceiling" assumes dense attention reads the whole KV every token from host RAM at
31.57 GB/s. Qwen4 is different: it has a sparse selector (QSA) and its own measured numbers.

| Model | Native context [API] | KV-bearing layers | KV per token (q4_0) | KV at 1M | Host scan ceiling |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | 1,048,576 | 10 QSA of 40 | 576 B/layer | **5760 MiB attention + 1440 MiB indexer + 63 MiB state [M: `p0_byte_audit.json`]** | indexer scan 1440 MiB/token: 9.2 ms in VRAM, 47.8 ms host, 117 ms over PCIe |
| Inkling-2-Mini | 1,048,576 | 4 global layers, applied 4 to 8 times | 1152 B per application | 4.5 GiB if the 3 passes share KV, 9.0 GiB if each application keeps its own (not verified) | 6.5 or 3.3 tok/s |
| Kimi-Linear-48B-A3B | 1,048,576 | 7 MLA of 27 (rest linear) | 324 B/layer (576 elements, if the MLA latent is quantized) | 2.2 GiB | 13.3 tok/s |
| Nemotron-3.5-Lightning | 262,144 | 6 of 52 | 288 B/layer | 1.7 GiB | 17.4 tok/s (beyond native context) |
| LFM2.5-24B-A2B | 131,072 | 10 of 40 | 576 B/layer | 5.6 GiB | 5.2 tok/s (beyond native context) |
| Trinity-Mini | 131,072 | 8 full of 32 | 576 B/layer | 4.5 GiB | 6.5 tok/s (beyond native context) |
| Qwen3-30B-A3B | 262,144 | 48 of 48 | 576 B/layer | 27.0 GiB | 1.1 tok/s; does not fit in host RAM |
| GLM-4.7-Flash | 202,752 | 47 MLA | 324 B/layer | 14.9 GiB | 2.0 tok/s; does not fit beside the weights |
| gpt-oss-20b | 131,072 | 12 full of 24 | 576 B/layer | 6.7 GiB | 4.4 tok/s (beyond native context) |

What this shows:

- **Any model whose attention layers read the whole KV is capped by KV bandwidth at 1M**, between 1.1
  and 17 tok/s from host RAM. The KV cannot live in 6 GB VRAM beside the weights for any candidate.
- **Only a sparse selector or a very small KV can raise that cap.** Qwen4's QSA reads 11.25 MiB per
  token of selected KV but must scan 1440 MiB of indexer keys. The KVQSA pooled index is 64.0002 MiB
  at 1M tokens [M: `w2_kvqsa_64m.json`, `docs/KVQSA_REA.md`]; recall against the real indexer
  keys is unmeasured (BLOCKED: the layer tap does not expose them). If it held, the 1M-specific cost
  per token would be about 64 MiB (0.4 ms in VRAM) plus an 11 MiB gather (0.9 ms over PCIe).
- **Only three models declare 1M native context in their config: Qwen4, Inkling, Kimi-Linear.**
  Inkling's 1M retrieval depends on looping: the variable-loop research model scores 20.6%, 49.7%,
  72.3% on 8-needle MRCR at 512K-1M with 1, 2, 3 passes [V: TML-d24-varloop-research card].
- **No row is a filled-context measurement.** The 1M numbers in this repo (6.0 and 8.6 tok/s) were
  taken with a server configured for 1,048,576 tokens and a 46- to 254-token prompt. The indexer
  scan covers only occupied entries, so a short prompt does not pay the 1440 MiB/token. Cold prefill
  is 41.47 tok/s [M: `persistent_prefix_latest.json`]; 1,048,576 / 41.47 = 25,300 s = 7.0 h
  (ESTIMATE, extrapolated from one 4,742-token run). Resident REAP96 prefill measured 318.6 tok/s
  at 254 tokens [M: `bench_reap_vram_reap96_mtp1.json`], which is still 55 minutes for 1M tokens
  at an unmeasured depth.

### 3.4 Memory fit

Usable VRAM is about 5.2 GiB: peak dedicated memory was 5385-5987 MiB of 6144 MiB across the REAP96
runs [M: `bench_reap_vram_reap96_ctx.json`]. Host RAM is 15.71 GiB with about 12 GiB for weights and
KV by the registry's fit rule (16 GB minus about 4 GiB for the OS); free RAM fell to 0.15 GB in a 128K
run [M: `llama_128k_sustained.json`].

| Candidate quant | File (GiB) [API] | Resident share in 5.2 GiB | Class by registry rule |
|---|---|---|---|
| Qwen4 REAP96 UD-IQ2_XXS (local) | 4979 MiB on device [M] | 100% | resident, runs [M] |
| Trinity-Mini IQ2_XXS | 6.11 | 85% | gpu+ram |
| LFM2.5-24B-A2B UD-IQ2_XXS | 6.96 | 75% | gpu+ram |
| Inkling-2-Mini UD-IQ1_S / UD-IQ2_XXS | 7.23 / 7.90 | 72% / 66% | gpu+ram |
| GLM-4.7-Flash REAP-23B UD-IQ2_XXS | 7.67 | 68% | gpu+ram |
| Qwen3-30B-A3B-2507 UD-IQ2_XXS | 9.63 | 54% | gpu+ram |
| Kimi-Linear IQ1_S / IQ2_XXS | 9.77 / 11.30 | 53% / 46% | gpu+ram |
| Nemotron-3.5-Lightning UD-IQ2_XXS | 18.09 | 29% | ssd-paged (18 GiB limit) |

Nothing except the pruned Qwen4 fits in VRAM. Every other candidate streams some experts, and a
streamed expert costs host bandwidth (26.18 GB/s CPU, 12.9 GB/s PCIe) or a cache miss. Misses scale
with `(1 - hit rate) x active expert bytes`. Measured expert-cache hit rates here were 22.8% to 68%
[M: `backend_shootout.json`, `moe_cache_sweep_latest.json`], too low to keep a candidate near its
VRAM roofline.

## 4. Measured anchors

### 4.1 Resident pruned Qwen4

REAP96: 96 of 256 experts per layer, 4978.81 MiB on device, all 42 layers offloaded. These are the
only fully VRAM-resident decode numbers on this host. **The REAP96 variant failed the quality gate:
perplexity +23.29%, one of three coding cases passed** (REAP128: +9.42%)
[`docs/RESEARCH_PLAN_1M_100TPS.md`, citing `VERIFICATION_EVIDENCE.json`]. The speed rows are not a
deliverable; they show what residency buys.

| Config (128 output tokens, q4_0 KV, single run each) | Server decode tok/s | Draft acceptance | Shared GPU growth | Artifact |
|---|---|---|---|---|
| ctx 4096, no spec, CUDA graphs on | 41.72 | | 178 MiB | `bench_reap_vram_reap96_ctx.json` |
| ctx 4096, no spec, graphs off | 30.17 | | 37 MiB | `bench_reap_vram_reap96_nographs.json` |
| ctx 32768, no spec | 44.18 | | 129 MiB | `bench_reap_vram_reap96_ctx.json` |
| ctx 131072, no spec | 25.90 | | 837 MiB | same |
| ctx 131072 (file `bench_reap_vram_reap96_nkvo_1m.json`, a KV-on-host run by its name) | 11.29 | | 116 MiB | same |
| ctx 1,048,576, same file, short prompt | 2.48 server / 2.23 wall | | 4589 MiB | same |
| ctx 4096, MTP n=1 | **53.14** | 0.868 (59 of 68), mean length 1.87 | 157 MiB | `bench_reap_vram_reap96_mtp1.json` |
| ctx 4096, MTP n=2 / n=3 / n=4 | 40.2 / 45.0 / 39.1 | 0.728 / 0.412 / 0.309 | 142 / 175 / 0 MiB | `bench_reap_vram_reap96_spec.json` |
| ctx 4096, ngram-map-k n=2..4 | 41.5-42.9 | the n=3 log shows 0 drafts generated | | `bench_reap_vram_reap96_spec.json` |

Run-to-run variance is +/-20% (CLAUDE.md); each row is one run of 128 tokens, so differences under
20% are not evidence. The MTP n=2..4 rows are inside that noise band around the 41.7 baseline.

### 4.2 Unpruned Qwen4 and the swarm

11.85 tok/s at 128K [M: `llama_128k_sustained.json`]. 6.024 tok/s client-side at 1M with the host KV
tier, needle recalled [M: `measure_1m_kvtier_needle_check.json`]. Mantissa 8.6 tok/s at 1M with a
46-token prompt [M: `backend_shootout.json` `mantissa_1m`]. PolyStrata 4-slot aggregate medians 24.62 /
18.30 / 7.61 tok/s client at 32K / 64K / 128K, single-stream medians 13.75 / 14.76 / 15.78 [M:
`polystrata_fast_coding.json`, 3 runs each, 128K swarm touched the pagefile].

### 4.3 Vendor numbers on other hardware

All [V], from the PolyStrata docs shipped under `tools/polystrata/` [R]. Not reproduced here; none is
a MipMoE claim.

| Model and quant | Hardware | Writes (short chat, 30-32K prompt in context) | Note |
|---|---|---|---|
| Qwen3.6-35B-A3B UD-Q2_K_XL | RTX 4070 Laptop 8 GB, i7-14700HX, 32 GB RAM | 123-124 tok/s | experts that do not fit run on the CPU; default engine settings (this repo's PolyStrata runs log MTP window 8 as the default) |
| Qwen3.6-35B-A3B UD-Q3_K_M / UD-Q4_K_M | same | 94-100 / 82-86 tok/s | same |
| LFM2.5-24B-A2B UD-Q3_K_XL / UD-Q4_K_XL | same | 88 / 70-73 tok/s | |
| Inkling-2-Mini UD-Q4_K_XL, no drafter | RTX 4090 D 24 GB, all experts in VRAM | 140.6 tok/s | `docs/models/inkling.md` |
| Inkling-2-Mini UD-Q4_K_XL, DFlash2 drafter | same | 219.6 tok/s (1.56x) | GSQ-RCO IQ3_S: 151.5 to 255.2 (1.68x) |
| Inkling-2-Mini UD-Q4_K_XL, llama.cpp | RTX 5090 | 82-83 tok/s vs 111-112 for PolyStrata | same page |

Two things follow. First, the laptop is 1.57x this host's bandwidth if its published 256 GB/s is right
(from the card's spec, not verified here); 123 x 163.54 / 256 = 78.6 tok/s ESTIMATE for the same engine
and residency, which this host does not have (6 GB, 16 GB RAM). Second, the Inkling 4090 D no-draft
row is 7.1 ms per token, which sets the upper bound on overhead used in section 5.2.

## 5. Path to 100 tok/s

### 5.1 Bytes per token

Target for the unpruned Qwen4 audit (2.1203 GB):

| Per-token overhead T0 | Bytes allowed for 100 tok/s at 153.02 GB/s | Cut needed |
|---|---|---|
| 0 (peak bandwidth, 163.54 GB/s) | 1.635 GB | 22.9% |
| 0 (kernel rate) | 1.532 GB | 27.7% |
| 3.4 ms (vendor-derived, 40 layers) | 1.01 GB | 52% |
| 10.1 ms (measured here) | none: overhead alone exceeds 10 ms | impossible |

Verified levers against the first two rows, all weights-only:

| Lever | Bytes effect | Status |
|---|---|---|
| Sensitivity-guided dense requant | -11.4% of dense = -0.21 GB = -9.7% of total | PPL +7.16% vs 3.0% gate [M: `m18_sensitivity_allocation.json`] |
| Uniform dense requant | -48% of dense | PPL +25.5% [M: `ppl_dense_requant_im.log`] |
| Gate-first neuron culling, keep 0.6 | -26.7% of expert bytes = -0.081 GB = -3.8% of total | cos 0.988 on layer 0 only [M: `exp_gate_first_culling_real_qwen4.json`] |
| REAP / domain pruning | none (top-8 still read); changes footprint | REAP96 PPL +23%; DCEP layer 0 only |
| CASE expert skipping, LM-head shortlist, dtANS, SLBF | none usable | closed levers |

Stacking the two gated bytes levers gives -13.5% (1.83 GB, 89 tok/s at peak, 84 at the kernel rate).
They do not reach -27.7%, and the first fails its quality gate. Weights alone do not get there.

Two-pipe bound (ESTIMATE): even placing the dense tensors in VRAM and the experts in host RAM and
reading both at once, throughput is at most (163.54 + 31.57) GB/s / 2.1203 GB = **92 tok/s**.
Adding PCIe (which draws on the same DRAM) gives 98. The unpruned model at this quantization cannot
reach 100 single-stream without cutting bytes or verifying more than one token per pass.

### 5.2 The per-token overhead T0

Measured on the resident Qwen4-REAP96 at 4K: 1000 / 41.72 = 23.97 ms per token. Memory traffic at
the kernel rate is 2.1203 GB / 153.02 GB/s = 13.86 ms. **T0 = 10.1 ms is not traffic.** CUDA graphs
already recover 9.6 ms of it (30.17 to 41.72 tok/s [M: `bench_reap_vram_reap96_nographs.json`]). It
is spread over about 40 layers of small kernels, router, DeltaNet recurrence and sampling; no artifact
in the repo accounts for it. Equivalent engine efficiency: 13.86 / 23.97 = 0.541 at 4K (0.573 at 32K).

Vendor-derived bound: Inkling UD-Q4_K_XL without a drafter on the 4090 D writes 140.6 tok/s = 7.11 ms
[V]. Its bytes are about 2.84 GB (ESTIMATE: experts 4.5 bpw, dense 6.5 bpw), 3.0 ms at 943 GB/s
(93.6% of 1008 GB/s, assumed). T0 is therefore at most 4.1 ms for 48 layer-applications, 0.085 ms per
layer, a third of the per-layer overhead measured here (0.253 ms). Overhead depends on the engine and
the CPU driving it, not only on the GPU.

Budget at 100 tok/s is 10 ms. At T0 = 4.1 ms, 5.9 ms remain for traffic, which is 0.90 GB at
153.02 GB/s: below every candidate (best 1.14 GB). Without speculation the question is closed; with
speculation T0 is amortized over every accepted token in the window.

### 5.3 Accepted tokens per pass

Cycle time for a verify window of k = n + 1 tokens, one weight read per window:

    cycle  = T0 + (D + E_u(k)) / 153.02 GB/s + n * t_draft
    D      = dense + shared bytes read once for the window (Qwen4 1.811 GB)
    E_u(k) = E * U(k) / t,   U(k) = N * (1 - (1 - t/N)^k) unique experts per layer,
             E = routed bytes for one token (Qwen4 0.305 GB), N experts, t active per token
    tok/s  = A / cycle                    A = tokens kept per cycle

For Qwen4's N = 256, t = 8, U(k)/(tk) is 0.98 at k=2 and 0.95 at k=4, so verified tokens each re-read
about one token's worth of experts: **speculation on an MoE reads the experts again for every verified
token.** It amortizes T0 and the dense bytes only.

Fit to the one measured pair (baseline 23.97 ms, MTP n=1 cycle 1.868 / 53.14 = 35.15 ms): the verify
window takes 25.92 ms, so one MTP draft pass costs `t_draft` = 9.23 ms (0.41 GB of bytes, 2.7 ms, plus
about 6.5 ms of its own overhead). This is a fit, not a validation. It predicts 53, 39 and 33 tok/s
for n=2, 3, 4 against measured 40.2, 45.0 and 39.1 (single runs): 32% high, 14% low, 17% low. One data
point fits; the rest do not discriminate.

Maximum speedup at 100% acceptance with the MTP-like drafter (t_draft = 9.23 ms): n=1 1.36x, n=3
1.66x, n=7 1.87x. Reaching 100 from 41.7 needs 2.4x, so **no drafter of this cost reaches it**: it
would need A = 3.52 (n=1, max 2), 5.76 (n=3, max 4), 10.25 (n=7, max 8).

Accepted tokens per cycle A needed for 100 tok/s, Qwen4 resident, a free drafter (cycle / 10 ms):

| T0 | n=1 (max 2) | n=2 (max 3) | n=3 (max 4) | n=5 (max 6) | n=7 (max 8) |
|---|---|---|---|---|---|
| 10.1 ms (measured here) | 2.59 | 2.79 | 2.99 | 3.39 | 3.79 |
| 4.1 ms (vendor-derived scale) | 1.99 | 2.19 | 2.39 | 2.79 | 3.19 |
| 2.0 ms | 1.78 | 1.98 | 2.18 | 2.58 | 2.98 |

T0 = 4.1 ms is the vendor bound for 48 layer-applications; scaled to Qwen4's 40 layers it is 3.4 ms
(A = 2.29 at n=3, as in the per-model table below). So at this host's overhead the drafter must keep 75% of a 4-token window (n=3) or 47% of an
8-token window (n=7). Acceptance that high exists only on copy-heavy output: code edits, structured
JSON, repeated context. The suffix drafter costs 0.107 us per query [M: `suffix_drafter_test.log`] but
has no acceptance measurement on real decode; the n-gram run in 4.1 drafted nothing. `p0_byte_audit.json`
gives the same order (3.595 accepted tokens per step, serial tier model).

Per-model A needed at n=3 and n=7, free drafter, every active weight resident, T0 measured-here /
vendor-derived (ESTIMATE, formulas above with each model's `N`, `t`, `D`, `E` from `config.json`):

| Model | A, n=3 (max 4) | A, n=7 (max 8) |
|---|---|---|
| LFM2.5-24B-A2B | 2.58 / 1.91 | 3.37 / 2.70 |
| Trinity-Mini | 2.60 / 2.07 | 3.44 / 2.90 |
| Kimi-Linear-48B-A3B | 2.65 / 2.20 | 3.63 / 3.17 |
| Qwen4, Qwen3.6 | 2.95 / 2.29 | 3.62 / 2.96 |
| Gemma4-26B-A4B | 3.04 / 2.54 | 3.83 / 3.33 |
| Qwen3-30B-A3B | 3.16 / 2.36 | 4.16 / 3.36 |
| Nemotron-3.5-Lightning | 3.30 / 2.43 | 4.13 / 3.26 |
| GLM-4.7-Flash | 3.40 / 2.62 | 4.36 / 3.58 |
| **Inkling-2-Mini** | **4.13 / 3.33** | **5.82 / 5.02** |

With the DSpark block drafter (one pass proposes up to 7 tokens; draft cost modelled as 0.75 GB of
bytes plus 30% of a layer-pass overhead), Inkling's speedup at 100% acceptance is 1.7x / 2.0x / 3.0x
at n=2 / 3 / 7 on this host's overhead (1.5x / 1.75x / 2.4x at the vendor-derived overhead). But 100
tok/s needs A of 4.4 / 4.9 / 6.6 on this host (3.4 / 3.9 / 5.6 at the vendor-derived overhead), so n=2
and n=3 cannot supply it (maxima 3 and 4): Inkling needs the 7-token block and 70-83% acceptance. The
model card says Unsloth Studio uses n=2 because it measured fastest at default sampling [V:
`unsloth/Inkling-2-Mini-GGUF` `dspark/README.md`]. The vendor's 4090 D rows show the drafter doing
1.56-1.68x (section 4.3); with T0 about 4 ms and every expert in VRAM the same arithmetic gives about
3.3 kept tokens per cycle, the same order.

### 5.4 Aggregate (swarm) throughput

ESTIMATE for a fully VRAM-resident Qwen4-class model at short context, B streams in one batch, uniform
routing over 96 resident experts, dense bytes read once per step, T0 scaled to the same measured
efficiency (0.541):

    unique experts per layer U = 96 * (1 - (88/96)^B)          expert slot = 0.953 MB (305 MB / 320)
    step bytes = 1.811 GB + 40 * U * 0.953 MB
    aggregate  = B * 163.54 / step bytes   (peak)     times 0.541 (measured efficiency)

| B | Step bytes | Peak | At 0.541 | Per stream at 0.541 |
|---|---|---|---|---|
| 1 | 2.116 GB | 77 | 42 | 42 |
| 2 | 2.396 GB | 137 | 74 | 37 |
| 4 | 2.887 GB | 227 | **123** | 31 |
| 8 | 3.646 GB | 359 | 194 | 24 |

Using one multiplicative efficiency for a batch step overstates the loss relative to the additive T0
of 5.2 (T0 is paid once per step, not per stream), so these figures are conservative. Why this is not
the single-stream claim: the aggregate sums independent users, each stream is slower than a lone
stream would be at the same context, and the estimate assumes zero KV traffic. Measured aggregates:
PolyStrata 4-slot client medians 24.62 (32K), 18.30 (64K), 7.61 (128K) tok/s on the unpruned model
with expert streaming [M: `polystrata_fast_coding.json`]; llama.cpp 4 slots 3.34 aggregate vs 7.54
single at 128K and 1.51 at 1M [M: `swarm_aggregate_128k.json`, `swarm_aggregate_1m_tier.json`]. The best
measured median is 24.62, so a 100 tok/s aggregate is a 4.1x gap. The estimate above has never been run
with batching on the resident model.

At 1M the slots do not multiply. One 1M slot holds 5760 MiB attention KV + 1440 MiB indexer = 7.0 GiB
before the 63 MiB state. With the host KV tier on, the whole process held 5953 MiB of private memory
at 1M [M: `ASTRA_BUILD_LEDGER.json` M15c]; whether a second slot's tiered KV fits in the remaining host
RAM was not measured, and without the tier each slot is 7.0 GiB. Treat aggregate at 1M as a one-slot
number.

### 5.5 The 1M tax and prefill

Per-token cost that exists only because the context is long (Qwen4, ESTIMATE from the audit):

| Component | Bytes | VRAM 163.54 GB/s | Host 31.57 GB/s | PCIe 12.9 GB/s |
|---|---|---|---|---|
| Indexer scan, as built | 1440 MiB | 9.2 ms | 47.8 ms | 117 ms |
| KVQSA pooled index (prototype, unvalidated) | 64 MiB | 0.41 ms | 2.1 ms | 5.2 ms |
| Sparse attention gather | 11.25 MiB | | | 0.9 ms |
| Recurrent state | 63 MiB | | | |

The measured 1M single streams (6.0 to 8.6 tok/s, 116-167 ms per token) used short prompts, so they
do not include a full-length indexer scan, and no artifact isolates what dominates them [I]. If the
pooled index passed a recall test and stayed in VRAM (the resident REAP model has about 0.4-0.8 GiB of
headroom, so it fits), the 1M tax falls to about 1.3 ms and 1M decode would sit near the 4K number.
That is the only route by which "at 1M" and "fast" can both be true, and it hinges on one unmeasured
quantity (recall on real keys).

Prefill makes a filled 1M context a day-scale event on first use (7.0 h at the cold rate, 55 min at the
best resident rate, both unmeasured at depth). Persistent prefix reuse is the only measured relief
(114.3 s to 5.95 s on a 4,769-token prompt [M: `persistent_prefix_latest.json`]).

### 5.6 Routes to 100, one table

| Route to 100 | What must hold | Status |
|---|---|---|
| Single stream, short context, resident Qwen4-class | a free drafter keeping 2.4-3.0 of 4 tokens, or T0 cut and 1.3x spec | acceptance unmeasured; T0 unaccounted |
| Single stream, a lower-byte model (LFM2.5, Qwen3-30B, Trinity) | resident experts, free drafter keeping 1.9-3.2 of 4, 2-bit quality | 24-30B, residency and quality unmeasured |
| Aggregate, 4+ streams, short context | resident model, batching with shared dense read | arithmetic 123 tok/s; unmeasured |
| Single stream at filled 1M | pooled index recall plus the above | recall BLOCKED; 7 h prefill |

## 6. README wording at each level

Rules from CLAUDE.md apply: median of at least 3 runs, VRAM and shared-GPU and RAM and pagefile
beside every tok/s, the artifact path, single-stream and swarm kept separate. Use only the sentence
for the level that has been measured.

| Level | Measured fact required | Permitted sentence |
|---|---|---|
| 0 (today) | `llama_128k_sustained.json`, `measure_1m_kvtier_needle_check.json` | "Qwen4-35B-A3B UD-IQ2_XXS on an RTX 3050 6 GB: 11.85 tok/s single stream at 128K context. A server configured for 1M context decodes at about 6 tok/s with the host KV tier, measured with a short prompt; a filled 1M context has not been measured." |
| 1 (swarm) | `polystrata_fast_coding.json` medians | "PolyStrata, 4 slots, 32K context: 24.6 tok/s aggregate (client-side median of 3), 13.8 tok/s single stream." |
| 2 (resident, any quality) | a resident variant plus its PPL and coding-case result | "A 96-expert pruned variant runs 41.7 tok/s at 4K context, fully VRAM-resident. It fails the quality gate (PPL +23%)." Never without the second sentence. |
| 3 (>= 50 single stream, quality gated) | median of 3, quality gate passed, context stated | "X tok/s single stream at 4K-32K, model, quant, PPL delta, needle result." |
| 4 (>= 100 aggregate) | batched run, per-stream rate, context, slots | "100+ tok/s aggregate across N concurrent streams at C context; each stream runs R tok/s. This is not single-stream throughput." |
| 5 (>= 100 single) | median of 3, context, quality gate | "100 tok/s single stream at C context." State C. |
| 6 (1M) | a run with a filled 1M context, needle recall, prefill time | "1M context at X tok/s, prefill T." Do not combine a speed measured on a short prompt with the words "1M context" without the prompt length. |

Do not write "100 tok/s at 1M" under any measured level in this document. The nearest measured
statement is level 0. Vendor numbers (section 4.3) may be quoted only as vendor numbers on named
hardware.

## 7. Streaming-compression proposals, ranked

Not in `CLAUDE.md` closed levers, not in `docs/REA_SYNTHESIS.md`, `HYPER_SPARSE_DISCOVERY_REPORT.md`,
`RESEARCH_PLAN_1M_100TPS.md`, `DEPTH_FLUX_STUDY.md`. Profile key: **C8** CPU-only 8 GB,
**G4** 4 GB GPU, **G6** 6 GB GPU (this host), **G8-12** 8-12 GB GPU. The quality gate everywhere
is perplexity within +3% and needle recall preserved. Byte savings do not touch T0, so each is worth
the traffic share of the step: 13.9 of 24.0 ms on the resident Qwen4 here, and a larger share once T0
is cut.

| Rank | Proposal | Bytes effect | Effort | Profiles |
|---|---|---|---|---|
| 1 | Input-activation sparse GEMV on the dense tensors | -(s) x 1.811 GB | M (calibration) + L (kernel) | C8 G4 G6 G8-12 |
| 2 | Loop-aware expert reuse across passes (Inkling) | -(1/3 to 1/2) of expert miss traffic if overlap is high | S measurement, S build | G4 G6 G8-12 |
| 3 | Trellis-coded dense tensors (reuse the in-house KV trellis encoder) | -43% of dense at 3.5 bpw | L | G4 G6 G8-12; C8 doubtful |
| 4 | Pass-count fast mode for looped models | -21% bytes at P=2, -42% at P=1 (Inkling) | S | all |
| 5 | Binary-sketch prefilter for the 1M indexer with exact rerank | indexer 1440 MiB to about 160 MiB | M, blocked on real keys | G6 G8-12 |

### 7.1 Input-activation sparse GEMV (rank 1)

**Mechanism.** For `y = W x` at batch 1, skip the columns of W whose input `x_i` is below a
per-tensor threshold, chosen so the dropped squared mass is a fixed fraction of `||x||^2`. Store dense
tensors input-channel-major so a skipped channel is one contiguous read of `out_dim * bpw / 8` bytes
(3.3 KB for a 4096-wide output), which coalesces. It applies to the 85% of bytes that no verified
lever reaches: DeltaNet projections, QSA projections, shared experts, lm_head. It is the dense-tensor
counterpart of the gate-first culling that already passed at keep 0.6 on expert intermediates
(`HYPER_SPARSE_DISCOVERY_REPORT.md`, experiment 3). It is not CASE (whole experts) and not the LM-head
shortlist (output side).

**Saving.** `bytes = 2.120 - s * 1.811` GB, so `s` of 0.30 gives 1.577 GB (103.7 tok/s ceiling at
163.54), 0.40 gives 1.396 GB (117), 0.50 gives 1.215 GB (135). Applies on the CPU path as well.

**Quality risk.** The DeltaNet recurrent state integrates its input, so a small per-step
perturbation accumulates. The router input must be excluded. Published training-free activation
sparsity work (TEAL, CATS) reports tens of percent sparsity on dense Llama-class models; I did not
fetch or verify those numbers [V, unverified], and no result exists for this hybrid architecture.

**Falsifiable test (CPU-only, no kernel).** Dump the input activations of every dense projection for
eight 512-token chunks of `ppl_corpus.txt` on a CPU build; per tensor, pick the threshold that drops
1% of `||x||^2`; record the byte-weighted mean of `s`; then run perplexity with those channels zeroed.
Pass: mean `s >= 0.30` at PPL delta <= +3%, and the 32K needle still recalled. Kill: mean `s < 0.20`
at the gate (that saves 17% of bytes, under the 27.7% needed even with every other lever). A tiny-scale
rehearsal can use OLMoE-1B-7B (Apache-2.0, 3.92 GiB at Q4_K_M, `olmoe` architecture present in
`tools/llama_src`) before touching Qwen4.

**Effort.** Calibration and masked-PPL hook: 2-3 days. Column-sparse CUDA/AVX2 GEMV and the transposed
layout: 1-2 weeks.

### 7.2 Loop-aware expert reuse (rank 2)

**Mechanism.** Inkling-2-Mini applies layers 6-17 three times per token, each pass with its own
router decision over the same 128 experts. An expert fetched for pass 1 of layer `l` is still in the
cache when pass 2 and 3 of the same layer run, 12 layers later, if the cache holds the core layers'
working set: 12 layers x 8 experts x 2.39 MB (ESTIMATE, 7.96M parameters at 2.4 bpw) = 229 MB. No new
copy engine; it is a cache-sizing and pinning policy plus a per-pass hit counter.

**Saving.** If a fraction `o` of the pass-2 and pass-3 expert sets repeats pass 1, expert miss
traffic for the core layers falls to `(1 + 2(1 - o)) / 3` of the no-reuse case: `o = 0.5` gives -33%,
`o = 0.8` gives -53%. Core layers are 36 of 48 applications. A random pair of 8-expert sets from 128
overlaps with Jaccard 0.034, so the null expectation is close to zero.

**Quality risk.** None: scheduling only, lossless. The risk is that `o` is near random.

**Falsifiable test.** Log the router top-8 for core layers across the three passes for 2,000 decoded
tokens; compute the per-(token, layer) Jaccard between passes and replay the trace through an LRU of
229 MB-1.5 GB. Pass: Jaccard(pass 1, pass 2) above 0.30 and a trace-replay hit rate at least 15 points
above a shuffled-token control. Kill: Jaccard within 0.05 of 0.034. Needs the Inkling GGUF
(UD-IQ1_S is 7.76 GB, under the 10 GB limit but still a download that needs user approval); the
local `tools/llama_src` has the `inkling2_loop` architecture [R: `src/llama-arch.cpp`].

**Effort.** Trace logging 1 day; policy change in the MoE cache about 1 day.

### 7.3 Trellis-coded dense tensors (rank 3)

**Mechanism.** Scalar requantization of the dense tensors failed (-48% bytes gives PPL +25.5%). A
bit-shift trellis code (QTIP-style) reaches a given error at fewer bits than
scalar types because it quantizes vectors jointly. I know of no trellis result on this model.

**Saving.** Dense tensors average about 7 bpw (5.50-8.6, weighted toward DeltaNet at about 7.3).
At 3.5 bpw: `1.811 x (1 - 3.5/7.0) = 0.906 GB` saved, total 1.215 GB, 135 tok/s ceiling. At 4.0 bpw:
0.78 GB saved, 1.34 GB, 122 tok/s.

**Quality risk.** The dense tensors are the sensitive ones: Unsloth keeps them at 5.5-8.6 bits for a
reason, and the sensitivity-guided cut already failed at -11.4%. Decode cost on sm_86: a trellis
decode needs a few integer operations per weight; at 3.5 bpw a bandwidth-bound read is 374 G
weights/s, so ALU time is a real fraction of the budget (ESTIMATE, not measured).

**Falsifiable test.** Offline, no model load: read four dense tensors from the local GGUF (one
DeltaNet in-projection, one QSA q-projection, lm_head, one shared expert), encode at 3.5 and 4.0 bpw,
compare relative Frobenius error and output cosine on 64 recorded activations against the existing
Q5_K/Q6_K/Q8_0 error of the same tensor. Pass: error at 3.5 bpw no worse than the current type's error.
Kill: parity needs more than 5 bpw. Then dense-only PPL.

**Effort.** Large: encoder port and tensor encode, then a GPU decode kernel, 3-5 weeks.

### 7.4 Pass-count fast mode for looped models (rank 4)

**Mechanism.** Run Inkling's 12 core layers fewer times. Bytes per token at P passes, ESTIMATE
(dense 6.5 bpw, experts 2.4 bpw, head 5.5 bpw): P=1 1.15 GB, P=2 1.56 GB, P=3 1.97 GB, P=4 2.39 GB,
P=5 2.80 GB; weights-only ceilings 143 / 105 / 83 / 69 / 58 tok/s at 163.54 GB/s. T0 shrinks with the
layer-application count too (24, 36, 48 applications).

**Vendor data on a different checkpoint.** `TML-d24-varloop-research` (Apache-2.0, a research model
trained with 1 to 5 passes, "may behave unpredictably at pass counts other than 3") [V card]:

| Benchmark | 1 pass | 2 passes | 3 passes | Inkling-2-Mini (3 passes, fixed) |
|---|---|---|---|---|
| SWE-bench Verified | 56.3% | 76.5% | 78.7% | 79.2% |
| GPQA Diamond | 69.6% | 79.2% | 84.2% | 86.6% |
| HLE (text) | 10.5% | 20.0% | 24.9% | 30.7% |
| MRCR v2 8-needle 512K-1M | 20.6% | 49.7% | 72.3% | 37.7% |
| MRCR v2 8-needle 256K-512K | 26.2% | 65.2% | 89.2% | 46.4% |

Two passes keeps most of the coding score at -21% bytes, loses 5 points on reasoning and about 23
points on 512K-1M retrieval. One pass is not usable. **Inkling-2-Mini itself was trained at 3
passes only; no pass-count result for it exists.**

**Falsifiable test.** Edit the loop pass count in a copy of the Inkling GGUF metadata (if the key is
read at load; unverified in `tools/llama_src`) and run perplexity at P=2 and P=3 on 8 chunks. Pass:
P=2 within +3%. Kill: above +10%, then confine the idea to the varloop checkpoint, whose smallest GGUF
(IQ4_NL, 16.42 GiB [API]) is over the 10 GB limit and does not fit the 8 GB profiles.

**Effort.** Small if the pass count is a metadata value.

### 7.5 Binary-sketch prefilter for the indexer (rank 5)

**Mechanism.** Keep a 1-bit-per-dimension sign sketch of each indexer key (16 B per token per layer
against 144 B), scan sketches with popcount to shortlist a few thousand blocks, rerank those exactly
from the host copy. Scan bytes at 1M: 10 layers x 1,048,576 x 16 B = 160 MiB against 1440 MiB (9x),
plus an exact rerank of about 4096 keys x 144 B x 10 = 5.6 MiB.

**Why it is not the closed levers.** The INT4 indexer failed on fidelity (cosine 0.9821 against 0.99)
and the two-level exact scan on bounds slack. This is a prefilter with an exact second stage, so it
needs recall at the shortlist, not cosine. Its weakness: the QSA score is `relu(q.k)` summed over heads,
and a sign sketch is a poor proxy for a ReLU score. Treat it as a long shot next to KVQSA pooling.

**Falsifiable test.** Recall@2048-blocks of the exact top set from real indexer keys. **Blocked:** the
layer tap exposes residual inputs, not indexer keys (`docs/agent_reports/doom-engine.md` item 3). A
synthetic-key result would not be about this model and must not be reported.

**Effort.** Medium once the tap exists.

### 7.6 Ideas the arithmetic kills

- **Resident-subset self-draft** (draft with the router masked to VRAM-resident experts, verify with
  all). The dense read is 1.811 GB of the 2.12 GB step, so a draft step costs about as much as a normal
  step. No drafter that reads the dense tensors is cheap; only a separate small drafter or a free one is.
- **Per-expert bit allocation by routing frequency** (hot experts 3 bpw, cold 1.6). GGUF cannot express
  it, and it moves footprint, not traffic. Inkling's experts at 2.4 bpw are 7.34 GB; reaching the 4.5 GB
  that fits beside the dense tensors needs 1.5 bpw average. Gain at most 10 points of resident hit rate.
- **Splitting dense GEMV rows between GPU and CPU by bandwidth.** The ideal gain is 31.57 / 163.54 =
  +19%. Per-layer synchronisation (40 layers x 2 transfers x about 15 us, ESTIMATE) costs about 1.2 ms
  of a 13 ms step, leaving roughly +7%, and the CPU share is already a closed, context-dependent lever.
- **Layer-skip self-speculation.** `DEPTH_FLUX_STUDY.md`: redundancy is scattered, the longest
  contiguous low-importance run is 3 layers.
- **Entropy coding of weights.** dtANS measured 1.002x (`HYPER_SPARSE_DISCOVERY_REPORT.md`).

## 8. Recommended next builds

Update, 2026-12-21, after this plan was written. The `-np 4` test at the end of this section was run: REAP96 measured
104.8 tok/s aggregate decode at 4 streams and 137.0 at 8, against the 123 estimated for 4
(`benchmarks/results/resident_swarm.json`). It is a swarm figure on a model that fails the quality gate. Statements in
section 6 that no aggregate above 100 has been measured are superseded for that case only. The single-stream verdict
at 1M is unchanged.

1. **Account for the 10 ms, and test the vendor claim.** Profile the resident REAP96 decode with
   `nsys`/`ncu` and list the kernels that make up 23.97 ms against 13.86 ms of traffic. In the same GPU
   session, with user approval for a 10.76 GB download, run PolyStrata on `Qwen3.6-35B-A3B`
   UD-IQ2_XXS (already in the registry) and compare with the vendor's 123 tok/s on the 8 GB laptop and
   the 78.6 tok/s linear-scaling estimate. One benchmark at a time per CLAUDE.md. Overhead and
   speculation multiply every candidate and every compression layer below.
2. **Input-activation sparsity calibration (7.1)** on the CPU path first. A single script and one
   masked-perplexity run decides whether the largest single bytes lever exists.
3. **Looped-model plan for Inkling:** the router-overlap trace (7.2) and the pass-count perplexity
   check (7.4), both measurement-first, both under the 10 GB limit with the UD-IQ1_S file (needs user
   approval to download). Registry candidates are in `registry/models.json` under `candidates`.

Also cheap and unmeasured: run `llama-server -np 4` on the resident REAP96 model to test the 123 tok/s
aggregate estimate in section 5.4. The result is not a quality-passing configuration; label it so.

## 8b. Measured, 2026-12-22: where one token's time goes

Unpruned model, `resident-full` layout, short prompt, 120 tokens, each engine block timed separately (43 ms per token).

| Part | ms per token |
|---|---|
| Routed experts of 26 layers on the CPU (about 189 MiB read) | 21.1 |
| Dense tensors on the GPU | 9.6 |
| Experts of 14 layers on the GPU, with the output head | 8.6 |
| Copies and the rest | 3.6 |

- With the CPU experts free of cost, a token still takes about 22 ms (45 tok/s). The dense weights alone are 1645 MiB,
  which is 11.3 ms at 153 GB/s. 100 tok/s for one stream needs 10 ms.
- The CPU experts run at about 10 GB/s against 31.57 GB/s of RAM bandwidth. Disk reads during writing were 14 to 40 MB/s.
  The stock IQ2_XXS CPU kernel is the limit, not the disk.
- The repacked AVX-VNNI expert cache (`MIPMOE_VNNI_MOE=1`) gives 1.1 tok/s here and then fails: it needs RAM that this
  host does not have. Fewer threads than 8 are slower.

## 9. Not done here

No GPU run, no model load, no download. T0 for candidates other than Qwen4 is scaled from layer
count, not measured; the vendor-derived bound assumes bytes for a model whose quant mix is not known.
Active-parameter counts for non-Qwen models come from `config.json` formulas and agree with published
totals within 4%, but expert bit widths are carried over from one model's measured quantization.
The KV layout for Inkling's looped global layers (shared or per-application) is not verified.
TEAL/CATS and trellis-coding claims are from memory and unverified. The RTX 4070 Laptop bandwidth
(256 GB/s) is from the card's published spec, not fetched.
