# Lessons from the roofline

What the measurements on the reference host (RTX 3050 6 GB, 16 GB DDR5, Windows)
actually taught us about running Qwen4-35B-A3B at 1M context. Every claim below
carries its number and the artifact that recorded it. Nothing here is projected
unless the line says so.

## 1. The roofline is the budget

Batch-1 decode is memory-bandwidth bound: max tok/s <= slowest active pipe
bandwidth / bytes per token.

- Active weight bytes: 2022 MiB/token (the ~2.02 GB/token figure) in
  `ASTRA_BUILD_LEDGER.json` (`M14_byte_tier_audit`, `active_weight_bytes_per_token_mib`).
  Per category in `benchmarks/results/p0_byte_audit.json`: lm_head 333.4 MiB,
  DeltaNet dense 877.2, QSA dense 304.6, shared experts 129.5, routed experts 291.0,
  router 82.0, other dense + embedding 4.3 (the categories sum to 2022.0 MiB;
  KV reads are audited separately).
- At the measured 163.54 GB/s VRAM peak read, the weights-only ceiling is ~79 tok/s
  (78.9 at 2.0723 GB/token in `docs/PHASE0_EXECUTION_LOG.md`; 80.0 at 2.044 GB/token
  in `VERIFICATION_EVIDENCE.json`). Reaching 100 tok/s needs <= 1.635 GB/token.
- The 1M indexer KV scan costs another 1440 MiB/token at full 1M
  (`p0_byte_audit.json`), so the full 1M audit is 3536.4 MiB/token: a 27.8 tok/s
  serial tier floor and an 11.1 tok/s concurrent ceiling
  (`ASTRA_BUILD_LEDGER.json`, `P0_byte_tier_roofline_audit`).

The gap between ~79 tok/s and 100 tok/s is small on paper. The gap between 79 and
what we measure (below) is the real story.

Update, 2026-12-21: with a pruned model whose experts fit in VRAM, extra tokens in a pass are cheap, so batching and
long n-gram drafts pay off (`benchmarks/results/resident_swarm.json`, `benchmarks/results/resident_code_edit.json`).
The price is quality: REAP128 passes 21 of 24 small functions, the unpruned model 24
(`benchmarks/results/code_function_eval.json`). None of this applies at 1M with streamed experts.

## 2. What 1M decode actually measured

- Best measured 1M decode: 193.7 ms/token server-side (5.16 tok/s), indexer keys
  on the GPU plus the expert borrow (`docs/PHASE0_EXECUTION_LOG.md` table; the
  client-side artifact is `benchmarks/results/measure_1m_src1m_idxgpu_borrow.json`
  at 3.127 tok/s, needle recalled).
- Best measured 1M client throughput: 6.024 tok/s with the host KV tier, needle
  recalled (`benchmarks/results/measure_1m_kvtier_needle_check.json`;
  `ASTRA_BUILD_LEDGER.json`, `M15c_host_kv_tier`).
- 1M generation is verified on real weights: 1.421 tok/s, needle recalled
  (`ASTRA_BUILD_LEDGER.json`, `M13_live_1m_generation`, artifact
  `benchmarks/results/live_1m_verified.json`).
- 128K context is the fast stable point: 11.85 tok/s
  (`benchmarks/results/llama_128k_sustained.json`).

| configuration | result | artifact |
|---|---|---|
| shipped engine baseline | 1.598 t/s | `benchmarks/results/measure_1m_cpu100.json` |
| self-built, defaults | 222.4 ms/token | `docs/PHASE0_EXECUTION_LOG.md` |
| best measured 1M decode, server-side | 193.7 ms/token (5.16 t/s) | `docs/PHASE0_EXECUTION_LOG.md`; client 3.127 t/s in `measure_1m_src1m_idxgpu_borrow.json` |
| with host KV tier | 6.024 t/s client, needle recalled | `benchmarks/results/measure_1m_kvtier_needle_check.json` |
| 4K genuinely used tokens | 933 ms/token (482 ms with the MoE cache off) | `docs/PHASE0_EXECUTION_LOG.md` |
| 128K context | 11.85 t/s sustained | `benchmarks/results/llama_128k_sustained.json` |

100 tok/s at 1M is not achieved, and the measurements say it is far away.

## 3. What worked

- Host KV tier (compressed cold rows, raw active window; `MIPMOE_KV_TIER`,
  default off): 5953 vs 13055 MiB private memory at 1M on vs off, a ~7 GiB
  saving, with needle recall preserved (`ASTRA_BUILD_LEDGER.json`,
  `M15c_host_kv_tier`; `measure_1m_kvtier_needle_check.json`).
- Indexer KV through the same tier: VRAM loaded 4201 vs 5961 MiB (-1760 MiB) and
  the decode graph 84.4 ms (compute 75.4, copies 9.0) vs 168.5 ms (115.9, 52.5)
  tier off (`ASTRA_BUILD_LEDGER.json`, `M15_indexer_kv_tier`; artifacts
  `measure_1m_idx_tier_on.json` / `measure_1m_idx_tier_off.json`).
- Indexer keys kept on the device plus the decode-sized expert borrow:
  636.0 -> 193.7 ms/token (`docs/PHASE0_EXECUTION_LOG.md`).

## 4. What failed, with numbers

- Dense requantization: PPL 6.1366 with an importance matrix vs 4.8899 baseline
  (+25.5%; `benchmarks/results/ppl_dense_requant_im.log` vs
  `benchmarks/results/ppl_dense_base.log`), 6.8533 (+40%) without one. The
  quality gate rejects it.
- Sensitivity-guided dense cut: bounded PPL 4.6981 vs 4.3840 baseline (+7.16%,
  gate 3.0%) for a -11.4% dense cut
  (`benchmarks/results/m18_sensitivity_allocation.json`;
  `ASTRA_BUILD_LEDGER.json`, `M18_sensitivity_allocation`).
- MTP speculation at 1M: the draft context OOMs, `cudaMalloc failed` for
  2048.00 MiB on device 0 (`benchmarks/results/llama_idx_gpu_1m_err.log`;
  `ASTRA_BUILD_LEDGER.json`, `M20_draft_moe_spec`).
- ngram speculation at 1M: slower, 310.3 ms/token (1.524 tok/s client) vs
  222.4 ms/token without speculation
  (`benchmarks/results/measure_1m_src1m_ngram.json`;
  `docs/PHASE0_EXECUTION_LOG.md`).
- np=4 batching: 3.92 tok/s aggregate vs about 4.5 tok/s for one request, so
  batching is not an amortization lever here (`docs/PHASE0_EXECUTION_LOG.md`,
  "Multi-sequence batching").
- S1 copy stream: no gain, reverted. Prefill graphs 13964 / 13158 ms vs
  13418 / 13175 ms before, short-context decode 550-730 ms vs 160 ms
  (`docs/EXECUTOR_DESIGN.md`, "S1 gate result").
- LM head shortlist (M16): 1M needle recalled false
  (`benchmarks/results/measure_1m_m16_on.json`); PPL 4.3840 matched the
  baseline but the server fallback path is not correct
  (`ASTRA_BUILD_LEDGER.json`, `M16_lm_head_shortlist`).
- CASE expert skipping (M19): the best K<8 point costs +5.7% PPL
  (4.6345 at K=6, lambda=0.05 vs 4.3840 baseline) with no tok/s gain
  (`benchmarks/results/m19_case_psr_pareto.json`).
- INT4 indexer (M15b): minimum cosine 0.9821 against a 0.99 gate (mean 0.9922),
  and the exact two-level scan reads 112 MiB/token against a 14 MiB/token target
  (`ASTRA_BUILD_LEDGER.json`, `M15b_int4_indexer`;
  `engine/runtime/indexer_scan_test.cpp`).
- Shared GPU spill: 9-14 GiB at every context measured, 10527.6 / 10701.5 /
  13895.8 MiB at 64K / 128K / 1M (`benchmarks/results/root_cause_profile.json`).

## 5. The lessons in one line each

1. Measure the ceiling first. Every "20x" idea died against a 79 tok/s roofline, not against a bad kernel.
2. Cut bytes, not milliseconds. The only wins that survived quality gates were KV tiers (-7 GiB RAM, -1760 MiB VRAM) and placement (indexer on device).
3. Speculation is not free. MTP OOMs at 1M and ngram loses; batching does not share the expert stream.
4. A lever that wins at 1M can lose at 128K (speculation, CPU share); context is part of the configuration.
5. Quality gates are the whole game. Every dense-byte cut that looked fast failed PPL or needle recall.

## 6. Batching is the only lever that worked

The KV tiers cut bytes and memory; batching is the only lever that raised
aggregate throughput above one stream. PolyStrata at 1M, 4 slots, `--batch 4`
(`benchmarks/results/backend_shootout.json`, `polystrata_swarm`):

- Cold round: 7.27 t/s aggregate against 2.19 single (3.32x).
- Warm repeat: 10.9 against 8.45 single (1.29x). The warm round is a repeat,
  not an independent sample (expert cache warm, parked conversations).

The mechanism is the expert cache: 39.0-46.8% hit rate batched against 22.8%
for a single stream, because four conversations share routed experts and one
expert fetch serves four tokens. Mantissa at 1M cannot batch (its engine build
has no `--parallel`, so four requests queue in one conversation): 8.31 aggregate
against 8.6 single (0.966x). llama at 1M is 4.74 t/s single
(`backend_shootout.json`), and its 4-slot aggregate stayed at 1.28-1.60
(`ASTRA_BUILD_LEDGER.json`). The best measured aggregate is 10.9 t/s; 100+ has
not been measured.

## 7. What did not work

The numbered failures above, in one list:

- np=4 batching on a non-batching engine: 3.92 t/s aggregate vs about 4.5 for one request.
- MTP speculation at 1M: 2048.00 MiB draft KV `cudaMalloc failed`.
- ngram speculation at 1M: 1.524 t/s client vs 222.4 ms/token without.
- Dense requantization: PPL 6.1366 vs 4.8899 (+25.5%); 6.8533 (+40%) without an importance matrix.
- Sensitivity-guided dense cut: -11.4% dense bytes for +7.16% PPL (4.6981 vs 4.3840; 3.0% gate).
- CASE expert skipping: +5.7% PPL at the best K<8 point (4.6345 at K=6, lambda=0.05 vs 4.3840).
- INT4 indexer: 0.9821 minimum cosine vs the 0.99 gate; 112 vs 14 MiB/token.
- LM head shortlist: 1M needle recalled false; bounded PPL 4.3840 unchanged.
- S1 copy stream: no gain, reverted (short-context decode 550-730 ms vs 160 ms).
