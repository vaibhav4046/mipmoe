# Phase 0 Execution Log

Self-built `tools/llama_src` (1.2.0-dev, build 1, commit `630552e-dirty`, MSVC 19.44, CUDA 13.5, arch 86)
on the Lenovo LOQ: 16 GB RAM, RTX 3050 Laptop 6 GB VRAM. Model Qwen4-35B-A3B IQ2_XXS.

## 2026-12-19

### q4_0 KV rows converter (convert.cu)

The flash-attention f16 workspace is sized by the whole KV cache even when only
selected rows are converted, so q4_0 K/V always converted all 1M rows per pp graph.

Added `dequantize_block_q4_0_f16_rows` + launcher (32 threads, grid `(n_rows+1, nparts)`,
row addressing via byte pointers because block_q4_0 rows are only 2-byte aligned) and
registered `GGML_TYPE_Q4_0` in `ggml_get_to_fp16_rows_cuda`. Falls back to the full
conversion when the rows path would launch more blocks than it. Build: exit 0.

### Context sweep, identical flags (`-t 8 -b 256 -ub 128 --moe-cache-mib 128 --moe-cache-cpu-share 0.9 -nkvo`)

Same 45-token prompt and 192-max-token request at every context size, so the
difference is the allocated context, not the content:

| -c | decode ms/token | tok/s (client) | artifact |
|----|-----------------|----------------|----------|
| 131072 | 312.0 | 2.273 | measure_1m_src128k_ctx.json |
| 262144 | 346.6 | 1.897 | measure_1m_src256k_ctx.json |
| 1048576 | 636.0 | 1.209 | measure_1m_src1m_q4rows2.json |

Flat 128K->256K, then ~2x from 256K to 1M: superlinear at the top, not a linear
attention scan.

### Split timing at 1M vs 128K (GGML_SPLIT_TIMING, 8 generated tokens)

Per split sync, time attributed across the split's nodes by op. Decode graph, 6000 nodes:

| op | 128K ms | 1M ms | 1M share |
|----|---------|-------|----------|
| MUL_MAT_ID | 114.9 | 293.1 | 45.6% |
| RESHAPE | 48.2 | 104.2 | 16.2% |
| GET_ROWS | 39.3 | 98.9 | 15.4% |
| GLU | 38.7 | 97.9 | 15.2% |
| VIEW | 24.1 | 21.1 | 3.3% |
| MUL_MAT | 6.4 | 3.7 | 0.6% |
| total | 302.2 | 642.2 | |

No attention op (FLASH_ATTN_EXT, TOP_K_MASK) is in the top 16 at either size: with a
30-token prompt the 1M penalty is MoE/expert work, not attention. Small-op times
(RESHAPE, VIEW) are inflated by the per-split sync and are upper bounds.

### VRAM headroom / workspace

- 1M loaded (`-ub 128`, decode path): 4899 MiB used of 6144. `-ub 1` (single-token
  VEC attention, no f16 K/V scratch): 2847 MiB used, decode 586.6 ms/token vs 636.0,
  prompt eval 966.7 ms/token (prefill regression, diagnostic only). The ~2 GB is the
  f16 attention workspace.
- `--moe-cache-mib 1024 --moe-cache-cpu-share 0.9` at 1M: 793.0 ms/token (worse).
- `--moe-cache-mib 1024 --moe-cache-cpu-share 0.0` at 1M: 684.4 ms/token (worse than
  128 MiB baseline). More expert cache did not help; cache size is not the current
  limiter by itself.
- Disk read during a 1M generation: avg 88.4 MB/s, max 201.5 MB/s (1 s samples).

### Notes

- The 1M reserve OOM is marginal and intermittent: one launch failed at 2921.96 MiB
  compute buffer, the next loaded in 30 s with no changes.
- `measure_1m_port.py` sends a 45-token prompt; the numbers measure cost that scales
  with the allocated `-c`, not with 1M tokens of real content.

### MoE cache borrow at 1M

`llama_moe_cache` lends the part of the compute buffer that only large ubatches use to
the expert banks. At 1M it gets nothing because the small-ubatch probe (`-ub` sized,
32 tokens) still needs the 2050 MiB f16 attention workspace: MMA is selected for
`Q->ne[1] > 1` and `get_f16_extra_data` sizes K/V by the whole cache.

Added an env override for the probe size (`LLAMA_MOE_BORROW_TOKENS`, default unchanged).
With it set to 1 (a decode step is one token per sequence):

- `borrow_create: CUDA0: moved 23 layers (iq2_xs) to the compute buffer, 2291 slots`
- Decode 636.0 -> 544.3 ms/token (avg over 156 tokens), tg_3s ~2.0-2.2 t/s,
  client 1.299 tok/s, recalled true.
- Split timing of the steady-state graph: total 642.2 -> 207.2 ms,
  MUL_MAT_ID 293.1 -> 71.9, GET_ROWS 98.9 -> 24.9, GLU 97.9 -> 24.3.
- The timed graph excludes the inter-split expert uploads (copy callback), so the
  request average (~490 ms/token steady state) is higher than the timed graph; the
  upload of cache misses is the remaining cost.

`-ub 1` cannot borrow at all (`needs n_ubatch > 31` before the override), and the
env override is an experiment, not a default.

### Copy attribution at 1M (borrow on, LLAMA_MOE_BORROW_TOKENS=1)

GGML_SPLIT_TIMING now also times the scheduler copy block and prints copies above
2 ms. Per decode graph: compute 150-170 ms, copies 680-725 ms, total 850-880 ms.

- `cache_idx_k_lXX (view)`: 144 MiB H2D twice per full-attention layer (10 layers),
  15-25 ms each, ~2.9 GiB per token. The whole 1M-row indexer K cache view is
  re-uploaded every token.
- `moe_cache.slot_map_cpu-XX`: 3-15 ms each for 40 layers, 0.0 MiB. The copy callback
  moves experts; `upload_experts` is not called on this path.
- The copy block overlaps with compute (async), so the sum double counts some of it,
  but the indexer view copies alone are ~2.9 GiB/token of PCIe traffic.

Next lever: keep the indexer K cache on the device (or copy only the used rows) instead
of re-uploading the full cache view per token, and reduce the slot-map upload cost.

### Indexer K cache on the device (LLAMA_IDX_ON_GPU=1)

The indexer cache is a host buffer with `-nkvo`, so the full 1M-row view was copied to
the device every token (~2.9 GiB). Keeping it on the device (`LLAMA_IDX_ON_GPU=1`) uses
5963 MiB of the 6144 MiB VRAM, removes those copies, and moves the indexer compute into
the device graph (compute rises, copies drop). All runs use the same 45-token prompt:

| config | decode ms/token | server t/s | client t/s | artifact |
|--------|-----------------|------------|------------|----------|
| baseline | 636.0 | 1.57 | 1.209 | measure_1m_src1m_q4rows2.json |
| borrow (23 layers) | 544.3 | 1.84 | 1.299 | measure_1m_src1m_borrow1.json |
| indexer on GPU | 279.8 | 3.57 | 2.846 | measure_1m_src1m_idxgpu.json |
| indexer on GPU + borrow (23 layers, 1726 slots) | 193.7 | 5.16 | 3.127 | measure_1m_src1m_idxgpu_borrow.json |

All four recalled the needle. 193.7 ms/token is 3.3x the session baseline, still ~19x
from 100 tok/s. An earlier indexer-on-GPU run that measured 0.713 t/s is superseded;
the current measurements are with the split timing binary and the borrow override.

### Defaults

Both settings are now the default: the indexer keys stay on the device unless
`LLAMA_IDX_ON_GPU=0`, and the borrow size is capped at the decode shape (`n_seq_max`,
the env override remains for experiments).

Measured with no experiment env vars at 1M: `borrow_create: moved 23 layers, 1726 slots,
for ubatches of up to 1 tokens`, decode 222.4 ms/token (4.50 t/s), client 2.872 tok/s,
recalled true. Steady-state split timing: compute ~100-114 ms, copies ~50-65 ms, total
~160 ms per graph, MUL_MAT_ID 23-31 ms. The remaining copies are the slot maps.

### Multi-token amortization at 1M

- MTP (`--spec-type draft-mtp`): the draft context needs its own KV, `cudaMalloc
  failed: out of memory` for 2048.00 MiB on CUDA0 at 1M. Blocked by VRAM with the
  target's indexer KV and banks loaded.
- ngram-simple: 310.3 ms/token (3.22 t/s server, 1.524 tok/s client) vs 222.4 ms
  without speculation.
- ngram-simple with the borrow kept for the verify batch (`LLAMA_MOE_BORROW_TOKENS=4`):
  374.4 ms/token (2.67 t/s server, 1.395 tok/s client). Worse, so it is not only the
  borrow invalidation: the drafts do not pay for themselves on this prompt.
- All recalled the needle. At 1M on 6 GB VRAM the multi-token leg is currently
  blocked (MTP) or a loss (ngram), leaving active-byte cuts as the open lever.

### Dense-byte cut (scripts/gguf_dense_requant.py, balanced profile)

Roofline: the current model caps at ~78.9 tok/s even at peak VRAM bandwidth
(2.0723 GB active per token / 163.54 GB/s), so active bytes must fall to
1.635 GB or less for 100 tok/s. The dense weights are the bulk.

Dry run on the IQ2_XXS model: 22302.41 MiB (3.3185 BPW) -> 21544.72 MiB (3.2058 BPW).
For the tensors that are active in decode (excluding MTP block 40, experts, tables):
1541.9 -> 795.6 MiB, a cut of 746.3 MiB (-48.4%), so active bytes would go from
~2.07 GB to ~1.33 GB, below the roofline requirement.

Largest cuts: output.weight q5_K->q3_K (333.4 -> 208.4 MiB), attn_q q6_K->q2_K
(13.1 -> 5.2 MiB per layer), attn_qkv_gate q4_K->q2_K (13.5 -> 7.9 MiB per layer).

The first real run failed in llama-quantize: an override to the tensor's current
type (experts, iq2_xxs) demanded an imatrix even though the loop copies same-type
tensors. Fixed in llama-quant.cpp: the imatrix requirement is skipped when the
target type equals the current type. Quality gate (canonical PPL corpus + 1M needle)
comes after the model is written.

Result: baseline PPL 4.8899. Requant without imatrix 6.8533 (+40%), with an
importance matrix (llama-imatrix on the same corpus, 389 MB) 6.1366 (+25.5%).
Both fail the gate. The slope is about 3% PPL per 100 MiB of dense requant, so the
-437 MiB needed to reach 1.635 GB/token cannot keep PPL near the baseline on this
model. The dense-byte lever is exhausted at this quality level; 100 tok/s must come
from amortization and execution efficiency, or a different model.



### Why the slot-map copies sync on the host (LLAMA_MOE_DEBUG_LOOKUP)

Each slot-map copy reads the selected experts back to the host and synchronizes the
backend (llama-moe-cache.cpp, `copy`), 40 times per token. The cache has an in-graph
lookup path that avoids this, but `lookup_in_graph` returns false: `dev_ok=0` while
`n_tokens=1 <= max_in_graph=8`, slots and banks are fine. `supports_in_graph` reports
`expert buffer type`: the fill op reads the host experts at their host address, so they
must be in the CUDA device host buffer, but with `--cpu-moe` they are mmap'd pageable
memory in a plain CPU buffer. Enabling the in-graph path needs the experts in the
device's host buffer (pinned), not just a kernel change.

Batching the 40 slot-map lookups into one host read per token is not possible: the
slot map of a layer is consumed by that layer's expert matmul inside the graph, and
the routing ids depend on the layer's hidden state, so the lookups cannot be hoisted
ahead of execution while the planning stays on the host.

Value bound of the slot-map path at 1M (`--moe-cache-mib 0` vs 128, split timing):

| | compute | copies | total |
|---|---|---|---|
| cache 0 | 436-534 ms | 14-19 ms | 450-553 ms |
| cache 128 (defaults) | ~100-114 ms | ~50-65 ms | ~160 ms |

The cache saves ~300 ms; removing its sync could recover at most ~35 ms. Further
work there is low value compared to the remaining gap.

### AVX2 bitplane kernel vs ggml IQ2_XXS GEMV (same shapes)

`engine/kernels/cpu_avx2_lod.cpp` built with `cl /O2 /arch:AVX2`, verified cosine
0.999986 for 2-bit and 4-bit. `ggml_iq2_gemv.cpp` links the built ggml and times
`ggml_mul_mat` on an IQ2_XXS tensor of the same shape, 8 threads.

| kernel | 4096x4096 L3-warm | 49152x4096 RAM-cold |
|---|---|---|
| AVX2 bitplane (vpmaddubsw) | 3.63 GB/s | 2.00 GB/s |
| ggml-cpu IQ2_XXS | 11.57 GB/s | 9.64 GB/s |

ggml is 3-5x faster at equal shapes, so a fused CPU MoE path on the AVX2 kernel
would be a regression. The earlier "17 GB/s vs ggml IQ2 ~4 GB/s" does not reproduce:
the AVX2 kernel gets 2-3.6 GB/s at these working sets. Do not integrate it without a
kernel that beats 9.64 GB/s RAM-cold.

### Cost vs used context (3975-token prompt, 1M allocated, defaults)

All earlier 1M numbers used a 45-token prompt with a 1M allocation. With 3975 used
tokens (same server flags, split timing):

- Prefill: 438 s for 3975 tokens; each 256-token graph takes ~13 s
  (compute ~4.4 s, copies ~9 s), the compute is flat with n_past.
- Decode after the fill: 933 ms total (compute 585, copies 348) vs 160 ms at 45
  tokens. 5.6x for 88x more used tokens, sublinear but steep.
- Per-op at 4K: MUL_MAT_ID 203, RESHAPE 98, GET_ROWS 71, GLU 69, VIEW 55, MUL_MAT 17.
- Linear extrapolation to 1M used tokens gives ~200 s/token; even strong saturation
  leaves 100 tok/s far out of reach with a filled context. The 45-token numbers
  understate the objective by a large factor.
- The recall was false only because max_tokens=4 truncated the answer
  ("The user asked to"), not a valid recall measurement.

### MoE cache on vs off at used context (same 4K prompt)

| | cache 128 MiB | cache 0 |
|---|---|---|
| request total | 438.25 s | 401.51 s |
| prefill per 256-token graph | ~13 s (compute ~4.4, copies ~9.0) | ~7-9 s (compute ~8, copies ~0.05) |
| decode after the fill | 933 ms | 482 ms |

At 45 tokens the order is reversed (160 ms cached vs 450-553 ms uncached). The cache
wins while its banks are warm but loses once a prefill has touched most experts: the
cached decode compute alone (585 ms) exceeds the whole no-cache decode (482 ms).

An adaptive policy (skip the cache when recent small-ubatch lookups mostly miss) was
implemented behind `LLAMA_MOE_ADAPT_CACHE` but not made default: with a 128-lookup/50%
threshold it engaged at 45 tokens and lost the warm-bank win (decode ~350 ms), and a
512-lookup/25% threshold with retry did not restore it either (decode 430-963 ms).
Pinned expert memory also varies between runs (990 vs 1254 MiB), so short-context
runs are noisy. The crossover is real; the reliable control is `--moe-cache-mib`
(cache on for short prompts, 0 for long used context).











### Multi-sequence batching (np=4, 1M allocated, same flags)

Four concurrent 41-token prompts, 64 tokens each, the four sequences running in
lockstep (identical prompt eval times, so they share ubatches):

- per request: 1020 ms/token, 0.98 tok/s
- aggregate: 3.92 tok/s

A single request runs at about 4.5 tok/s in the same conditions, so batching gives
no aggregate gain. The expert weights of different requests barely overlap (the
union of selected experts grows with the tokens), so one weight stream is not
shared and the MoE CPU work scales with the batch. Batching is not an amortization
lever for this model with diverse requests.
