# Roofline: what limits decode speed on this laptop

This page covers one token of Qwen4-35B-A3B, the memory that serves it, and the routes that were tried.
[BENCHMARKS.md](BENCHMARKS.md) holds the run conditions. File names below are in `benchmarks/results`, unless a path is given.

## What the memory delivers

Host: RTX 3050 6 GB, i5-12450HX, 15.7 GiB RAM, NVMe, Windows 11.

| Path | Peak | File |
|---|---|---|
| GPU memory read | 163.54 GB/s | `w2_ternary_vq_bench.json` |
| Host RAM (STREAM) | 31.57 GB/s | `p0_byte_audit.json` |
| PCIe, host to GPU | 12.9 GB/s | `p0_byte_audit.json` |
| Best GPU GEMV kernel, standalone | 153.02 GB/s | `cuda_kernel_v3_latest.json` |

## What one token reads

Qwen4-35B-A3B at UD-IQ2_XXS reads 2.120 GB of weights for each token (`p0_byte_audit.json`). KV reads are extra.

| Part | GB per token |
|---|---|
| DeltaNet dense tensors | 0.920 |
| Output head | 0.350 |
| QSA dense tensors | 0.319 |
| Routed experts | 0.305 |
| Shared experts | 0.136 |
| Router and other | 0.090 |

- Dense tensors and shared experts are 85% of the bytes. Smaller routed experts cannot change this much.
- At 163.54 GB/s, 2.120 GB takes 13 ms. That is a ceiling of 77 tok/s with all weights in VRAM (arithmetic).
- 100 tok/s needs 10 ms per token. This model does not fit in 6 GB of VRAM.
- At a full 1M window, the sparse-attention indexer adds a scan of 1440 MiB per token.

## Why new text stays near 24 tok/s

The unpruned model writes new text at 24.6 tok/s, median of 24.8, 24.6 and 24.2 (`new_text_drafter.json`).
These runs used an 8K window and a short prompt. Peak VRAM was 5921 MiB and peak shared-GPU memory 1043 MB.
Free RAM fell to 0.9 GB, and the pagefile grew by up to 345 MiB.

One token took 42.9 ms in a separate timed run (`ASTRA_BUILD_LEDGER.json`, M52):

| Part | ms per token |
|---|---|
| Experts of 26 layers on the CPU | 21.1 |
| Dense tensors on the GPU | 9.6 |
| Experts of 14 layers on the GPU, and the output head | 8.6 |
| Copies and the rest | 3.6 |

- Most layers keep their experts in RAM. The CPU reads them at about 10 GB/s, not 31.57 GB/s.
- The rest of the token still takes about 22 ms with free CPU experts (arithmetic from the table).

With the window full, decode stays close to the short-prompt figure (`filled_context.json`, medians of 3):
23.4 tok/s at 30K tokens, 21.7 at 60K and 20.4 at 120K. One run at 240K gave 13.6.

## Routes that were tried and closed

A negative result counts only for the method that was tested.

| Route | Result | File |
|---|---|---|
| Cluster centroid and one-bit residual for experts | cosine 0.578, gate 0.985 | `probe_a_mobe_delta.json` |
| One block per expert | 0.94x, no gain | `moe_decode_live_latest.json` |
| Entropy coding of 2-bit weights | 1.003x | `exp_entropy_real_qwen4.json` |
| INT4 indexer | minimum cosine 0.982, gate 0.99 | `ASTRA_BUILD_LEDGER.json`, M15b |
| Exact two-level indexer scan | 112 MiB per token, target 14 | `ASTRA_BUILD_LEDGER.json`, M15b |
| Smaller dense tensors (-11.4% of dense bytes) | perplexity +7.16%, gate 3% | `m18_sensitivity_allocation.json` |
| Skipping experts (CASE, 6 of 8) | perplexity at least +5.7% | `m19_case_psr_pareto.json` |
| Removing experts (REAP96) | perplexity +23.3%, fails the quality gate | `resident_code_edit.json` |
| Removing experts (REAP128) for agent work | 3 of 24 task runs | `agent_tasks.json` |
| CPU lookup-table kernel | 0.89 GB/s | `ASTRA_BUILD_LEDGER.json`, M3 |
| DFlash2 drafter, unpruned model | 25.4 tok/s with it, 24.6 without | `new_text_drafter.json` |
| 4 streams at 128K, PolyStrata | median 9.4 tok/s | `polystrata_fast_coding.json` |
| Active KV window of 64 MiB, not 256 MiB | 6.50 against 6.43 tok/s at 1M | `ASTRA_BUILD_LEDGER.json`, P0 |
| Expert cache instead of whole layers, Cascade-3, 8K | 36.1 against 46.0 tok/s | `new_text_drafter.json`, `cache-ab-*` |

## What raised speed

| Change | Result | Limit | File |
|---|---|---|---|
| Another model: Cascade-3 30B, unpruned, `serve --mode fast` | **48.2 tok/s** new text, 32K window | not the Qwen4-35B model | `new_text_drafter.json` |
| Drop mapped pages, then read the CPU experts | first answer 72.7 s to 20.7 s | cold start only | `cold_start.json` |
| Host KV tier | 1M window, short prompt: 12.4 tok/s (15.2, 12.4, 10.9) | a full 1M window is not measured | `kv_tier_1m.json` |
| DFlash2 drafter on pruned REAP128 | 48.1 against 32.7 tok/s | pruned model | `new_text_drafter.json` |
| Speculative file edits, REAP128, 8K | 116.6 tok/s median | pruned; 7 of 8 edits exact | `resident_code_edit.json` |
| All experts in VRAM, REAP96, one stream, 4K | 43.7 tok/s | fails the quality gate | `resident_swarm.json` |
| REAP96, several streams (swarm aggregate) | decode 104.8 at 4 streams, 137.0 at 8 | 95.7 and 124.4 with prefill; fails the gate | `resident_swarm.json` |

Conditions for the rows above that report a token rate:

| Run | VRAM, MiB | Peak shared GPU, MB | Lowest free RAM, GB | Pagefile change, MiB |
|---|---|---|---|---|
| Cascade-3, `fast` | 5797 | up to 597 | 0.96 | up to +1015 |
| REAP128 file edits, 8K | up to 5805 | up to 1274 | 0.05 | up to +816 |
| REAP96, 1 stream | 5403 | 673 | 0.62 | +155 |
| REAP96, 4 and 8 streams | 5647 and 5973 | 731 and 758 | 0.43 and 0.48 | +700 and +1168 |

No saved run shows 100 tok/s for one stream on an unpruned model.
