# What was built, where it came from, and what it measured

Host for every number: RTX 3050 6 GB (163.54 GB/s peak read), i5-12450HX, 15.7 GiB RAM, Windows 11.
"Origin" says how much of each piece is new. No patent-style novelty search was done, so nothing here is claimed as a
world first.

## 1. N-gram drafts that roll back without a checkpoint

**Problem.** Qwen4-35B-A3B mixes attention layers with recurrent (DeltaNet) layers. Recurrent state cannot be cut back
to an earlier token the way a KV cache can. llama.cpp has a cheap answer, which replays the kept tokens inside the
next pass, but switches it on only for drafters that use a model. N-gram drafters got a budget of zero. Every round
therefore copied the recurrent state out, and every partly accepted draft restored it and decoded the kept tokens again.

**Change.** Thirteen lines in `common/common.h` give the n-gram drafters a rollback budget equal to their longest draft
(64 tokens). It is off unless `MIPMOE_NGRAM_RS=1`.

**Result.** REAP128 model, single stream, 8 file edits per run, three pairs
(`benchmarks/results/resident_code_edit.json`):

| Pair | With the patch | Without |
|---|---|---|
| 1 | 116.1 tok/s | 94.1 |
| 2 | 98.7 | 86.8 |
| 3 | 93.4 | 83.8 |
| Median | **98.7** | **86.8** |

Exact-edit counts are the same (6 of 8) in all six runs, and the generated text of pair 1 was compared and is
identical. The gain applies to output that repeats the prompt. It does nothing for new text.

The `resident-edit` preset combines the patch with two more expert layers in VRAM and a 256-token micro-batch. At 8K
context it measured 116.6, 119.3 and 101.8 tok/s, **median 116.6**, with 7 of 8 edits exact in every run. REAP128 has
half of the routed experts removed, so this is a fast editing mode, not a speed for the full 35B model.

**Origin.** The replay mechanism is upstream llama.cpp. Extending it to n-gram drafters on this architecture is ours.

## 2. Long drafts pay off once the experts are in VRAM

The project had closed n-gram speculation as a loss: at 1M context with experts streamed over PCIe, each extra token
in a pass fetches more experts. With the experts resident in VRAM the cost changes. A pass over 8 tokens takes about 58 ms
against 23 ms for one, so a 48 to 64 token draft at 70 to 90% acceptance wins. The same property makes batching work:
4 streams reach 104.8 tok/s in aggregate and 8 reach 137.0 on REAP96 (`benchmarks/results/resident_swarm.json`).

Both need the pruned models, because the unpruned experts do not fit. REAP96 fails the quality gate (perplexity
+23.3%); REAP128 also exceeds the 3% limit (+9.4%). On 24 small executable functions REAP128 passes 21 and the unpruned
model 24 (`benchmarks/results/code_function_eval.json`). The three failures, like the two missed edits, drop one of two
similar characters: a missing `'{'` in a table of brackets, `''.join` for `' '.join`.

**Origin.** Known techniques. The finding is the boundary: the same lever loses or wins depending on where the experts live.

## 3. Host KV tier

At 1M tokens the attention KV cache and the QSA indexer are larger than the card. The tier keeps them in host memory in
a layout the decode graph can read without duplicating it. Decode graph time fell from 168.5 to 84.4 ms per token,
and the paired test rose from 3.1 to 4.19 tok/s (`ASTRA_BUILD_LEDGER.json`, `M15_indexer_kv_tier`). The present `raw-1m`
preset, with a newer codec and layout, writes 12.4 tok/s with a short prompt (`benchmarks/results/kv_tier_1m.json`). With the earlier
codec, a needle placed in a filled prompt of 23,595 tokens was recalled; that test was not repeated with the present preset.

**Origin.** Host offload of KV is common. This implementation for the QSA indexer is ours, and is in
`engine/patches/llama_cpp_630552e.patch`.

## 4. Kernels near the memory limit

| Kernel | Measured | Reference | Evidence |
|---|---|---|---|
| CUDA 4-bit GEMV v3 | 153.02 GB/s | 163.54 GB/s card peak (93.6%) | `benchmarks/results/cuda_kernel_v3_latest.json` |
| CUDA 2-bit GEMV v3 | 125.34 GB/s | same card peak (76.6%) | `benchmarks/results/cuda_kernel_v3_latest.json` |
| CUDA ternary GEMV | 158.3 GB/s | same card peak | `benchmarks/results/w2_ternary_vq_bench.json` |
| AVX2 expert GEMV, repacked, 8 threads | 20.79 GB/s | 13.28 GB/s, stock ggml, 8 threads | `ASTRA_BUILD_LEDGER.json` M17 |

These are kernel measurements. None of them is a decode speed. The CUDA kernels are not wired into the serving
engine, and the AVX2 kernel is an option that is off, because it made the whole engine slower on 16 GB of RAM. No ternary checkpoint of this model exists.

## 5. KVQSA indexer prototype

A pooled indexer that holds 1M tokens in 64.0002 MiB instead of 1440 MiB (`benchmarks/results/w2_kvqsa_64m.json`). It
is a prototype outside the serving engine, and its recall on this model's real indexer keys has not been measured.

**Origin.** The indexer design (4-token pooling, position-free 128-dim keys) is from the public `kvmem/kvqsa` project,
which has no licence, so none of its code is used here. The C++ footprint prototype and its tests are ours
(`docs/KVQSA_REA.md`).

## 6. Meta-Harness loop

A search loop that edits the agent's prompts and settings, scores each candidate on fixed tasks, and keeps full traces
(after arXiv:2603.28052). It ran 8 rounds. The one release evaluation had two small held-out tasks, and both candidates passed
both of them, so it is a check of the loop and not evidence of a better agent.

## 7. Drop, then read: the first answer 21 seconds after loading instead of 73

With experts split between VRAM and RAM, the engine memory-maps all 22 GB of the model. After loading, two kinds of
pages compete for 16 GB of RAM: copies of tensors that already sit in VRAM, which nothing reads again, and the 5.05 GiB
of experts that the CPU needs for every token. Windows cannot tell them apart. The first prompt then faulted the experts
in from disk in small reads, far below the rate at which the drive reads the same data in order.

`serve` now does two things once the engine is healthy. It empties the engine's working set, which turns the VRAM copies
into reusable cache. It then reads the CPU experts in file order, using tensor offsets from the GGUF header.

| | First answer | Prompt tok/s | Runs |
|---|---|---|---|
| drop, then read | 20.7 s | 128 | 3 |
| neither | 72.7 s | 17 | 4 |
| read only | 69.9 s | 20 | 3 |
| drop only | 80.2 s | 15 | 3 |

The two steps depend on each other. Without the drop there is no room for what the read brings in, and without the read
the freed room stays empty. We tested each alone first and nearly discarded both (`benchmarks/results/cold_start.json`).

The same change raised the steady speed from a median of 21.7 to 24.6 tok/s and removed most of the variation between runs
(19.6 to 23.7 before, 24.2 to 24.8 after), because experts no longer leave RAM. It also made larger windows practical. The
KV cache of this model needs about 7 KiB per token, so going from 8K to 32K costs one expert layer of VRAM and no
measurable speed. With 120,125 tokens in a 128K window the unpruned model decodes at 20.4 tok/s and finds all hidden facts
(`benchmarks/results/filled_context.json`). The earlier best at 128K was 16.1, with a short prompt.

**Origin.** `EmptyWorkingSet` and warming a file cache are both old techniques. The finding is that this case needs both,
in this order. Code: `apex_harness/daemon/workingset.py`. The trim is a Windows call; Linux is not measured.

## 8. What failed

| Idea | Result |
|---|---|
| Cluster centroid plus one-bit residual for experts | cosine 0.578 against a 0.985 gate |
| Shared low-rank basis across experts | cosine 0.653 at 50% size, 0.896 at 75% |
| Storing each expert in one block | no gain (0.94x): GGUF already does that |
| Entropy coding of 2-bit weights | 1.003x |
| CPU lookup-table kernel | 0.89 GB/s |
| INT4 indexer | cosine 0.982 against 0.99, and 112 against 14 MiB per token |
| Multi-token prediction at 1M | 2048 MiB of extra KV, out of memory |
| REAP128 (half the experts removed) as an agent | 3 of 24 task runs, against 23 for the unpruned model; it breaks its own tool-call syntax, which perplexity and a function-writing test did not show |
| Trimming the engine's working set after load, by itself | more RAM shown as available, no speed gain; see section 7 |
| DFlash2 drafter on the unpruned model | median 25.4 tok/s with it and 24.6 without; +47% (48.1 against 32.7) only on the pruned REAP128 |
| DFlash2 and n-gram drafting together | one run gave 35.5 tok/s, inside the spread of DFlash2 alone (35.8 to 50.2), so not decided; VRAM reached 5969 MiB |
| PolyStrata 4 streams at 128K | one sample gave 27.6 tok/s; the median of 3 is 9.4 |

The first three rows were measured again on 2026-12-22. Until then, our weight loader read the experts in the wrong axis order
and used wrong grid entries for half of each 2-bit block. An earlier version of this report claimed a 59.67x speedup for the
third row; that was the bug. The loader now gives the same values as the `gguf` Python library, and two tests cover it.

## 9. The open goal

100 tok/s for a single stream at 1M context is not reached. Every token reads 2022 MiB of weights, and 163.54 GB/s
divided by that is 77 tok/s before overhead. Passing 100 needs fewer bytes per token or more accepted tokens per pass.
The ranked options, with a test that would kill each one, are in `docs/ROOFLINE_100TPS_PLAN.md`.
