# Measurements

Every number comes from a saved result file in `benchmarks/results` or from `ASTRA_BUILD_LEDGER.json`. A figure is the median
of at least three runs, unless the text says otherwise. The tables measure different things, so do not compare a row in one with a row in another.

## Public tests

Cascade-3 30B at 2 bits, reasoning limit 8,192 tokens. The range is the 95% interval for the sample.

| Test | Questions | Score | Range | Cut off at the reasoning limit |
|---|---|---|---|---|
| IFBench, loose mode | 40 | 47.5% (19 right) | 33 to 63 | 9 |
| LiveCodeBench, release 6 | 40 | 25% (10 right) | 14 to 40 | 18 |
| Same model through `apex solve` | the first 20 of the 40 | 20% (bare model on these 20: 25%) | 8 to 42 | 8 |

Each score is one run. `apex solve` was not better and took longer. The result file does not record the context window.
Evidence: `benchmarks/results/public_tests.json`, from `benchmarks/bench_public.py`.

## The fast model

Cascade-3 30B at 2 bits, no experts removed, `serve --mode fast`, 32K window.

| Measurement | Result | Evidence |
|---|---|---|
| New text, 4 prompts, median of 3, cool laptop | 48.2 tok/s | `new_text_drafter.json` |
| New text, warm laptop (84 to 85 °C, not throttling), drafts up to 64 and 192 | 43.1 and 42.6 tok/s | same |
| New text, one series with the card throttled by heat | 35.1 tok/s | same |
| File edits, drafts up to 192 tokens (the preset), cool laptop | **110.2 tok/s** (115.6, 110.2, 106.7); 82.9 with prompt reading | `resident_code_edit.json` |
| Same, warm laptop (84 to 85 °C) | **100.2 tok/s** (100.2, 99.0, 106.3); 75.8 with prompt reading | same |
| File edits, drafts up to 64 and 128 tokens | 89.4 and 93.2 tok/s | same |
| Full 30K window, 3 facts hidden | 9 of 9 facts, 33.2 tok/s | `filled_context.json` |
| Full 120K window | 9 of 9 facts, 17.3 tok/s (17.3, 21.7, 17.3) | same |
| 240K tokens in a 256K window, 8-bit KV, one run, card throttled by heat | 3 of 3 facts, 2.5 tok/s, reads 91 tok/s | same |
| 240K tokens in a 1M window, 4-bit KV, one run | 0 of 3 facts, 9.8 tok/s | same |
| **Full 1M window**: 1,040,122 tokens, 8-bit KV, 52 expert layers in host RAM, one run | **3 of 3 facts**, 3.2 tok/s; about 4 hours to read | same |
| 8 project tasks, 3 runs, before the later agent changes | 21 of 24 | `agent_tasks.json` |
| Same, newest agent code (23 December) | 20 of 24 (7, 7 and 6 of 8) | same |
| 4-bit version of this model (IQ4_NL), new text, median of 3 | 5.6 tok/s (5.6, 4.5, 6.1), free RAM near zero | `new_text_drafter.json` |

Each edit run changes one name in 8 files; 6 of 8 came out exactly right and all of them parse. The edit runs used up to
5847 MiB of VRAM, the peak shared-GPU memory was 902 MiB, the pagefile grew by up to 687 MiB, and free RAM fell close to
zero. The draft length 192 was chosen after trying 64, 128 and 192.

The full 1M run had a wall time of 4 hours 28 minutes. A pause of 29 minutes is inside that time. It used 5935 MiB of VRAM
and 2679 MiB of shared-GPU memory, the pagefile grew by 5164 MiB, and 0.49 GiB of RAM was free. Command:

```sh
python benchmarks/bench_filled_context.py --mode fast --no-think --marked --ctx 1048576 --cpu-layers 52 --fill 1040000 --extra --cache-type-k q8_0 --cache-type-v q8_0
```

The commands for new text and for file edits, with `M` as the model file:

```sh
M=tools/models/Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0.gguf
python benchmarks/bench_new_text_drafter.py --model $M --label fast --ctx 32768 --max-tokens 256 --extra -ncmoe 26 -ctk q8_0 -ctv q8_0 -t 4
python benchmarks/bench_resident_code_edit.py --model $M --modes ngram-mod --ctx 32768 --extra -ncmoe 26 -ub 256 --cache-type-k q8_0 --cache-type-v q8_0 --spec-ngram-mod-n-max 192
```

### Speed settings, drafter and AVX-VNNI

Each row is 3 series of 4 prompts, new text, 32K window, on a cool laptop, on 24 December. The figure is the median of the
3 series. Evidence: `benchmarks/results/new_text_drafter.json`.

| Setting | Decode tok/s | Decision |
|---|---|---|
| 4 CPU threads | 45.7 | - |
| 6 CPU threads | 47.2 | - |
| 8 CPU threads | 48.7 | - |
| 24 expert layers in host RAM instead of 26, micro-batch 128 | 47.8 | - |
| AVX-VNNI CPU library | 45.5, against 45.9 for the usual library | rejected: no gain |
| DFlash2 drafter, 4 drafted tokens | 30.6, against 44.7 without it | rejected: slower |
| DFlash2 drafter, 7 drafted tokens | 21.4, against 44.7 without it | rejected: slower |

The drafter runs kept 30 expert layers in host RAM, not 26, to make room for the drafter. These series used up to 5947 MiB
of VRAM, the peak shared-GPU memory was 1965 MiB, the pagefile grew by up to 427 MiB, and free RAM fell to 0.79 GiB.

## Not measured yet

- Office, research, management and legal tasks (`benchmarks/bench_work.py`), on any model.
- Questions over more than 1M tokens of files, through the agent (`benchmarks/bench_big_project.py`).
- Instruction following with a self-check, against the model alone.
- Qwen4 35B on the office tasks, the 1M-token files and IFBench.
- A full 1M window with Qwen4 35B.
- GPQA Diamond, AIME, HMMT, medical, legal and tool-call tests.
- The web chat with a real engine in a browser.

## One agent or a team

Not measured yet. `benchmarks/bench_team.py` compares one agent with a team on the same three jobs and hidden checks.

## The laptop

Host: RTX 3050 6 GB (163.54 GB/s peak read), i5-12450HX, 15.7 GiB RAM, PCIe 12.9 GB/s, NVMe, Windows 11.
Run-to-run variance is about 20%. The tables measure different things; do not compare a row in one with a row in
another.

### Single stream, unpruned model

The window is filled with real text, and three facts are hidden at 10%, 50% and 90% of its length. The model must find all
three and then write a paragraph.

| Tokens in the window | Command | Decode tok/s | Reading the prompt, tok/s | Facts found |
|---|---|---|---|---|
| 30,125 of 32K | `serve --mode resident-full` | **23.0** (22.8, 23.0, 23.4) | 288 | 9 of 9 |
| 60,126 of 128K | `serve --mode resident-128k` | **21.7** (21.8, 21.7, 19.8) | 249 | 9 of 9 |
| 120,125 of 128K | `serve --mode resident-128k` | **20.4** (20.5, 20.4, 15.5) | 238 | 9 of 9 |
| 240,126 of 256K | same engine, 4 expert layers in VRAM | 13.6 (one run, a sample) | 205 | 3 of 3 |

Evidence: `benchmarks/results/filled_context.json`, from `benchmarks/bench_filled_context.py`. The presets
draft repeated text with an n-gram drafter, so these figures include 0 to 128 drafted tokens. For the 30K row, the 22.8 run
had its answer cut off, so its recall is not counted, and a fourth run supplies the third recall check. Up to 5979 MiB of VRAM and 1053 MiB of shared-GPU
memory were in use, the pagefile grew by up to 1502 MiB, and free RAM fell to 0.32 GiB, so close other applications first.

With a short prompt the unpruned model writes new text at **24.6** tok/s (24.8, 24.6, 24.2; 8K window,
`benchmarks/results/new_text_drafter.json`). Up to 128K, the window size barely matters: single runs gave 24.3 at 32K, 23.9 at 64K and
22.9 at 128K.

| Larger windows and other engines, short prompt | Decode tok/s | Evidence |
|---|---|---|
| 1M allocated, `serve --mode raw-1m` | **12.4** (15.2, 12.4, 10.9), 3 of 3 facts found | `benchmarks/results/kv_tier_1m.json` |
| 1M allocated, Mantissa, 46-token prompt, 6992 MiB of shared-GPU memory | 8.6 (one run) | `benchmarks/results/backend_shootout.json` |
| 128K, PolyStrata | 16.1 server, 15.8 client (median of 3) | `benchmarks/results/polystrata_fast_coding.json` |

"1M allocated" means the server reserved a 1M window and the prompt was short (about 3K tokens for `raw-1m`). The `raw-1m`
run used up to 5991 MiB of VRAM and 1989 MiB of shared-GPU memory, and left 0.35 GiB of RAM free.

A full 1M window has not been measured with this model. In one `raw-1m` run, stopped on purpose, reading fell from 142
tok/s at 2,000 tokens to 33 tok/s at 32,000 tokens (`benchmarks/results/raw1m_reading_by_depth.json`).

### First answer after a cold start

The engine maps the whole 22 GB model. After loading, RAM is full of pages that the GPU already has, and the experts
that run on the CPU are read from disk in small pieces during the first prompt. `serve --mode resident-*` now drops the
first kind of page (with `--run`) and then reads the second kind in file order, once, when the engine is ready.

| Preparation, unpruned model, 1188-token prompt, 32-token answer | First answer | Prompt tok/s |
|---|---|---|
| drop, then read (what `serve` does) | **20.7 s** (20.9, 17.3, 20.7), 9 s of it preparation | **128** |
| none (before) | 72.7 s (85.0, 70.1, 75.2, 65.2) | 17 |
| read only | 69.9 s (66.4, 69.9, 92.4) | 20 |
| drop only | 80.2 s (65.5, 80.2, 86.9) | 15 |

Medians, after reading 23 GB of other files to empty the file cache; engine load time (25 to 61 s) is not included.
Measured with an 8K window. VRAM 5899 MiB, shared-GPU memory 786 to 878 MiB, pagefile growth up to 1159 MiB. A compiler was running during some of
the runs; each row records it. Evidence: `benchmarks/results/cold_start.json`.

### Several streams at once (swarm aggregate)

Each stream is slower than a lone stream; the figure is the sum.

| Model | Streams x context | Aggregate decode tok/s | Quality | Evidence |
|---|---|---|---|---|
| Unpruned | 4 x 32K, PolyStrata, short prompts | 24.6 (29.4 as the sum of the rates that the server reports) | not measured | `benchmarks/results/polystrata_fast_coding.json` |
| REAP96 (pruned) | 4 x 4K, in VRAM | 104.8, or 95.7 with prefill | **fails** the gate, perplexity +23.3% | `benchmarks/results/resident_swarm.json` |
| REAP96 (pruned) | 8 x 4K, in VRAM | 137.0, or 124.4 with prefill | **fails** the gate | same |

### Editing an existing file (speculative, single stream)

The model rewrites a file with one identifier renamed, so most of the output repeats the prompt and can be drafted
48 to 64 tokens at a time. New prose or new code does not get this speed.

| REAP128 configuration | Decode tok/s | With prefill | Exact edits | Evidence |
|---|---|---|---|---|
| `serve --mode resident-edit`, 8K context | **116.6** (116.6, 119.3, 101.8) | 83.9 | 7 of 8 | `benchmarks/results/resident_code_edit.json` |
| 4K context, two fewer expert layers in VRAM | 98.7 (116.1, 98.7, 93.4) | 78.0 | 6 of 8 | same |
| same as the row above, without the rollback patch | 86.8 (94.1, 86.8, 83.8) | 71.2 | 6 of 8 | same |

Each figure is the median of three runs of 8 edits. Every result parsed as Python; the missed edits lost a backtick
inside a docstring. At 8K the run used up to 5805 MiB of VRAM and 558 MiB of shared-GPU spill, grew the pagefile by up
to 816 MiB, and left as little as 0.05 GB of RAM free, so close other applications first.

### Writing new text with a drafter (speculative, single stream)

New code and prose do not repeat the prompt, so a small neural drafter
([DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), 395M parameters, Apache-2.0) proposes four tokens at a
time and the model checks them. Four prompts per run: two code, one prose, one arithmetic.

| REAP128 configuration, 4K context | Decode tok/s | Evidence |
|---|---|---|
| `serve --mode resident-write`, DFlash2 at Q4_0 | **48.1** (50.2, 35.8, 48.1) | `benchmarks/results/new_text_drafter.json` |
| no drafter, two more expert layers in VRAM | 32.7 (35.7, 30.8, 32.7) | same |

Code reached 55 tok/s; prose reached 31, slightly below the 34 it gets without a drafter (medians per prompt). Peak VRAM was
5869 MiB, shared-GPU spill 223 MiB, pagefile growth up to 505 MiB, and free RAM fell to 0.17 GB. The 24-function check
gives 21 with the drafter and 21 without.

On the unpruned model the same drafter gives almost nothing: median 25.4 tok/s with it (25.6, 25.3, 25.4) and 24.6 without.
Checking several tokens at once touches more experts, and most of those sit in host RAM. Two of the four prompts got
faster (31 and 34 tok/s) and two slower (20 and 17), so `resident-full` does not use it.

### What pruning costs

REAP128 is this model with half of its routed experts removed, so it is no longer a full 35B model.

| Check | Unpruned | REAP128 | Evidence |
|---|---|---|---|
| Perplexity | reference | +9.4% (this project's limit is 3%) | `ASTRA_BUILD_LEDGER.json` |
| 24 small functions, executed against tests, one run | 24 | 21 | `benchmarks/results/code_function_eval.json` |
| [Agent tasks](#does-the-agent-finish-real-tasks), 8 tasks x 3 runs, 8K window | **23 of 24** | **3 of 24** | `benchmarks/results/agent_tasks.json` |

The function check made REAP128 look usable. The agent check did not: the pruned model often leaves its tool-call tags
open and runs two calls together, so the calls fail. If you prune a model for agent work, measure tool calls. The two
REAP128 modes are for editing and writing single files, and are never the default. Use `resident-full` for the agent.

What each token reads, and what the memory of this laptop can deliver, is worked out in
[ROOFLINE_100TPS_PLAN.md](ROOFLINE_100TPS_PLAN.md).

## Does the agent finish real tasks?

Eight small repository tasks, three runs each, on the unpruned model (`serve --mode resident-full`, 32K window).
The agent may edit files and run pytest. When it stops, a check that it never saw decides the result. These runs date from
22 December, before later changes to the agent loop.

| Task | Passed | Median time (each run) |
|---|---|---|
| Find and fix a failing test | 3/3 | 36 s (71, 36, 35) |
| Add a method, with a test | 3/3 | 48 s (92, 47, 48) |
| Trace a wrong default through three files | 3/3 | 76 s (50, 96, 76) |
| Rename a function in four files | 3/3 | 48 s (70, 48, 40) |
| Write a module from a README, with tests | 3/3 | 108 s (139, 108, 75) |
| Fix a bug planted in a real 524-line module of this repository | 3/3 | 229 s (292, 164, 229) |
| Fix three bugs in three files | 3/3 | 85 s (534, 67, 85) |
| Add a feature across three files, and keep old data files working | 3/3 | 97 s (126, 97, 77) |

**24 of 24.** With an 8K window the same agent passed 23 of 24: in the failed run the model wrote a wrong list slice, decided
that the correct test output was impossible, and looked for a stale cache until its 25 turns ran out. We wrote these tasks
and improved the harness while watching them, so this shows that the agent and the model work together. It is not a
comparison with other agents, and larger repositories will be harder. Transcripts of every run, including earlier versions of
the harness: `benchmarks/results/agent_tasks.json`. Repeat it with `benchmarks/bench_agent_tasks.py`.

## What was built

| Piece | Measured result |
|---|---|
| CUDA GEMV kernel (standalone, not used by the engine) | 4-bit 153.02 GB/s, 93.6% of the card's peak read; 2-bit 125.34 GB/s (one run each) |
| AVX2 expert GEMV (standalone; the engine option is off) | 20.79 GB/s against 13.28 for stock ggml, both with 8 threads (one run each) |
| Host KV tier at 1M | cold KV in host RAM as ggml `Q3_K` rows, pooled index keys on the GPU |
| N-gram rollback without checkpoints | +14% on file edits (98.7 against 86.8 tok/s) |
| Meta-Harness | a search loop over agent prompts and settings, with a fixed evaluation set |

[INVENTION_REPORT.md](INVENTION_REPORT.md) explains each one and what it was derived from.

![Roofline](assets/roofline.png)

