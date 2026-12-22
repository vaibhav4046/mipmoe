# MipMoE

Run a 35B mixture-of-experts model (Qwen4-35B-A3B) and a coding agent on a laptop with a 6 GB GPU and 16 GB of RAM.
Nothing leaves the machine. The context window goes up to 1M tokens, and the endpoints are compatible with OpenAI,
Anthropic and Ollama clients.

Measured on that laptop, with the unpruned model:

- **20.4 tok/s with 120,125 tokens in the window**, and every fact hidden in the text found, in three runs.
- **24 of 24** small repository tasks finished by the coding agent, judged by checks it never saw.
- **First answer in 21 s after a cold start**, down from 73 s.

![A saved agent session: it finds a bug, confirms the failing test, fixes the source and runs the tests again](docs/assets/agent_session.svg)

This is a saved session, drawn from [its transcript](benchmarks/results/agent_tasks.json) by
`scripts/render_agent_session.py`. [All agent results](#the-agent-harness), including the failures, are below.

MipMoE has two parts: an inference stack (a patched llama.cpp, CUDA and AVX2 kernels, a host KV tier, adapters for
several engines) and a local agent harness (CLI, coding agent, context pager, MCP server, Web UI). Every speed below
comes from a saved result file in this repository.

## What it measures on one laptop

Host: RTX 3050 6 GB (163.54 GB/s peak read), i5-12450HX, 15.7 GiB RAM, PCIe 12.9 GB/s, NVMe, Windows 11.
Run-to-run variance is about 20%. The tables measure different things; do not compare a row in one with a row in
another.

### Single stream, unpruned model

The window is filled with real text, and three facts are hidden at 10%, 50% and 90% of its length. The model must find all
three and then write a paragraph.

| Tokens in the window | Command | Decode tok/s | Reading the prompt, tok/s | Facts found |
|---|---|---|---|---|
| 30,125 of 32K | `serve --mode resident-full` | **23.4** (23.0, 23.4, 28.0) | 288 | 9 of 9 |
| 60,126 of 128K | `serve --mode resident-128k` | **21.7** (21.8, 21.7, 19.8) | 249 | 9 of 9 |
| 120,125 of 128K | `serve --mode resident-128k` | **20.4** (20.5, 20.4, 15.5) | 238 | 9 of 9 |
| 240,126 of 256K | same engine, 4 expert layers in VRAM | 13.6 (one run, a sample) | 205 | 3 of 3 |

Evidence: `benchmarks/results/filled_context.json`, from `benchmarks/bench_filled_context.py`. The 28.0 is inflated: that run
repeated a prompt, and the n-gram drafter copied from the earlier answer. Up to 5979 MiB of VRAM and 1053 MiB of shared-GPU
memory were in use, the pagefile grew by up to 1502 MiB, and free RAM fell to 0.34 GiB, so close other applications first.

With a short prompt the unpruned model writes new text at **24.6** tok/s (24.8, 24.6, 24.2; 8K window,
`benchmarks/results/new_text_drafter.json`). The window size barely matters: single runs gave 24.3 at 32K, 23.9 at 64K and
22.9 at 128K.

| Larger windows and other engines, short prompt | Decode tok/s | Evidence |
|---|---|---|
| 1M allocated, `serve --mode raw-1m` | **12.4** (15.2, 12.4, 10.9), 3 of 3 facts found | `benchmarks/results/kv_tier_1m.json` |
| 1M allocated, Mantissa | 8.6 (sample) | `benchmarks/results/backend_shootout.json` |
| 128K, PolyStrata | 16.1 server, 15.8 client (median of 3) | `benchmarks/results/polystrata_fast_coding.json` |

"1M allocated" means the server reserved a 1M window and the prompt was short (about 3K tokens). A full 1M fill has not been
measured. The `raw-1m` run used up to 5991 MiB of VRAM and 1989 MiB of shared-GPU memory, and left 0.35 GiB of RAM free.

### First answer after a cold start

The engine maps the whole 22 GB model. After loading, RAM is full of pages that the GPU already has, and the experts
that run on the CPU are read from disk in small pieces during the first prompt. `serve --mode resident-*` now drops the
first kind of page and then reads the second kind in file order, once, when the engine is ready.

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
| Unpruned | 4 x 32K, PolyStrata | 29.4 server, 24.6 client | reference | `benchmarks/results/polystrata_fast_coding.json` |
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
| [Agent tasks](#does-it-finish-real-tasks), 8 tasks x 3 runs, 8K window | **23 of 24** | **3 of 24** | `benchmarks/results/agent_tasks.json` |

The function check made REAP128 look usable. The agent check did not: the pruned model often leaves its tool-call tags
open and runs two calls together, so the calls fail. If you prune a model for agent work, measure tool calls. The two
REAP128 modes are for editing and writing single files, and are never the default. Use `resident-full` for the agent.

What each token reads, and what the memory of this laptop can deliver, is worked out in
[docs/ROOFLINE_100TPS_PLAN.md](docs/ROOFLINE_100TPS_PLAN.md).

## Quick start

Python 3.10 or newer.

```sh
python -m pip install -e .
python -m mipmoe doctor --deep      # what this machine can run, and what is missing
python -m mipmoe pool fit           # models that fit this device (estimates, labelled as such)
python -m mipmoe pull qwen4-35b-a3b # refuses downloads over 10 GiB without --allow-large
```

[Build the engine](#building-the-engine), then start the unpruned model and give the agent a task:

```sh
python -m mipmoe serve --mode resident-full --run   # returns when the model is ready, in about a minute
python -m mipmoe agent                              # in your project folder; asks before it edits or runs anything
python -m mipmoe ui                                 # Web UI on http://127.0.0.1:8088
```

`agent -p "..."` runs one task without a terminal. `serve` without `--run` only prints the engine command.

![Dashboard](docs/assets/ui_dashboard.png)

Serve presets:

| Command | For |
|---|---|
| `mipmoe serve --mode raw-1m` | one stream, 1M window, KV in host RAM |
| `mipmoe serve --mode fast-coding` | four agents at 128K on PolyStrata |
| `mipmoe serve --mode resident-full` | the agent and general use: unpruned model, 32K window |
| `mipmoe serve --mode resident-128k` | long documents and large files: unpruned model, 128K window |
| `mipmoe serve --mode resident-edit` | fast edits of existing files on the pruned REAP128 model |
| `mipmoe serve --mode resident-write` | new code on the pruned REAP128 model, with the DFlash2 drafter |
| `mipmoe serve --profile 4gb-vram` | 4 GB cards; designed for, not yet measured |

`resident-edit` and `resident-write` need a REAP128 GGUF made locally with `scripts/gguf_reap_slice.py`; it is not
published. `resident-write` also needs the drafter (790 MB download, 223 MB after conversion). The converter takes the
tokenizer from a folder that holds the `config.json` and tokenizer files of `Qwen/Qwen4-35B-A3B`:

```sh
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir tools/models/dflash2_hf
python tools/llama_src/convert_hf_to_gguf.py tools/models/dflash2_hf --target-model-dir <qwen4-tokenizer-folder> --outtype bf16 --outfile tools/models/dflash2_hf/DFlash2-bf16.gguf
tools/llama_src/build/bin/llama-quantize tools/models/dflash2_hf/DFlash2-bf16.gguf tools/models/dflash2_hf/DFlash2-Q4_0.gguf Q4_0
```

### Building the engine

The llama.cpp changes ship as one patch against an upstream commit.

```sh
git clone https://github.com/ggml-org/llama.cpp tools/llama_src
git -C tools/llama_src checkout 630552ef9d2c990b88a8fd75d34595082f6970ea
git -C tools/llama_src apply ../../engine/patches/llama_cpp_630552e.patch
scripts\build_llama_src.bat
```

## The agent harness

`mipmoe agent` is a coding agent for local models: read, search, edit and shell tools, plan mode, permission rules,
subagents, hooks, slash commands, sessions, rewind and a headless JSON mode. Of 21 capabilities checked against public
documentation of comparable tools, 16 are complete, 3 partial and 2 missing (built-in web search and self-written memory):
[docs/HARNESS_GAP_AUDIT.md](docs/HARNESS_GAP_AUDIT.md).

### Does it finish real tasks?

Eight small repository tasks, three runs each, on the unpruned model (`serve --mode resident-full`, 32K window).
The agent may edit files and run pytest. When it stops, a check that it never saw decides the result.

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

A small window fills up after a few file reads. The harness reads the window size from the server, limits each tool result
to an eighth of it, and removes the oldest results first, with a note that says how to get them back. It asks the model for
a summary only if that does not free enough.

- **Context pager** (`mipmoe pager`): indexes a repository and selects the symbols a request needs.
- **Browser control** (`python -m mipmoe.browser.mcp`): an MCP server over Playwright. It opens local pages only until
  you allow an origin, treats page text as data, and refuses password and payment fields.
- **Model pool** (`mipmoe pool`): lists models by size, says what fits a device, and starts small and moves up a tier
  when a check fails.
- **Connectors** (`mipmoe connect <app>`): point an installed coding tool at the local endpoint. Each write makes a
  timestamped backup first, and `mipmoe restore` returns it byte for byte.
- **Governance** (`mipmoe governance`): deny rules run first and nothing overrides them. Sending mail, submitting a
  job application, pushing and deleting wait for a human.
- **Local by default**: servers bind to `127.0.0.1`. MipMoE does not read other applications' credentials.

A shell command runs without asking only if it is a known read command with plain relative paths, or if you allowed it.
This is a guardrail, not a sandbox: if you allow a test runner, you allow the code that the agent writes.

![Connectors](docs/assets/ui_connectors.png)

## What was built

| Piece | Measured result |
|---|---|
| CUDA 2-bit GEMV kernel | 153.02 GB/s, 93.6% of the card's peak read |
| AVX2 expert GEMV | 26.18 GB/s against 13.28 for stock ggml |
| Host KV tier at 1M | cold KV in host RAM as ggml `Q3_K` rows, pooled index keys on the GPU |
| N-gram rollback without checkpoints | +14% on file edits (98.7 against 86.8 tok/s) |
| Meta-Harness | 8 search rounds over agent prompts and settings |

[docs/INVENTION_REPORT.md](docs/INVENTION_REPORT.md) explains each one and what it was derived from.

![Roofline](docs/assets/roofline.png)

## Development

```sh
python -m pip install -e ".[dev]"
python -m pytest tests -q
python -m ruff check mipmoe meta_harness tests
```

Documentation: [docs/README.md](docs/README.md). Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Contributing: [CONTRIBUTING.md](CONTRIBUTING.md).
Licence: MIT. Code from other projects: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
