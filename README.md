# Apex

Apex is a private AI workstation on a computer that you already have. It runs a 30B model on a laptop with a 6 GB graphics
card and 16 GB of RAM. An agent works with the files of one folder and asks you before it changes them. There is no
subscription and no account.

The model runs on your computer. Your files stay there. Web tools, connectors and phone access are off
until you turn them on. Apex does not claim to be as good as a cloud model.

![Apex after it fixed a failing test: the steps, the answer, and the speed](docs/assets/app-code.webp)

## Start

You need Windows 11 or Linux, Git, Python 3.10 or newer and an NVIDIA card with 6 GB and driver 580 or newer. Keep about
15 GB of disk free. Apex is tested mostly on Windows. On Linux it was checked in WSL2: the engine answered correctly there,
and its speed is not measured.

```sh
git clone https://github.com/vaibhav4046/mipmoe
cd mipmoe
python -m pip install -e .
apex start
```

If your terminal does not find `apex`, run `python -m apex_harness start` instead. On Windows, you can also double-click
`Start-Apex.cmd`. Drag a folder onto it to work in that folder.

The first start asks for a work folder. Then it asks before each download: the ready engine (about 220 MB), NVIDIA's own
libraries (about 440 MB) if your computer does not have them, and a model (9.7 GB). It checks each download. Then Apex opens
in your browser. `apex setup` also connects your coding tools.

A Windows app with its own window (Rust, 9 MB) is in [`desktop/`](desktop/). You need Rust to build it. There is no ready
download. First run `powershell -ExecutionPolicy Bypass -File install.ps1`. Then open Git Bash and run
`bash desktop/build.sh`. With the Tauri command line tool on PATH, the build also makes a 2 MB installer for your user only.

### Building the engine

You need this only to change the engine, or for a computer that the ready engine does not fit. The engine is llama.cpp with one patch. On Windows, install Git, the
[NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) and Visual Studio 2022 or its Build Tools with
"Desktop development with C++". Run these commands in PowerShell or a Command Prompt, not in Git Bash.

```sh
git clone https://github.com/ggml-org/llama.cpp tools/llama_src
git -C tools/llama_src checkout 630552ef9d2c990b88a8fd75d34595082f6970ea
git -C tools/llama_src apply ../../engine/patches/llama_cpp_630552e.patch
scripts\build_llama_src.bat
```

On Linux, run `sh scripts/build_llama_src.sh` as the last command.

## Measured

Laptop: RTX 3050 6 GB, i5-12450HX, 15.7 GiB RAM, Windows 11. Model: Cascade-3 30B at 2 bits with no experts removed,
unless a row names another model. Speeds change by about 20% between runs. All files are in `benchmarks/results/`.

| What | Result | Window | Runs | File |
|---|---|---|---|---|
| New text, cool laptop | 45 to 49 tok/s | 32K | medians of 3, over several settings | `new_text_drafter.json` |
| New text, warm laptop (84 to 85 °C) | 43 tok/s | 32K | median of 3 | same |
| New text with the newer processor kernel, against the older one: engine built from source on Windows with clang, not yet in the engine that Apex downloads | 58 against 48 tok/s, 5.8 GB of video memory | 32K | medians of 4 | `q2_rows_kernel.json` |
| New code, NeoHorse 4B with its drafter (the light mode model), thinking off, 3.7 GB of video memory | 111 tok/s | 16K | median of 3 | `workers.json` |
| New text while other programs fill the memory: experts locked in RAM, against not locked | 50 against 27 tok/s; 48 against 41 with memory as it was | 32K | medians of 3 | `memory_lock.json` |
| Reading a prompt (about 3,000 tokens) | 900 tok/s with the batch of 1024; 339 tok/s with the old batch of 256 | 32K | medians of 3 | `prompt_read.json` |
| The app's own engine start, other programs open | ready in 26 s, first short answer 1.7 s, new text 43 tok/s | 32K | medians of 3 | `app_speed.json` |
| File edits (the old file supplies the drafts) | 110 tok/s for file edits; 83 with prompt reading; 6 of 8 files exact | 32K | median of 3 | `resident_code_edit.json` |
| The same file edits, warm laptop | 100 tok/s for file edits; 76 with prompt reading | 32K | median of 3 | same |
| Full window, 3 hidden facts | 9 of 9 facts, 17 tok/s | 120K | 3 | `filled_context.json` |
| Full 1M window: 1,040,122 tokens | 3 of 3 facts, 3.2 tok/s; about 4 hours to read | 1M | 1 | same |
| 8 small coding tasks, 3 times | 20 of 24 | 32K | 3 | `agent_tasks.json` |
| The same tasks, Qwen4 35B, older agent code | 24 of 24 | 32K | 3 | same |
| IFBench, instruction following | 47.5% (19 of 40) | not recorded | 1 | `public_tests.json` |
| LiveCodeBench, hard coding problems | 25% (10 of 40) | not recorded | 1 | same |
| LiveCodeBench through `apex solve` | 20% (4 of 20); the model alone got 25% of these 20 | not recorded | 1 | same |
| Office, research, management and legal tasks | not measured yet | | | |
| 11 questions over 6.3M tokens of files, Apex agent | 10 of 11; the same model alone, without tools, 0 of 11 | 64K | 1 | `big_project.json` |

The wall time of the 1M run was 4 hours 28 minutes. A pause of 29 minutes is inside that time. The public tests used a
reasoning limit of 8,192 tokens.

The 2-bit compression makes the 30B model fit this laptop. It also costs quality, as the public tests show.
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) has all tables and conditions.

### Tried and rejected

Both tests wrote new text in a 32K window. Each figure is a median of 3, from `new_text_drafter.json`.

- **DFlash2 drafter for Cascade-3:** slower. It wrote 30.6 tok/s with 4 drafted tokens and 21.4 with 7, against 44.7
  without it.
- **AVX-VNNI CPU library:** no gain. It wrote 45.5 tok/s, against 45.9 without it.

## Features

**Work**

- **Chat and Code in one app.** Chat talks and changes no file. Code works in one folder: it reads, edits, runs tests and shows each step.
- **You set how much it may do.** Ask, Accept edits, Plan, Auto or YOLO, in the message box. Known push, publish and web commands ask in every mode.
- **Swarm.** Several agents share a larger job on a copy of your folder. You see every change before it goes into your files.
- **Its own browser and web search.** Off until you switch them on for a chat. You watch the page, and you can take over at any time.
- **Documents.** It reads PDF, Word, Excel and PowerPoint files and names the page, sheet or slide.
- **Large folders.** A search gives the model the functions and pages that fit the question, not whole files.
- **Scheduled tasks.** Once, daily, on weekdays or weekly. A step that needs approval waits for you.

**Know**

- **Memory.** Facts and decisions from your chats, on your computer. You can read, correct and delete each one. When there are
  many, related notes are joined into shorter ones. A join that loses a name or a number is refused.
- **Your instructions.** Written once, used in every new chat.
- **Library.** Checked skills and MCP connectors, and the skills that are already on your computer. You read each one before you add it.
- **Learn a skill.** Give a page, a repository, a paper or a transcript. The local model writes a draft, and you decide.

**Control**

- **Models that fit.** Apex looks at your card and memory and shows where each model runs and how fast it should be. Each download is checked by its size, and by SHA-256 where the model list has one.
- **Small cards.** On a card below 5.5 GB, setup offers a 4B model first. `apex serve --mode light --run` starts it. It is
  quick, and weaker than the 30B model on long or hard work.
- **Private.** Chats, memory and instructions are encrypted for your Windows account. Private mode closes the internet for Apex. A test blocks
  every outside connection, then uses the pages, a chat, a code task and memory: the app tries none
  (`tests/test_private_by_default.py`). Web search, phone access, downloads and the cloud question send data out, and only
  when you turn them on or say yes.
- **From your phone.** Scan a code, then read, write and approve from there. Off until you turn it on.
- **Your model on a website.** `apex site allow <address>` gives one website a key for the model on your computer, for sites that run
  their own agents in the browser. The site gets answers from the model and nothing else: no files, tools, chats or memory. It has a daily
  limit, and you can remove it. Tested with a page on this computer and a real model, not yet from a public website.
- **A clean question for a cloud model.** A check refuses keys, paths and copied text. You read the question and send it yourself.
- **No limit.** Settings shows the tokens that your computer read and wrote.

`apex connect` sets up Claude Code, Codex, OpenCode, Hermes, DeepSeek Harness and other tools to use your local model.

The command line has the same agent: `apex agent`, `apex team`, `apex research` and more. See [docs/USAGE.md](docs/USAGE.md).

![The models page shows what fits this computer and how fast it runs](docs/assets/app-models.webp)

## Limits

- Apex does not read scanned pages. It does not read `.doc`, `.xls` or `.ppt` files.
- Tested on one laptop. Phone access, connectors, web search and most of the listed models are tested without a real phone,
  service or run. A swarm is slower than one agent for a small job.
- A long window is slow. Reading slows as the window fills.
- Fast file edits do not make new text fast.
- A 4-bit KV cache lost the facts: 0 of 3 at 240,000 tokens.
- Free RAM falls close to zero in long runs. Close other programs first.
- The check of a cloud question cannot find a person's name or a rephrased secret. Read the question before you send it.
- A shell permission is a guardrail, not a sandbox.
- Images, audio and video are not built.
- Encryption of chats works on Windows. On Linux the files are plain, and only your account can read them.
- A web search without a key can meet a check for people. You answer it yourself, or you add your own search key.

## Reproduce

Run the tests:

```sh
python -m pip install -e ".[dev]"
python -m pytest tests -q
python -m ruff check apex_harness meta_harness tests
```

Run a benchmark after you build the engine and get the model. Close other programs first. Run one benchmark at a time.

```sh
# a full window; this script starts its own engine
python benchmarks/bench_filled_context.py --mode fast --no-think --marked --ctx 131072 --cpu-layers 28 --fill 120000

# the full 1M window; it takes hours
python benchmarks/bench_filled_context.py --mode fast --no-think --marked --ctx 1048576 --cpu-layers 52 --fill 1040000 --extra --cache-type-k q8_0 --cache-type-v q8_0

# start the engine, then run the coding, public and office tests
apex serve --mode fast --run
python benchmarks/bench_agent_tasks.py --label fast-32k
python benchmarks/bench_public.py run --label fast --tests ifbench lcb --n 40
python benchmarks/bench_public.py score --label fast
python benchmarks/bench_work.py --label fast
```

The public tests also need the question files and more packages. `benchmarks/public_tests.py` names the sources.
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the commands for new text and file edits.

## More

[Documentation](docs/README.md) · [Architecture](docs/ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md) ·
[Code from other projects](THIRD_PARTY_NOTICES.md) · Licence: MIT
