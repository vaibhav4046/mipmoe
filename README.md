# Apex

Apex runs a 30B AI model and a full agent harness on a laptop with a 6 GB graphics card and 16 GB of RAM. It codes,
researches and works as a team of agents. The model runs on your computer, and there is no subscription. Web research and
browsing send requests to the sites that they use.

**Measured on an RTX 3050 6 GB laptop with a 30B model:** 43 to 48 tok/s for new text, 100 to 110 tok/s for file edits, and
every hidden fact found in a 120,000-token window. The lower figure is the warm laptop.

![A saved agent session: it finds a bug, confirms the failing test, fixes the source and runs the tests again](docs/assets/agent_session.svg)

This is a saved session, drawn from [its transcript](benchmarks/results/agent_tasks.json).

## What it does

| | Command |
|---|---|
| **Coding agent** that reads, edits and tests a project, and asks before it changes anything | `apex agent` |
| **Team**: a planner splits a larger job, workers do the parts in private copies, a check and a review follow | `apex team "goal"` |
| **Research** report that keeps a claim only if its quote is found in the cited source | `apex research "question"` |
| **Browser** work on the pages that you allow | `apex agent --browser` |
| **Several prompts at once** | `apex swarm` |
| **Web UI** for chat, team runs, models and approvals | `apex start` |
| **Your other tools** on the local model, through OpenAI, Anthropic and Ollama endpoints | `apex connect opencode` |

## Results

| What | Result | Conditions |
|---|---|---|
| New text, Cascade-3 30B at 2 bits | **48.2 tok/s** cool, **43.1 tok/s** warm | 32K window, medians of 3; warm is 84 to 85 °C |
| File edits, same model | **110.2 tok/s** cool, **100.2 tok/s** warm | the old file supplies the drafts; 6 of 8 files exact; medians of 3 |
| Full 120,000-token window | 9 of 9 facts, 17.3 tok/s | median of 3 |
| Full 240,000-token window | 3 of 3 facts, 2.5 tok/s | 256K window, 8-bit KV, one run, hot card. A 1M window with 4-bit KV gave 0 of 3 |
| Project tasks, Qwen4 35B | 24 of 24 | before the latest agent changes |
| Instruction following (IFBench) | 47.5% (19 of 40) | its older, uncompressed sibling scores 80.4% on Artificial Analysis |
| Hard coding problems (LiveCodeBench) | 25% (10 of 40) | `apex solve` did not improve it: 4 against 5 of 20 |

The 2-bit compression makes a 30B model fit this laptop. It also costs quality, as the last two rows show.

All tables, conditions and result files: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Quick start

You need Python 3.10 or newer and an NVIDIA card with 6 GB.

```sh
git clone https://github.com/vaibhav4046/mipmoe
cd mipmoe
python -m pip install -e .
```

[Build the engine](#building-the-engine) once. Then:

```sh
apex setup                     # gets the model (9.7 GB, asks first), tests it, connects your tools
apex start                     # the model, the Web UI and the API
```

In your project folder, `apex agent` starts the coding agent. `apex agent -p "..."` runs one task without questions.

### A team for larger jobs

```sh
apex team "Add a CSV export to the report command, with tests" --folder . --check "python -m pytest -q"
```

1. The planner reads a copy of the project and divides the job into parts that never share a file.
2. Each worker edits its own copy, and your check command runs on the merged result.
3. The planner reviews the change and can order fixes twice.
4. You see the diff. Your project changes only when you accept it, and only if you did not edit the same files meanwhile.

A team has not been shown to be better than one agent on this machine. Use it when you want private copies and a
second review of a larger change.

### Sign-in

The Web UI and the API need a key, also on your own computer, so that a web page or another user cannot use your model.
`apex start` opens the browser with a one-use link. `apex connect` gives the key to a tool. If you connected a tool with an older
version, connect it again. `apex auth show` prints the key, and `APEX_AUTH=off` turns sign-in off.

While Apex is not running, another user of the same computer could open the same port and receive the key from a connected
tool. `apex auth rotate` makes a new key.

Serve presets:

Add `--run` to start the model. Without it, `serve` only prints the engine command.

| Command | For |
|---|---|
| `apex serve --mode raw-1m` | one stream, 1M window, KV in host RAM |
| `apex serve --mode fast-coding` | four agents at 32K each; needs [PolyStrata](https://github.com/simplexai-labs/PolyStrata) installed |
| `apex serve --mode fast` | everyday work: Cascade-3 30B, 32K window, about twice as fast as `resident-full` |
| `apex serve --mode resident-full` | careful work: Qwen4 35B, 32K window |
| `apex serve --mode resident-128k` | long documents and large files: Qwen4 35B, 128K window |
| `apex serve --mode resident-edit` | fast edits of existing files on the pruned REAP128 model |
| `apex serve --mode resident-write` | new code on the pruned REAP128 model, with the DFlash2 drafter |
| `apex serve --profile 4gb-vram` | 4 GB cards; designed for, not yet measured |

`resident-edit` and `resident-write` need a REAP128 GGUF made locally with `scripts/gguf_reap_slice.py`; it is not
published. `resident-write` also needs the drafter (790 MB download, 223 MB after conversion). The converter takes the
tokenizer from a folder that holds the `config.json` and tokenizer files of `Qwen/Qwen4-35B-A3B`:

```sh
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir tools/models/dflash2_hf
python tools/llama_src/convert_hf_to_gguf.py tools/models/dflash2_hf --target-model-dir <qwen4-tokenizer-folder> --outtype bf16 --outfile tools/models/dflash2_hf/DFlash2-bf16.gguf
cmake --build tools/llama_src/build --target llama-quantize
tools/llama_src/build/bin/llama-quantize tools/models/dflash2_hf/DFlash2-bf16.gguf tools/models/dflash2_hf/DFlash2-Q4_0.gguf Q4_0
```

### Building the engine

The llama.cpp changes ship as one patch against an upstream commit. On Windows the build needs Git, the
[NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) and Visual Studio 2022 or its Build Tools, with "Desktop
development with C++". The script finds them and compiles for the card in the machine.

```sh
git clone https://github.com/ggml-org/llama.cpp tools/llama_src
git -C tools/llama_src checkout 630552ef9d2c990b88a8fd75d34595082f6970ea
git -C tools/llama_src apply ../../engine/patches/llama_cpp_630552e.patch
scripts\build_llama_src.bat
```

On Linux, run `sh scripts/build_llama_src.sh` instead; that build has not been measured. On Windows, if LLVM (`clang-cl`) is
installed and the CPU has AVX-VNNI, the script also rebuilds the CPU library with clang, which gives the same output.

## The agent

`apex agent` has read, search, edit, shell and web tools, plan mode, permission rules, sub-agents, hooks, slash commands,
sessions, rewind and a headless JSON mode. [docs/HARNESS_GAP_AUDIT.md](docs/HARNESS_GAP_AUDIT.md) lists what is there and what is missing.

A small window fills up after a few file reads. The harness limits each tool result to an eighth of the window and removes
the oldest results first, with a note that says how to get them back.

- **Context pager** (`apex pager`): indexes a repository and selects the symbols a request needs.
- **Browser control** (`python -m apex_harness.browser.mcp`): an MCP server over Playwright. It opens local pages only until
  you allow an origin, treats page text as data, and refuses password and payment fields.
- **Model pool** (`apex pool`): lists models by size, says what fits a device, and picks a tier for a task.
- **Connectors** (`apex connect <app>`): point an installed coding tool at the local endpoint. Each write makes a
  timestamped backup first, and `apex restore` returns it byte for byte.
- **Governance** (`apex governance`): deny rules run first and nothing overrides them. Sending mail, submitting a
  job application, pushing and deleting wait for a human.
- **Local by default**: servers bind to `127.0.0.1`. Apex does not read other applications' credentials.

A shell command runs without asking only if it is a known read command with plain relative paths, or if you allowed it.
This is a guardrail, not a sandbox: if you allow a test runner, you allow the code that the agent writes.

## Development

```sh
python -m pip install -e ".[dev]"
python -m pytest tests -q
python -m ruff check apex_harness meta_harness tests
```

Documentation: [docs/README.md](docs/README.md). Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Contributing: [CONTRIBUTING.md](CONTRIBUTING.md).
Licence: MIT. Code from other projects: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
