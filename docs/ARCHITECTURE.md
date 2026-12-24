# Architecture

Apex has two parts. The engine is llama.cpp with one patch. The harness (`apex_harness/`) puts a coding agent, an API gateway
and a Web UI in front of it.

![Clients, gateway, governance, routing, backends and memory tiers](assets/architecture.svg)

## The model and the memory of the laptop

Qwen4-35B-A3B has 40 blocks: 30 use a recurrent layer (Gated DeltaNet) and 10 use sparse attention (QSA). Each block has
256 experts, and a token uses 8 of them. The 2-bit file is 21.8 GiB:

| Part | Size | Read for each token |
|---|---|---|
| Routed experts | 9.09 GiB | 291 MiB |
| Embedding table for each layer | 10.73 GiB | a few rows |
| Everything else (attention, DeltaNet, shared experts, router, output head) | 1.96 GiB | 1731 MiB |

All sizes are from `benchmarks/results/p0_byte_audit.json`. The laptop can deliver them at these speeds:

| Path | Measured | Evidence |
|---|---|---|
| GPU memory, read | 163.5 GB/s | `benchmarks/results/cuda_kernel_v3_latest.json` |
| Host RAM | 30 to 34 GB/s, by method | `benchmarks/results/roofline_latest.json`, `BASELINE_FACTS.json` |
| RAM to GPU over PCIe | 12.9 GB/s | `BASELINE_FACTS.json` |
| NVMe SSD | 1.65 to 1.88 GB/s | `benchmarks/results/roofline_latest.json` |

So the placement rule is simple. The parts that every token reads go to the GPU. The experts fill what is left of the GPU,
and the CPU computes the others where they are, in host RAM. Copying them to the GPU would be slower than computing them.
`serve --mode resident-full` puts 14 of the 40 expert layers on the GPU and 26 on the CPU.

## The engine

`engine/patches/llama_cpp_630552e.patch` applies to one upstream commit of llama.cpp. It adds:

| Change | Code in the patched tree | Effect |
|---|---|---|
| Host KV tier | `src/llama-kv-tier.*`, `src/llama-kv-cache.*` | At a 1M window, K and V stay in host RAM. A small active part is raw and the rest is stored as `Q3_K` rows. The rows are decoded when attention reads them. |
| Pooled index keys on the GPU | `src/llama-memory-hybrid-idx.*`, `src/models/qwen4exp.cpp` | Sparse attention scans one key for each group of 4 tokens. |
| Faster sparse attention on the CPU | `ggml/src/ggml-cpu/ops.cpp` | Unpacks only the selected rows, with AVX2. |
| N-gram drafts that roll back | `common/common.h` | A rejected draft does not need a state checkpoint. |
| Work sharing for one token | `ggml/src/ggml-cpu/ggml-cpu.c` | Smaller chunks, so the fast cores of a hybrid CPU take work from the slow ones. |

`serve` starts the engine and then prepares host RAM: it drops the pages that the GPU already holds, and reads the CPU
experts in file order (`apex_harness/daemon/workingset.py`). [INVENTION_REPORT.md](INVENTION_REPORT.md) has the measurements.

The kernels in `engine/kernels/` are standalone experiments. The serving engine does not use them.

## The harness

| Part | Code | What it does |
|---|---|---|
| Gateway | `apex_harness/server/app.py` | OpenAI Chat and Responses, Anthropic Messages and Ollama endpoints on one port. It repairs tool calls and returns 503 when no engine runs. `apex serve-api` starts it on port 8081. |
| Agent | `apex_harness/agent/` | The coding agent: tools, permissions, plan mode, sub-agents, sessions, compaction. It takes messages while it works and runs background commands. |
| Documents | `apex_harness/vault/text.py` | Reads PDF, Word (.docx), Excel (.xlsx) and PowerPoint (.pptx) files. It does not read scanned pages. |
| Web chat | `apex_harness/server/agent_api.py` | The Chat page runs the agent in one folder, with approval and stop. `apex start` opens it. |
| Cloud question | `apex_harness/agent/cloud.py` | Checks a question for a cloud model. A person sends it by hand. |
| Web UI | `apex_harness/server/ui_pages.py` | Local pages for speed, models, connectors, approvals and the audit log. `apex ui` starts it on port 8088. |
| Governance | `apex_harness/governance/` | Deny rules, an approval gate and a hash-chained log. The log shows tampering; it does not prevent it. |
| Backends | `apex_harness/backends/` | One adapter for each engine. `apex doctor --deep` lists the engines that it finds. |
| Connectors | `apex_harness/connectors/` | Point an installed coding tool at the gateway. Each write makes a backup first. |
| Context pager | `apex_harness/context_pager/` | Selects the parts of a repository that a request needs. |
| Browser | `apex_harness/browser/` | Browser control as an MCP server. |
| Jobs and vault | `apex_harness/mcp_tools/jobs/`, `apex_harness/vault/` | A local store and an approval queue. Nothing is sent without a person's approval. |
| Meta-Harness | `meta_harness/` | Searches over agent prompts and settings, with a fixed evaluation set. |

The gateway and the Web UI bind to `127.0.0.1` by default and refuse a request that arrives under another host name.

## Folders

| Folder | Content |
|---|---|
| `apex_harness/` | the installed package |
| `engine/` | the engine patch, standalone kernels and prototypes |
| `benchmarks/`, `benchmarks/results/` | benchmark scripts and every saved result |
| `scripts/` | engine build, model slicing, charts |
| `registry/models.json` | known models, file sizes and where each speed was measured |
| `server/` | an earlier proxy with memory guards |
| `tests/` | `python -m pytest tests -q` |
