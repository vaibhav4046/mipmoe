# Magnitude integration assessment (verified 2026-12-06)

## What it is
`magnitudedev/magnitude` (Apache 2.0, Rust, ~10k stars) is an inference engine
that spreads GGUF models across GPU VRAM, system RAM and NVMe SSD. It supports
NVIDIA Ampere (our RTX 3050 is sm_86), AMD/Intel Vulkan, Apple Metal and CPU-only,
and exposes an OpenAI-compatible API. It connects to OpenCode, Hermes, Codex and
other agents directly. Source: https://github.com/magnitudedev/magnitude

**Status here:** repo and docs opened live; Magnitude was **not installed or
benchmarked** on this laptop. No speed number from Magnitude is repeated as fact.

## Relevance to MipMoE
Magnitude is solving the same physics problem we are, with a production Rust
implementation. Our Phase 8 diagnosis measured free RAM collapsing to 0.10–0.35 GB
and 66–515 MB/s disk reads — exactly the `mmap` page-cache thrashing Magnitude's
tiered streaming is designed to avoid.

| Magnitude mechanism | MipMoE equivalent | Gap / action |
|---|---|---|
| GPU / RAM / NVMe expert tiers | `engine/scheduler` VRAM hot cache + CPU tier; `engine/kv` RAM+NVMe blocks | Adopt their tier-sizing heuristic once a Magnitude build is authorized |
| Predicted expert prefetch ahead of need | Not implemented in our scheduler | Highest-value next feature (cross-layer lookahead) |
| Direct uncached SSD reads instead of OS swap | Our `QSAPagedKV` uses buffered `pread` on Windows | Prototype `FILE_FLAG_NO_BUFFERING` / O_DIRECT path |
| Per-chip kernel tuning at model download | Fixed MSVC AVX2 kernel + `--stream` autotune | Add a one-time autotuner that picks `ub` / threads from measured roofline |
| Speculative drafter pairing per model | Not implemented | Evaluate after tiering is stable |
| Elastic KV + shared prefix cache | `--slot-save-path`, `/kv/1m-budget`, QSA block pager | Compare with Magnitude's KV flexing under agent workloads |
| OpenAI-compatible API for agents | Our guardrail gateway already provides this | Drop-in: point agents at either engine |

## Integration path (no code changes required to agents)
1. Keep `http://127.0.0.1:8080/v1` as the agent-facing endpoint.
2. Set `MIPMOE_BACKEND_URL` to Magnitude's OpenAI endpoint to use Magnitude as
   the execution backend while retaining our guardrails, telemetry and UI.
3. Alternatively, configure OpenCode/Hermes directly against Magnitude using the
   existing `configs/opencode.json` / `configs/hermes_agent.yaml` with a changed
   `baseURL`; the context limits stay >= 16384.

## Honest boundary
We did not run Magnitude, so we make no claim that it reaches >100 tok/s on this
machine. Its own docs say speed depends on the machine and model, and that a
model larger than memory streams slower than one that fits. The measured ceiling
on this host remains the llama-server numbers in `docs/VERIFICATION_REPORT.md`.
