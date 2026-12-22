# MipMoE architecture and physics

This is the single architecture document. It covers the physical constraints, the memory hierarchy, kernel designs and falsified hypotheses behind MipMoE, then the harness (`mipmoe/`) that serves the engine to coding agents. Every hardware number was measured on the reference consumer host and cited to its JSON artifact in `benchmarks/results/` (or to `ASTRA_BUILD_LEDGER.json`, which summarises them).

![MipMoE system architecture: clients, five-protocol gateway, governance, routing, backends, memory tiers, tokenomics side channel](assets/architecture.svg)

## 1. Governing inequality and measured roofline

Batch-1 autoregressive LLM decode is strictly memory-bandwidth bound, not compute bound:

```text
max tok/s  <=  (effective bandwidth of slowest active pipe / bytes read per token)
               * accepted speculative tokens per step
```

### Reference host measured roofline
Host: **Lenovo LOQ, Windows 11, Intel i5-12450HX, 15.71 GiB DDR5 RAM, NVIDIA RTX 3050 Laptop 6 GiB (`sm_86`, 96-bit bus, 20 SMs, 1.50 MiB L2, 7001 MHz)**.
Model: **Qwen4-35B-A3B-UD-IQ2_XXS** (`21.79 GiB` across 2 GGUF shards: `8.67 GiB` routed experts, `11.52 GiB` PLE engram, `1.53 GiB` dense trunk).

> **Revised Physical Roofline (`VERIFICATION_EVIDENCE.json`):** `BASELINE_FACTS.json` initially estimated `0.75 GB/tok` (`3B` active @ 2-bit -> `218 tok/s`). Actual measured per-token VRAM reads in `UD-IQ2_XXS` are **`2.044 GB/token`** = **`1.78 GB`** (`1,698.81 MiB`) dense trunk + `output.weight` (`Q4_K/Q6_K/Q8_0/F32`, **87% of bytes**) + **`0.264 GB`** (8 active 2-bit experts, **13%**). That sets the **absolute batch=1 hardware speed-of-light ceiling on RTX 3050 (`163.54 GB/s`) at `80.0 tok/s` (`12.5 ms/tok`)**.

| Pipe / Metric | Measured Bandwidth | Ceiling (`2.044 GB/tok` actual) | Ceiling (`0.75 GB/tok` ideal 2b) | Source Artifact |
|---|---:|---:|---:|---|
| GPU VRAM theoretical (`96-bit × 7001 MHz`) | `168.00 GB/s` | `82.2 tok/s` | `224.0 tok/s` | `BASELINE_FACTS.json` |
| GPU VRAM peak read (`stream_peak.exe`) | `163.36–163.54 GB/s` | **`80.0 tok/s`** | `217.9 tok/s` | `cuda_kernel_v3_latest.json`, `VERIFICATION_EVIDENCE.json` |
| **MipMoE CUDA v3 4-bit DRAM-resident GEMV** | **`153.02 GB/s`** (`93.7%` peak) | `74.9 tok/s` *(kernel)* | `204.0 tok/s` *(kernel)* | `cuda_kernel_v3_latest.json` |
| **MipMoE CUDA v3 2-bit DRAM-resident GEMV** | **`125.34 GB/s`** (`76.7%` peak) | `61.3 tok/s` *(kernel)* | `167.1 tok/s` *(kernel)* | `cuda_kernel_v3_latest.json` |
| MipMoE CUDA v1 4-bit GEMV (`lod_bitplane_gemv_opt`) | `104.15 GB/s` (`63.7%` peak) | `51.0 tok/s` *(kernel)* | `139.0 tok/s` *(kernel)* | `cuda_kernel_optimization_latest.json` |
| Host DDR5 RAM (OpenMP STREAM) | `33.91 GB/s` (`30.0 GB/s` @ 256 MB) | `16.6 tok/s` | `45.2 tok/s` | `BASELINE_FACTS.json`, `roofline_latest.json` |
| PCIe Host-to-Device (H2D) | `12.90 GB/s` | `6.3 tok/s` | `17.2 tok/s` | `BASELINE_FACTS.json` |
| NVMe Sequential Read | `1.65–1.88 GB/s` | `0.9 tok/s` | `2.5 tok/s` | `BASELINE_FACTS.json`, `roofline_latest.json` |

STREAM figures for host RAM differ by method: `30.0 GB/s` at a 256 MB working set (`roofline_latest.json`), `31.57 GB/s` (RAM tier in `m14_byte_audit.json`) and `33.91 GB/s` (OpenMP STREAM, `BASELINE_FACTS.json`). Quote the number with its artifact.

**The two physical walls:**
1. **Wall-1 (Context / KV Memory):** Naive engines allocate KV caches across all 41 layers (`14.0 GiB` + `4800 MiB` compute buffer in `llama.cpp`; `37.32–54 GiB` host mirrors in stock `Colibri`), blowing past 16 GiB RAM before reaching 1M tokens.
2. **Wall-2 (Expert Residency / Weight Bandwidth):** `8.67 GiB` of routed IQ2_XXS experts exceed the `~4.2 GiB` usable VRAM budget on a 6 GiB GPU (`4608 MiB` safe cap after `1536 MiB` Windows DWM headroom), forcing weights to stream over `12.9 GB/s` PCIe or `33.9 GB/s` DDR5 instead of reading from `163.4 GB/s` GDDR6.

## 2. Harness architecture (`mipmoe/`)

The diagram above is the request path. Sections 3 onward describe the engine beneath it.

| Layer | Code | What it does |
|---|---|---|
| Gateway | `mipmoe/server/app.py` (:8081) | Five protocols: OpenAI chat `/v1/chat/completions`, OpenAI Responses `/v1/responses`, Anthropic `/v1/messages` (tool_use, `cache_control` accepted, `claude-*` aliases mapped to the registry model), Ollama `/api/chat` and `/api/generate`, and MCP over stdio (`mipmoe mcp-server`, `mipmoe/mcp_server.py`). Returns an honest 503 when no backend is reachable. |
| Governance | `mipmoe/governance/` | Pure ASGI middleware plus `guard_mcp_call`. Task-scoped manifests (deny wins, default-deny, `delete_weights` / `submit_external` / `spend` can never be allowed), loopback-only peers, and a SHA-256 hash-chained provenance log with `verify_chain()`. Mode `MIPMOE_GOVERNANCE=off|audit|enforce|auto`. Tamper-evident, not tamper-proof. |
| Routing | `mipmoe/router.py`, `mipmoe/workflows/neuro_router.py` | The workload router labels a request coding, research or chat and emits a plan (pager budget, prefix cache, backend). The System 1 / System 2 router (`fast`, `deep`, `swarm`, `chief_of_staff`) is a library and CLI (`mipmoe workflow route`); `chief_of_staff` always needs human approval. Weights are heuristics, not tuned on benchmarks. |
| Backends | `mipmoe/backends/` | One adapter per engine: llama, Mantissa, Pithos, PolyStrata, Strata, plus betelgeuse, magnitude, deimos and vllm. `mipmoe doctor --deep` reports which are installed on a host. |
| Tokenomics | `mipmoe/tokenomics/` | Middleware times real gateway responses and reads the backend's usage fields. `GET /metrics/tokenomics` reports single-stream and swarm tok/s separately, TTFT, prefix-cache hit, VRAM and shared-GPU spill, RAM and pagefile, GPU temperature, and a cloud-cost figure labelled ESTIMATE ONLY. Fields with no data are `null`. |
| Control Center | `mipmoe/server/ui_pages.py`, `ui_static/` (:8088, `/ui/`) | Self-contained pages, no CDN, inline SVG icons: tokenomics, model hub (standard, uncensored, LoRA state, 4 GB and 6 GB fit), telemetry, provenance and permissions, vault, job approval queue, connectors. |
| Connectors | `mipmoe/connectors/` | 13 apps (Claude Code, Codex CLI, Hermes, OpenClaw, OpenCode, Antigravity, Cursor, Cline, Roo, Pi, Ollama, OpenAI-compatible, Anthropic-compatible). Every write is preceded by a timestamped `.bak`, merges preserve unrelated settings, and restore returns the backup byte for byte and proves it by SHA-256. |
| Vault and jobs | `mipmoe/vault/`, `mipmoe/mcp_tools/jobs/` | On-device SQLite store with BM25, symbol and optional vector search. The job gate is the only place an application can leave the machine, and it needs a human approval record for the exact CV hash. The only built-in submitter is a dry run. |
| Context pager, swarm, watchdog, meta-loop | `mipmoe/context_pager/`, `mipmoe/swarm/`, `mipmoe/watchdog.py`, `mipmoe/meta_loop.py` | Budgeted symbol-level context selection with prefix cache and suffix-drafted edit verification; concurrent prompt fan-out with measured timing; a VRAM and thermal guard with idle KV shrink; a config search that keeps wins and rolls back the rest. |

Swarm scaling depends on whether the backend really batches (`benchmarks/results/backend_shootout.json`): Mantissa without `--parallel` queues four requests into one conversation, 8.31 tok/s aggregate against 8.6 single. PolyStrata with `--batch 4` decodes them together: 10.9 tok/s aggregate warm against 8.45 single, and 7.27 cold against 2.19 single. Single-stream, speculative-code and swarm-aggregate figures are never mixed; the charts in `docs/assets/` are regenerated from the JSON by `scripts/make_charts.py`.

## 3. Engine memory hierarchy

Two front ends exist: the protocol hub above (:8081, the target of every connector) and `server/guardrail_proxy.py` (:8080, RAM and VRAM guardrails plus the earlier `server/ui/index.html`). The diagram shows the guardrail path and the engine behind it.

```mermaid
flowchart TB
    subgraph Clients["Drop-In Agent Clients"]
        OC["OpenCode (configs/opencode.json)"]
        CL["Cline / DeepSeek Harness"]
        HM["Hermes Agent (configs/hermes_agent.yaml)"]
    end

    subgraph Proxy["MipMoE Guardrail Gateway (:8080/v1)"]
        HW["Hardware Probe<br/>VRAM 64-MiB align · 1536 MiB Windows headroom"]
        GR["RAM/VRAM Guardrails<br/>503/400/502 · SSE passthrough · /metrics"]
        UI["Control Center UI (server/ui/index.html)"]
    end

    subgraph Runtime["Local Inference Engine (:8081)"]
        ENG["llama-server / Colibri CUDA / Mock Backend"]
        REAP["40-Layer REAP-Sliced Experts<br/>M=128 (~4.3 GiB, zero re-quant loss)"]
        KRN["CUDA v3 Bit-Plane LOD GEMV<br/>uint4 · fused gate/up · batched CUDA Graph"]
        QSA["Compact QSA-Only KV<br/>10 QSA layers · 30 fixed-state GDN layers"]
    end

    subgraph Tiers["Three-Tier Consumer Memory Hierarchy"]
        VRAM["Tier 0: GDDR6 VRAM (6 GiB / 4.6 GiB safe · 163.4 GB/s)<br/>Dense trunk (1.53 GiB) · GDN state · Hot experts · QSA indexer (64 MiB) + active slab (6 MiB)"]
        RAM["Tier 1: DDR5 System RAM (15.7 GiB · 33.9 GB/s)<br/>Cold experts (CPU miss path) · Compact QSA KV (4.30 GiB @ 1M, ggml Q3_K rows)"]
        SSD["Tier 2: NVMe SSD (1.88 GB/s)<br/>PLE Engram (11.52 GiB) · Cold mmap shards · Checkpoints"]
    end

    OC & CL & HM -->|"OpenAI HTTP/SSE"| GR
    HW --> GR
    GR --> UI
    GR -->|"Loopback :8081"| ENG
    ENG --- REAP & KRN & QSA
    REAP & KRN --> VRAM
    QSA --> VRAM
    QSA -->|"Sparse top-512 block fetch (0.1953%)"| RAM
    ENG -->|"Cold miss / engram mmap"| SSD
```

## 4. Wall-1: compact QSA-only 1M context

Qwen4-35B-A3B is a hybrid architecture (`qwen4exp`, 41 blocks = 40 trunk layers + MTP):
- **30 Gated DeltaNet (GDN) linear layers:** Fixed-size recurrent state regardless of context length (~60 MiB total). **Zero token-indexed KV cache needed.**
- **10 Query-Sparse Attention (QSA) layers:** `2` KV heads, `head_dim = 256`, `4`-token blocks, selecting only **`top_k = 2048` tokens (`512` blocks = `0.1953%` of 1M context)** per decode step via a 4-head, 128-dim block indexer.

```mermaid
flowchart LR
    TOK["Decode Token h_t"] --> GDN["30 GDN Layers<br/>Fixed O(1) recurrent state"]
    TOK --> IDX["10 QSA Indexers<br/>INT4 in VRAM (64 MiB)"]
    IDX -->|"Select top-512 blocks<br/>(2048 / 1,048,576 = 0.1953%)"| SLAB["Selected rows<br/>decoded on read"]
    RAMKV["Cold 1M QSA KV<br/>4.30 GiB @ 3.44 bpw (ggml Q3_K)<br/>vs 14.0 GiB llama.cpp / 37.3 GiB Colibri"] -->|"Sparse block gather"| SLAB
    SLAB --> ATTN["QSA Attention Output"]
```

### Measured KV Footprint at 1M Context (`1,048,576` tokens)

| Design / Engine | Scope | Host RAM / Cold KV | Active VRAM Slab | Source |
|---|---|---:|---:|---|
| Stock `Colibri` (f32 canonical) | Attention layers | `~54.0 GiB` (OOM) | — | `BASELINE_FACTS.json` (`qwen38_core.h:6097-6109`) |
| Stock `Colibri` (f16 mirrors) | Attention mirrors | `37.32 GiB` (OOM) | — | `ASTRA_BUILD_LEDGER.json` (M18) |
| `llama.cpp` (`q4_0` KV) | All 41 layers | `14.00 GiB` + `4800 MiB` compute | — | `BASELINE_FACTS.json` |
| **Colibri `kv_compact.h` (`Q38_KV=q4`)** | **10 QSA layers (`q4_0` + INT8 `PK`)** | **`5.95 GiB`** est @ 1M (`2.65 GB` RSS live) | **`80.0 MiB`** (`4096`-tok FP16 slab) | Verified live (`#15`, `2.61 tok/s` @ 1M, `4625 MiB` VRAM) |
| **Colibri `kv_compact.h` (`Q38_KV=seal2`)** | **10 QSA layers (`16×256` FWHT + 2-bit)** | **`3.29 GiB`** est @ 1M (`2.65 GB` RSS live) | **`80.0 MiB`** (`4096`-tok FP16 slab) | Verified live (`#15`, `2.33 tok/s` @ 1M, `4625 MiB` VRAM) |
| MipMoE `qsa_mmu.py` prototype | 10 QSA layers | `5.00 GiB` cold arena | `350.0 MiB` pinned | `ASTRA_BUILD_LEDGER.json` (M2) |

Direct unbuffered NVMe engram reads measured `332.3 us/token` (`4.41 MiB/s`) on this DRAM-less NVMe — confirming cold KV must live in DDR5 RAM , not NVMe, for low-latency decode.

The 1M tiers are implemented by `engine/kv/qsa_paged_kv.py` (RAM hot tier with NVMe backing file) and measured by `benchmarks/kv_1m_bench.py`. Stock `llama-server -c 1048576` still allocates KV eagerly; the launcher prints an explicit warning. The host KV tier (`MIPMOE_KV_TIER`) cut Windows shared-GPU spill from 13,896 MiB to 5,701 MiB at 1M context in the recorded profile (`docs/assets/spill.png`).

## 5. Wall-2: VRAM-resident experts and bit-plane LOD kernels

### 5.1 Group-Wise Bit-Plane LOD Format (`engine/repacker/bitplane_repacker.py`)
For a weight matrix $W \in \mathbb{R}^{M \times K}$ with `group_size = 128`:
- `q4 = clip(round((W - zp) / scale), 0, 15)`
- `lod0_2bit = pack((q4 >> 2) & 0x3)` — base 2-bit plane (4 codes/byte), reconstructed at bucket midpoint `msb * 4 + 1.5`.
- `lod1_2bit = pack(q4 & 0x3)` — residual 2-bit plane; `(lod0 << 2) | lod1` is **bit-exact** to `q4`.

Dynamic LOD allocation (`engine/scheduler/lod_allocator.py`, `cb_sec_allocator.py`) pins high-gate experts at 4-bit (`LOD-0 + LOD-1`) and tail experts at 2-bit (`LOD-0`), reducing active bytes by `39.64%` vs. uniform 4-bit (`2.4146` effective bpw in `trace_replay_latest.json`).

### 5.2 CUDA Bit-Plane GEMV Kernel Evolution (`engine/kernels/lod_bitplane_gemv_v3.cu`)
Measured on RTX 3050 Laptop 6 GiB (`sm_86`, peak read `163.36 GB/s`):

| Version | Key Optimizations | 2-bit GB/s | 4-bit GB/s | % of Peak Read | Parity |
|---|---|---:|---:|---:|---|
| Stock baseline (`lod_bitplane_gemv.cu`) | Naive byte unpack, per-weight dequant | `15.71` | `28.83` | `9.6% / 17.6%` | ref |
| v1 (`lod_bitplane_gemv_opt.cu`) | `template<bool USE_LOD1>`, hoisted `scales`/`zp`, algebraic factorization $z\sum x + s\sum qx$, 16 KB smem activation | `76.80` (`4.9x`) | `104.15` (`3.6x`) | `47.0% / 63.7%` | `0/4096` mismatches |
| v2 (transposed smem) | Transposed shared activation removing 16-way bank conflicts | `84.05` | `116.35` | `51.4% / 71.2%` | `0/4096` mismatches |
| **v3 (`lod_bitplane_gemv_v3.cu`, L2 `4096×4096` graph)** | `uint4` 128-bit vectorized loads, CUDA Graph | `116.56` | `138.51` | `71.4% / 84.8%` | `max_abs=0.000000` |
| **v3 (`lod_bitplane_gemv_v3.cu`, DRAM `16384×4096` graph)** | Cache-busting `>16 MiB` working set (`>> 1.5 MiB` L2) | **`125.34`** | **`153.02`** | **`76.7% / 93.7%`** | `max_abs=0.000000` |

In full 9-expert MoE layer dispatch (8 routed + 1 shared, batched CUDA Graph, `cuda_kernel_v3_latest.json`):
- **2-bit batched graph:** `0.0704 ms/layer` (`40L = 2.82 ms` -> `355.1 tok/s` MoE-only kernel ceiling, `125.67 GB/s` total).
- **4-bit batched graph:** `0.1098 ms/layer` (`40L = 4.39 ms` -> `227.6 tok/s` MoE-only kernel ceiling, `144.97 GB/s` total).
- **Contiguous expert repack (`benchmarks/moe_decode_live.py`):** Real Qwen4 layer-0 experts sped up `1011 ms -> 16.94 ms` (**`59.67x`**).

### 5.3 40-Layer REAP Saliency & Zero-Loss GGUF Slicing (`scripts/reap_40layer_profile.py`, `scripts/gguf_reap_slice.py`)
To fit routed experts into the `~4.2 GiB` VRAM budget without re-quantization degradation, MipMoE scores every expert across all 40 trunk layers using real Colibri `Q38_ACT_DUMP` hidden states (`24` calibration prompts / `1,461` tokens; `8` validation prompts / `291` tokens):

$$S_{l,j} = \frac{1}{N_{\text{cal}}} \sum_{t:\, j \in \text{top8}(t)} g_{l,j}(x_t) \cdot \|E_{l,j}(x_t)\|_2$$

`scripts/gguf_reap_slice.py` then slices `blk.{0..39}.ffn_{gate,up,down}_exps.weight` and `blk.{0..39}.ffn_gate_inp.weight` in **raw quantized IQ2_XXS bytes** (zero re-quantization loss) and updates `qwen4exp.expert_count` to `M`:

| Surviving Experts (`M` of 256) | Held-Out PPL (Delta) | Mean Layer Median Cosine | Min Layer Cosine (Worst Layer) | Layers `< 0.95` | 6 GB VRAM Fit |
|---:|---:|---:|---:|---:|---|
| **Baseline `M=256`** | **`4.6255 ± 0.349`** (ref) | `1.0000` | `1.0000` | `0 / 40` | No (`8.67 GiB`) |
| **`M=128` (50%)** | `5.0610 ± 0.384` (**`+9.42%`**) | **`0.9755`** | `0.9371` (Layer 21) | `1 / 40` (L21) | **NO** (`5991 MiB` + `966 MiB` Shared) |
| `M=104` (40.6%) | `5.5811 ± 0.443` (**`+20.66%`**) | `0.9489` | `0.9013` (Layer 21) | `19 / 40` | Marginal (`5613–5797 MiB`) |
| `M=96` (37.5%) | `5.7029 ± 0.456` (**`+23.29%`**) | `0.9372` | `0.8915` (Layer 21) | `27 / 40` | Yes (`5333–5587 MiB`) |

*Control check (`exp_domain_pruning_real_qwen4.json` at layer 0):* REAP-rerouted `M=128` achieves `1.000` (enterprise) / `0.99791` (general) cosine, whereas a random `M=128` mask collapses to `0.27083` — proving saliency-guided selection is load-bearing.

### 5.4 Game-engine mapping

| Game-engine trick | MipMoE equivalent | Status |
|---|---|---|
| Frustum culling | Sparse MoE routing (top-8 of 256 experts) | In model weights |
| Mipmaps / LOD | Group-wise bit planes: LOD-0 2-bit base + LOD-1 2-bit residual; high-gate experts 4-bit, tail 2-bit | `engine/repacker`, `engine/scheduler` |
| Predictive streaming | Cross-layer gate lookahead + async DMA prefetch | Not implemented; gap in `docs/REVERSE_ENGINEERING_NOTES.md` |
| Out-of-core assets | SSD-resident engram / cold shards | Provided by llama.cpp / deimos-stream style offload |
| Frame generation | MTP / DFlash2 speculative verification | External engine feature; not reimplemented |

A game texture stays valid across frames because the player cannot teleport. An
LLM traverses all layers every 15-30 ms and semantics teleport each token, so the
amortization window that makes open-world streaming work does not exist here.

### 5.5 Bit-plane format details

For a weight matrix `W [M, K]` and `group_size = 128` (clamped to `K` when smaller):

```
scales, zero_points : float32 [M, K / group_size]
q4[m,k] = clip(round((W[m,k] - zp[m,g]) / scale[m,g]), 0, 15)
lod0_2bit = pack((q4 >> 2) & 0x3)     # top 2 bits, 4 codes per uint8 byte
lod1_2bit = pack(q4 & 0x3)            # bottom 2 residual bits
decode_4bit_codes = (lod0 << 2) | lod1   # bit-exact
```

LOD-0 alone reconstructs `msb*4 + 1.5` (midpoint of the discarded bucket).
Both planes reconstruct the exact 4-bit integer codes. `export_parity_fixture()`
writes a little-endian binary fixture that the C++ kernel loads for cross-language
verification.

### 5.6 Dynamic LOD allocation

For routed experts with normalized gate weights `g_e` and offline residual errors
`eps(e,b)`:

```
risk = sum_e g_e^2 * eps(e, b_e)          # b_e = 2 initially
while risk > budget:
    upgrade e* = argmax [g_e^2 (eps(e,2) - eps(e,4)) / delta_bytes]
```

Cache policies: `mrs` (decaying Minus-Recent-Score, default), `lru`, and
`tinylfu_sketch` (frequency + recency admission). Cold low-gate misses are routed
to `ram_cpu`, executing them from DDR5 after an ~8 KB activation transfer instead
of pulling megabytes of weights across PCIe.

## 6. Guardrail gateway and Windows memory safety (`server/`)

On Windows WDDM, exceeding physical VRAM does not crash cleanly — the driver silently pages tensors into **Shared GPU Memory** (DDR5 over PCIe), collapsing throughput by 5–10x without raising an error.
- `server/hardware_probe.py` enforces `64 MiB` cache alignment, reserves `1536 MiB` Windows headroom (`768 MiB` Linux), and computes a safe VRAM budget (`4608 MiB` on 6 GiB RTX 3050).
- `server/guardrail_proxy.py` exposes OpenAI-compatible `:8080/v1`, enforces RAM/VRAM floors (`503/400/502`), streams SSE, tracks token accounting, and serves the Control Center UI (`server/ui/index.html`) + `/metrics`.

## 7. Falsified designs (do not rebuild these)

Every dead end below was implemented, tested on real Qwen4-35B-A3B weights or live engines, and rejected by evidence:

| Hypothesis | Verdict | Measured Result | Root Cause | Artifact |
|---|---|---|---|---|
| **MoBE-Delta-1Bit** (cluster centroid + 1-bit sign residual) | **FALSIFIED** | Cosine `0.53036` (`0.0121` centroid-only) at `1.263 bpw` vs `0.985` gate | 1-bit sign captures at most $2/\pi = 63.7\%$ of Gaussian residual variance | `probe_a_mobe_delta.json` |
| **SLBF** (shared low-rank basis on IQ2_XXS experts) | **NO-GO** | Cosine `0.567` at 50% compression; `6.3 GiB` at 40% | Already-quantized 2-bit experts lack low-rank cross-expert redundancy | `ASTRA_BUILD_LEDGER.json` (M9) |
| **dtANS** (entropy coding on IQ2_XXS weights) | **NO-GO** | `zlib` multiplier `1.002x` | 2-bit weights are already near Shannon entropy | `ASTRA_BUILD_LEDGER.json` (M9) |
| **ACE / Adaptive-k** (gate-mass expert skipping alone) | **NO-GO alone** | `mean_k = 4.248` @ 90% mass, but fixed `k=6` cosine = `0.87608` | Dropping tail experts without verify/draft recovery breaks `0.985` gate | `adaptive_k_real_qwen4.json` |
| **CPU T-MAC LUT** (`cpu_tmac_lut_lod.cpp`) | **NOT ADOPTED** | `0.89 GB/s` (correct: `3.9e-6` max rel err) | Slower than AVX2 `vpmaddubsw` on i5-12450HX | `ASTRA_BUILD_LEDGER.json` (M3) |
| **Naive `ngram` / 1-token `MTP`** on offloaded MoE | **NO-GO (RETRACTED)** | Clean RAM: `draft_mtp` `0.72x` on code (`1.66` vs `2.309`), `0.30x` on prose (`1.569` vs `5.204`) | Multi-token verification multiplies expert misses over PCIe; earlier `2.68x` was a RAM-pressure ordering artifact | `ASTRA_BUILD_LEDGER.json` (M16) |
| **CPU thread scaling at 1M** (`8` vs `12` threads) | **NO GAIN** | `1.044` vs `1.051 tok/s` (`+0.7%`) | 1M decode is PCIe/expert-stream bound, not CPU-compute bound | `ASTRA_BUILD_LEDGER.json` (M15) |

The full list of closed levers, with the rule for reopening them, is in `CLAUDE.md`.

## 8. Measured versus not measured

Measured: group-wise MSE improvement, bit-exact codes, allocator statistics, Python and C++ parity, C++ STREAM, roofline JSON, trace replay, backend shootout, PolyStrata fast-coding matrix, host KV tier profile.

Not measured: 100 tok/s for a single stream on the unpruned model, at any context, and any filled 1M prompt. Two labelled results sit near or above 100 and must keep their labels: the swarm aggregate of REAP96, which fails the quality gate (`benchmarks/results/resident_swarm.json`), and speculative file edits on the pruned REAP128 at 8K, median 116.6 tok/s (`benchmarks/results/resident_code_edit.json`). The `typeperf` shared-GPU spill parser used by tokenomics is tested against a synthetic CSV and has not been validated against a long live capture.

## 9. Repository map

| Directory | Responsibility |
|---|---|
| `engine/kernels/` | CUDA v1/v2/v3 bit-plane LOD GEMV (`lod_bitplane_gemv_v3.cu`), `stream_peak.cu`, AVX2 & T-MAC CPU kernels |
| `engine/kv/` | `qsa_mmu.py`, `qsa_paged_kv.py`, `async_recall_scheduler.py` |
| `engine/repacker/` | Group-wise bit-plane repacker (`bitplane_repacker.py`), GGUF IQ2 dequantizer (`gguf_dequant.py`) |
| `engine/scheduler/` | Dynamic LOD allocator (`lod_allocator.py`), `cb_sec_allocator.py`, `gate_margin_router.py` |
| `engine/speculative/`, `engine/looping/`, `engine/calibration/` | Explicitly labeled synthetic research prototypes (drafter LoRA, entropy loop gate, router calibrator) |
| `server/` | `hardware_probe.py`, `guardrail_proxy.py` (`:8080/v1`), Control Center UI (`server/ui/index.html`), `mock_backend.py` |
| `scripts/` | `launch.py`, `verify_all.py`, `reap_40layer_profile.py`, `gguf_reap_slice.py`, `long_generation_ledger.py`, build scripts |
| `benchmarks/` | `roofline.py`, `trace_replay.py`, `moe_decode_live.py`, `plot_pareto.py`, and verbatim JSON artifacts in `benchmarks/results/` |
| `configs/` | `model_registry.json`, drop-in `opencode.json`, `hermes_agent.yaml`, `deepseek_harness.json` |
| `tests/` | Unit, gateway, self-healing loop, hyper-sparse, and benchmark verification suite (`pytest -q`) |
| `docs/` | Technical reports (`FRONTIER_TECHNICAL_REPORT.md`, `HYPER_SPARSE_DISCOVERY_REPORT.md`, `SCALING_35B_TO_378B.md`, `VERIFICATION_REPORT.md`) |

| `mipmoe/` | The harness: CLI, gateway (`server/`), `governance/`, `tokenomics/`, `vault/`, `workflows/`, `mcp_tools/`, `connectors/`, `backends/`, `context_pager/`, `swarm/`, MCP server |
| `meta_harness/` | Meta-Harness search loop and immutable evaluation (`eval/`) |
