# REA synthesis: what other local engines do, and what MipMoE should take from them

Revision of 2026-12-21. This replaces the two earlier passes (2026-12-19 and 2026-12-20). It keeps
what could be verified, corrects what could not, and adds the projects that were missing.

The target machine is the one MipMoE is validated on: a Lenovo LOQ laptop, RTX 3050 6 GB,
16 GB DDR5, Windows, with a safe VRAM budget of 4,608 MiB
[M: `ASTRA_BUILD_LEDGER.json`, `host`].

## How to read this document

Every factual statement carries one of these tags.

| Tag | Meaning |
|---|---|
| **[M: path]** | Measured on the target machine. The path is the artifact that holds the number. |
| **[U: source]** | Upstream claim. The project itself states it, at the URL or local clone path given. It was not reproduced here. |
| **[R: source]** | Read in this repository's own code or docs, cited by file and symbol name. |
| **[B]** | Observed by binary inspection in this session (section 12). The tool output was kept outside the repository and is not a stored artifact. |
| **[I]** | Inference: reasoning from the tagged facts, not an observation. |
| **NOT VERIFIED** | A name, version, flag or number that was asked about and could not be found at a primary source. It is not filled in from memory. |

Local clones live under `tools/` and were preferred over the web. "Carried over" marks a statement
that the 2026-12-20 pass recorded with a source and that was not re-read on 2026-12-21.

Clean-room rule: mechanisms and interfaces are described in this document's own words. No source
code from another project is reproduced. Flag names, environment variable names and HTTP paths
are interfaces and are quoted as such. For anything not under a permissive licence, only publicly
documented behaviour is described.

Upstream documentation is paraphrased, not quoted. Error messages from tools and from runs on the
target machine are reproduced exactly.

An upstream number is never a MipMoE number. Where an upstream project reports a speed on
hardware that is not the target machine, the hardware is named next to it.

Two things moved while this document was written, and both are handled the same way: by saying
when the reading was taken.

- **The `mipmoe/` package.** Parallel work rebuilt it during 2026-12-21. The single files
  `mipmoe/connectors.py` and `mipmoe/swarm.py` were replaced by packages, and
  `mipmoe/proxy_middleware/`, `mipmoe/daemon/`, `mipmoe/swarm/`, `mipmoe/connectors/` and
  `mipmoe/agent/` appeared. "As first read" means the tree at about 13:30 local time. "Appeared
  later" names code added afterwards; it was read only far enough to name it, it was not
  reviewed, and no test was run. Section 11 therefore describes a snapshot, and a release pass
  must re-check it.
- **`benchmarks/results/backend_shootout.json`.** Another process added rows during the day.
  Numbers from it are quoted as the file stood at 15:55, with the name of the section of the
  file they come from.

---

## 1. Verification summary

| Project | Exists | Licence (as found) | Local clone | Named claims |
|---|---|---|---|---|
| vLLM (`vllm-project/vllm`) | yes | Apache-2.0 [U: github.com/vllm-project/vllm] | no | 4 of 5 found; "block tables" NOT VERIFIED |
| Magnitude (`magnitudedev/magnitude`) | yes | Apache-2.0 [U: `tools/magnitude/LICENSE`] | yes, commit `e0cf574` (2026-12-11) | all found in docs; none measured here |
| Strata (`Niko1221/Strata`) | yes | MIT [U: `tools/strata/LICENSE`] | yes, **v0.2.28** | public version is 0.2.36; 3 specifics NOT VERIFIED |
| PolyStrata (`simplexai-labs/PolyStrata`) | yes | MIT [U: `tools/polystrata/LICENSE`] | yes, v0.2.20-poly.16 | flags found; the 6 GB speed claims NOT VERIFIED |
| Betelgeuse (`Betelgeuse-AI/Betelgeuse`) | yes | MIT [U: `tools/betelgeuse/LICENSE`] | yes, v0.10.1 | found; minimum is a 12 GiB card |
| Mantissa (`Rccrd12/mantissa`) | yes | MIT [U: `tools/mantissa/LICENSE`] | yes, 2.1.0 | 3 of 4 found; TinyLFU NOT VERIFIED |
| DeimosStream (`martianacademy/deimos-stream`) | yes | MIT [U: github.com/martianacademy/deimos-stream] | no | README claims only; "v0.10.0" as a release NOT VERIFIED |
| HybriMoE (`PKU-SEC-Lab/HybriMoE`) | yes | Apache-2.0 [U: github.com/PKU-SEC-Lab/HybriMoE] | no | found in the paper abstract |
| Hermes Agent (`nousresearch/hermes-agent`) | yes | MIT [U: github.com/nousresearch/hermes-agent] | no | 64K floor found; `HERMES_API_TIMEOUT` NOT VERIFIED |
| JetBrains Junie Local | yes | proprietary product | no | all three mechanisms NOT VERIFIED |
| Ollama (`ollama/ollama`) | yes | MIT [U: github.com/ollama/ollama] | installed binary, v0.40.4 [B] | found |
| Pithos (`benmaster82/Pithos`) | yes | MIT [U: `tools/pithos/LICENSE`] | yes, v0.9.5 | found (kept from the earlier pass) |

Two more clones are present and matter for licensing. `tools/seppia` is under the Business Source
License 1.1 [U: `tools/seppia/LICENSE`], which is not an open-source licence; it is not analysed
here. `tools/viewportlm` has no top-level LICENSE file [R: directory listing], so its licence is
NOT VERIFIED and it is not used.

---

## 2. vLLM

**Status.** Not cloned locally, not run here, and not a candidate backend for this machine. It is
included as the reference design for serving primitives.

**What the project states.**

- The README's feature list names PagedAttention for managing attention key and value memory;
  continuous batching of incoming requests; chunked prefill; prefix caching; speculative decoding
  with n-gram, suffix, EAGLE and DFlash drafters; and CUDA/HIP graphs, both piecewise and full
  [U: github.com/vllm-project/vllm, README].
- Automatic prefix caching stores the KV of earlier queries so that a new query sharing a prefix
  skips recomputing the shared part. It reuses only the longest run of *full blocks* at the start
  of the prompt that is already cached, so a prompt that differs at one token recomputes that
  block and every block after it. It is enabled with `enable_prefix_caching=True`. It shortens
  prefill only, not decode [U: docs.vllm.ai/en/latest/features/automatic_prefix_caching/].

**What could not be verified.**

- "PagedAttention block tables": the README names PagedAttention and the prefix-caching page
  speaks of blocks, but no page read in this session describes a block table. NOT VERIFIED (the
  PagedAttention paper was not fetched).
- "Speculative decoding verification": the README lists the draft methods only. How vLLM verifies
  drafts was not read. NOT VERIFIED.

**Relevance.** The transferable ideas are block-granular KV ownership and prefix reuse keyed on an
exact token prefix [I]. The second one explains pain point 1 in `docs/PAIN_POINTS_SOLVED.md`:
any reuse scheme that matches a prefix exactly is defeated by a one-token change near the start
of the prompt [I, from the vLLM statement above].

---

## 3. Magnitude

**Status.** Apache-2.0; local clone at `tools/magnitude`; CLI 0.3.27 installed [B]. No MipMoE
measurement of Magnitude exists under `benchmarks/results/` [R: directory listing].

**What the project states.**

- **Three tiers with predictive prefetch.** VRAM holds the shared layers and the most used
  experts, RAM the next tier, and the NVMe SSD the rest; on every token the engine predicts and
  prefetches upcoming experts from SSD to RAM to VRAM before the GPU needs them
  [U: `tools/magnitude/README.md`, "How does it run models bigger than my memory?"].
- **Interest ledger.** Read-aheads are ordered by the soonest step that wants them, then by
  likelihood of use; a read-ahead is issued only if it lands in a free place or displaces an
  expert with fewer expected uses; a real miss is published as a certain interest and speeds up a
  matching read-ahead [U: `tools/magnitude/inference/engine/executor/src/experts/watcher/prefetch.rs`,
  module documentation; carried over, file presence re-checked].
- **Per-chip kernels.** Kernels are compiled and tuned per model on the user's hardware when a
  model is downloaded [U: `tools/magnitude/README.md`, "Tuned to your chip" and "Why is it
  faster"]. The service binary carries NVRTC library names (`nvrtc64_120_0.dll`, `nvrtc.so.12`)
  and no embedded CUDA code objects [B], which is consistent with compiling CUDA kernels at
  run time [I].
- **Layer-major prefill.** A prompt's consecutive chunks run layer-major as one chain
  [U: `tools/magnitude/inference/docs/engine/scheduling.md`].
- **CUDA graphs.** The changelog records whole-step CUDA graph timelines and zero-rebind CUDA
  graph replay [U: `tools/magnitude/packages/launcher/CHANGELOG.md`].
- **Drafting.** The documented methods are MTP, DFlash, DSpark, DFlash2 and LiLiCorr, with a
  typical speed order of none, MTP, DFlash, DSpark, DFlash2, LiLiCorr, and an explicit warning
  that the order is not guaranteed and that a drafter can add overhead
  [U: `tools/magnitude/cli/src/agent-docs/topics/speculative-methods.md`]. DSpark is described
  as DFlash's parallel backbone plus a light semi-autoregressive head and a confidence head that
  trims weak suffix tokens [U: same file].
- **Agent wiring.** One click connects Pi, OpenCode, Hermes, OpenClaw, Codex, Claude Code,
  Oh My Pi and Cline; anything else uses the OpenAI-compatible API
  [U: `tools/magnitude/README.md`, "Which agents work with it?"]. The service binary contains
  the paths `/v1/chat/completions`, `/v1/responses`, `/v1/messages`,
  `/v1/messages/count_tokens`, `/v1/models`, `/v1/proxies/codex` and `/v1/proxies/hermes` [B].
- **Windows.** The changelog records a fix for streamed-MoE decode under Windows WDDM with CUDA
  [U: `tools/magnitude/packages/launcher/CHANGELOG.md`].
- **Shared prefix cache.** A prefix cache lives in the scheduler
  [U: `tools/magnitude/inference/engine/scheduler/src/prefix_cache.rs`; file presence re-checked].

**Not found.** Magnitude publishes no speed for a 6 GB card with 16 GB of RAM in the files read.
Its hardware statement is that VRAM must fit at least the active experts
[U: `tools/magnitude/README.md`, "What hardware do I need?"].

---

## 4. Strata and PolyStrata

**Status.** Both MIT. The local Strata checkout is **v0.2.28, engine 0.1.74**
[U: `tools/strata/AGENTS.md`]. The public repository offers installers named for **0.2.36**
[U: github.com/Niko1221/Strata]. Flag details below come from the v0.2.28 checkout and from the
PolyStrata clone, and may have changed in 0.2.36. PolyStrata's clone is v0.2.20 with engine
0.1.66 [U: `tools/polystrata/AGENTS.md`]. PolyStrata was run on the target machine
[M: `benchmarks/results/backend_shootout.json`].

### 4.1 Claims that were verified

- **`--kv-grow`.** The KV takes VRAM only for the cells requests have reached; the expert cache
  holds the rest and returns slots as the context grows. It needs one GPU, an expert profile, the
  whole KV configured in VRAM and every expert in RAM
  [U: `tools/strata/docs/DETAILS.md`; `tools/polystrata/docs/DETAILS.md`]. The upstream
  measurement for it is on a Radeon AI PRO R9700 [U: `tools/polystrata/docs/DETAILS.md`], not on
  a 6 GB card.
- **Long KV on a partial card.** With KV streaming the whole KV of a slot goes to pinned RAM
  (1.6 GB at 128K, 12.4 GiB at 1M) and VRAM keeps what attention reads, about 0.95 GiB per slot
  at 262K and 2.27 GiB at 1M with `--kv-resident 32768`, measured upstream on an RTX 5090
  [U: `tools/polystrata/docs/BATCHING.md`]. The pinned-RAM block cache (`--kv-block-cache`,
  `--kv-block-stage-above`) reads a prompt with the KV in VRAM, copies the rows to RAM, then cuts
  the VRAM copy and returns that VRAM to the expert cache
  [U: `tools/polystrata/docs/models/qwen4.md`; carried over].
- **`STRATA_RAM_KEEP_GIB` / `--ram-keep-gib`.** The RAM to leave free for the user; the engine
  sizes its own holdings from it [U: `tools/polystrata/docs/DETAILS.md`,
  `tools/polystrata/docs/SETTINGS.md`]. The app's default is 20% of RAM, clamped to 5–8 GiB
  [U: `tools/strata/app/host/server/native-resources.mjs`].
- **Q4_0 KV.** `--kv q4_0` is supported on the Qwen4 engine [U: `tools/polystrata/docs/models/qwen4.md`].
  Strata reports a perplexity cost of 8–12% for it [U: `tools/strata/docs/DETAILS.md`; carried over].
- **MTP.** The embedded MTP layer `blk.40` is on by default on `strata-poly`; `--batch-mtp`
  enables it for concurrent slots [U: `tools/polystrata/docs/models/qwen4.md`].
- **DFlash2.** The drafter file is 790,326,352 bytes (`RadixArk/Qwen4-35B-A3B-Dflash2`) and takes
  542 MiB (Q8_0) or 414 MiB (Q4_0) of VRAM on Metal [U: `tools/polystrata/docs/models/qwen4.md`].
  Writing the selector codebooks as Q4_0 rows saves 174 MiB of graphics memory
  [U: `tools/polystrata/docs/DETAILS.md`].
- **Batch slots.** `"parallel": N` (the engine's `--batch N`, also `--slots N`) decodes up to N
  conversations together, so the dense weights and every routed expert two conversations share
  are read once per window. Upstream warns that on a card whose experts mostly run on the CPU the
  gain is latency rather than throughput [U: `tools/polystrata/docs/BATCHING.md`].
- **RAM expert budget.** `--ram-experts-mib 6144` lowered RAM held after load from 11.7 to 6.5 GiB
  on an 8 GB laptop [U: `tools/polystrata/README.md`, "How much RAM it keeps"].

### 4.2 Claims that were not verified

| Claim as received | Finding |
|---|---|
| Strata "v0.2.36+" | 0.2.36 exists publicly [U: github.com/Niko1221/Strata]. Nothing newer was seen. The local clone is v0.2.28, so no 0.2.36 behaviour was read. |
| "222.7 MB DFlash2 selector" | **NOT VERIFIED.** No such size in either clone. What is documented is a 174 MiB saving and the drafter sizes in 4.1. |
| `STRATA_RAM_KEEP_GIB=4` | The variable is real; the value 4 is **NOT VERIFIED** as an upstream recommendation. It appears in one community benchmark on a 16 GB RX 7800 XT [U: `tools/polystrata/docs/bench-results/2026-12-13-community-rx-7800-xt-qwen4-35b-a3b-ud-iq3-xxs/README.md`] and in MipMoE's own test configuration [M: `benchmarks/results/backend_shootout.json`, `polystrata_swarm`]. Measured here, the values 4, 6 and 8 all left the engine's hot expert pool at 1,024 MiB (section 4.3), so on this machine the value made no difference to what the engine held. |
| `--parallel 0` | **NOT VERIFIED.** The documented values are 2 to 8; the default is one request at a time [U: `tools/polystrata/docs/BATCHING.md`]. `parallel=0` appears only as a rejected value in a test [U: `tools/polystrata/terminal/tests/terminal/test_profiles.py`]. |
| 43 tok/s for Inkling-2-Mini on 6 GB VRAM + 16 GB RAM | **NOT VERIFIED at 6 GB.** 43.0–43.7 tok/s is published for an RTX 2070 Super **8 GB** with a Ryzen 5 3600XT [U: `tools/polystrata/docs/models/inkling.md`]. |
| 40–70 tok/s for Qwen4 on 6 GB VRAM + 16 GB RAM | **NOT VERIFIED.** The nearest published rows are an RTX 5060 Laptop **8 GB with 32 GB RAM**: 54.8 without drafting, 65.7–68.2 with MTP, 84.9 tuned [U: `tools/polystrata/docs/models/qwen4.md`]. The README states only that every Qwen4 pack starts on a card with 6 GiB of graphics memory [U: github.com/Niko1221/Strata], with no speed. |

### 4.3 What was measured here

PolyStrata (`strata-poly.exe`, engine 0.1.66) on the target machine. Every number in this
subsection is from `benchmarks/results/backend_shootout.json` [M]; the section of the file is
named in each item. The workload was 4, 16 or 32 short prompts with a 32-token output cap. It is
not an agent workload. Context was configured at 1M unless stated.

- **First runs** (`polystrata_swarm`; `--kv q4_0`, `--batch 4`, `STRATA_RAM_KEEP_GIB=4`): cold,
  four slots gave 7.27 tok/s aggregate against 2.19 single; the warm repeat gave 10.9 against
  8.45. The artifact marks the repeat as not an independent sample.
- **Tuning sitting** (`polystrata_tuning`, `polystrata_optimum`): four slots with a 640 MiB VRAM
  reserve gave 18.0 tok/s aggregate against 7.79 single. Five further samples of four-slot setups
  in the same sitting gave 16.14, 17.46, 17.71, 17.81 and 18.35. Five slots gave 17.43 and six
  gave 16.29. Eight slots gave 14.68 and 13.97, and eleven gave 13.56 and 12.16. Single-stream
  figures taken beside these rows ran from 5.5 to 10.82 tok/s.
- **Why it peaks at four** (`polystrata_optimum`): each extra slot's attention rows came out of
  the expert cache, which was 895 MiB (1,039 slots, about 63% hits) at four, 639 MiB (52.3%) at
  five and 383 MiB (38.1%) at six. At eight slots it was 255 MiB or 0 MiB, depending on the
  resident-KV setting, and at eleven it was 0 MiB (`polystrata_tuning`).
- **Ceiling** (`polystrata_swarm_16`, `polystrata_swarm_11`): sixteen slots failed to start with
  "ERR not enough VRAM to grow the attention cache to 1024 rows". The largest batch that started
  was 11, and three warm samples of it gave 13.61, 4.64 and 12.66 tok/s with the pagefile in
  use.
- **128K context** (`polystrata_128k`): three samples of the four-slot setup gave 15.7, 7.7 and
  9.5 tok/s aggregate. Eight slots gave 10.65, eleven gave 6.17, and sixteen failed with the
  same error.
- **KV format** (`polystrata_kvtype`, `polystrata_kvtype_paired`): with `nvfp4` KV in place of
  `q4_0` the engine reported the same 576 bytes per KV row, but the expert cache was 1,343 MiB
  (1,552 slots) against 895 MiB (1,039 slots), and hits were 74–76% against 64–65%. Aggregates
  in the paired sitting were 15.64 (`nvfp4`) against 10.83 (`q4_0`); in the unpaired sitting,
  10.93 and 13.69 against 8.27 and 10.43. In one `nvfp4` row the aggregate (10.93) was below the
  single-stream figure beside it (11.57). These sittings ran with a 1,024 MiB hot expert pool in
  RAM, against 2,150–2,380 MiB in the `polystrata_optimum` rows, and none beat 18.0.
- **RAM keep** (`polystrata_ramkeep`; `nvfp4`, four slots): `STRATA_RAM_KEEP_GIB` of 4, 6 and 8
  all left the hot expert pool at 1,024 MiB, because 4.0–4.6 GiB of RAM was free for 7.8 GiB of
  experts outside VRAM. Aggregates were 17.26 and 12.34 (two samples at 4), 9.93 (at 6) and
  13.11 (at 8).
- **Correctness check** (`polystrata_kvtype`): a one-line recall prompt with a 32-token cap
  passed the substring check in one of four runs. Two replies declined to repeat the code and
  one was cut by the cap.

Three readings follow [I]. Shared-window batching is the only setup in which the aggregate
clearly exceeded single-stream speed on this machine. The size of the gain is not stable:
four-slot setups have given aggregates from 7.27 to 18.35 tok/s across sittings, and the
artifact's own notes attribute the spread to host RAM pressure. And the best single-stream figure beside these rows
(11.57) is roughly a fifth of the 8 GB upstream rows in 4.2, which are a different card, twice
the RAM and a different quantisation, so that is a comparison of two facts and not a regression
finding.

---

## 5. Betelgeuse

**Status.** MIT, built on llama.cpp; local clone v0.10.1. Not run as a backend in the shootout.

- **BasinKV.** A host-backed NVFP4 KV cache giving up to 512K of context on a 12 GB card
  [U: `tools/betelgeuse/README.md`]. The project states that 512K/1M is an allocation ceiling and
  that populated generation is validated only to 64K [U: `tools/betelgeuse/docs/benchmarks.md`].
- **Minimums.** 12 GiB VRAM, 16 GB RAM, driver 580+ [U: `tools/betelgeuse/README.md`]. The target
  machine is below the VRAM minimum, so no Betelgeuse number transfers [I].
- **Batching.** The server is llama.cpp's: continuous batching, `-np/--parallel N` slots (default
  auto), `-cb` on by default [U: `tools/betelgeuse/tools/server/README.md`]. One model instance
  serves all slots and the MoE cache is shared [U: `tools/betelgeuse/docs/moe-cache.md`;
  carried over].
- **Published speeds**, all on an RTX 3060 12 GB, i5-12400, 16 GB single-channel DDR4, Linux:
  ordinary decode 69.1 tok/s, batched DFlash2 coding 195.3 tok/s peak, BasinKV 512K decode with
  8K populated 128.9 tok/s [U: `tools/betelgeuse/docs/benchmarks.md`]. The same page says that
  prefill, ordinary decode and speculative throughput are different quantities and must not be
  mixed.

MipMoE's own host KV tier (`MIPMOE_KV_TIER`) is the same idea reached independently, and it is
measured here (section 10) [I].

---

## 6. Mantissa and DeimosStream

### 6.1 Mantissa

**Status.** MIT; local clone, VERSION 2.1.0; built and run on the target machine
[M: `benchmarks/results/backend_shootout.json`].

| Claimed primitive | Finding |
|---|---|
| `__dp4a` int8 kernels | **Partly.** Mantissa documents DP4A as an optional path: an expert-input approximation with two int8 parts and DP4A reached 125 tok/s but lost accuracy (71 of 96 on GSM8K against 73) [U: `tools/mantissa/docs/INKLING2-MINI.md`], and `IK2_EXPERT_LIMB=15` selects signed-byte limbs with DP4A [U: `tools/mantissa/docs/INKLING2.md`]. It is not described as the default kernel. |
| Static CUDA graphs | **Verified.** One CUDA graph per token, with a token's launches replayed as one graph [U: `tools/mantissa/docs/models/inkling-2-mini.md`]; each decode pass is a graph, captured the first time its window size occurs [U: `tools/mantissa/docs/SETTINGS.md`]. |
| AVX2 CPU miss path | **Verified.** Missed experts are computed on the CPU from RAM with AVX2 or AVX-VNNI kernels while the GPU runs the cached ones; a share goes over PCIe instead, as measured at start [U: `tools/mantissa/docs/models/qwen4-35b-a3b.md`]. |
| TinyLFU hot-slot cache | **NOT VERIFIED.** The string does not occur in the clone. Mantissa describes its cache as keeping the most picked experts and replacing the least recently used RAM slot [U: `tools/mantissa/docs/models/qwen4-35b-a3b.md`]. |

**Upstream numbers and their hardware.**

- Qwen4-35B-A3B GSQ-RCO IQ3_XXS at 113 tok/s writing code, on an RTX 5070 Laptop 8 GB with
  32 GB RAM [U: `tools/mantissa/README.md`].
- With 16 GB of RAM on that laptop: 41 tok/s with 4 GiB of experts in RAM, 58 with 6 GiB; 1M
  tokens of context fit [U: `tools/mantissa/docs/models/qwen4-35b-a3b.md`].
- "6 GB" upstream is a 96 GB cloud GPU with another process holding the rest of the VRAM, and a
  48-vCPU host: UD-IQ4_XS decoded 110 tok/s there [U: same file]. The project says that host's
  CPU and PCIe link are faster than a desktop's.
- Minimum: 6 GB of VRAM for Qwen4-35B-A3B, 16 GB of RAM [U: `tools/mantissa/README.md`].

**Measured here** [M: `benchmarks/results/backend_shootout.json`]: 5.9 tok/s at 64K and 4.6 at
128K with thinking off (the needle check failed in those two runs); 9.7 and 10.2 tok/s with
default thinking (needle passed); 8.6 tok/s at 1M over 32 output tokens (needle passed, 5,695 MiB
VRAM, 6,992.3 MiB shared GPU memory). An earlier 1M attempt exited before it was ready. The
engine build rejected `--parallel` ("unknown argument"), and four concurrent requests queued for
an aggregate of 8.31 tok/s against 8.6 single. A variant started with a parallel setting was not
ready after 900 s [M: `benchmarks/results/swarm_aggregate_1m_mantissa_parallel.json`]. The
sections of the shootout file are `mantissa`, `mantissa_thinking`, `mantissa_1m` and
`mantissa_swarm`.

The same four requests sent through MipMoE's gateway on its Ollama route totalled 1.25 tok/s over
80.12 s, with the engine decoding each request at 1.5–2.8 tok/s
[M: `benchmarks/results/backend_shootout.json`, `protocol_hub_swarm`]. The run's notes record
that the route forwarded only the model, messages and stream fields, so the 32-token cap did not
reach the engine. The artifact does not establish why decode was slower than in the direct run,
and the gateway code has been rewritten since.

The gap between about 10 tok/s here and 41 tok/s upstream at 16 GB RAM is not explained by any
measurement in this repository [I]. The upstream machine has an 8 GB RTX 50-series card; the
target has a 6 GB RTX 3050 [U/M as above].

### 6.2 DeimosStream

**Status.** The repository exists and is MIT. Its README header says v0.10.0 while its benchmark
tables say v0.6.0; there are no tags or releases [U: github.com/martianacademy/deimos-stream].
"v0.10.0" as a release is therefore NOT VERIFIED. It was not cloned, built or run.

The README names four mechanisms: native `__dp4a` Q4/INT8 CUDA kernels for sm_61 and newer,
81-segment static CUDA graphs, an AVX2/NEON CPU path for missed experts that avoids PCIe uploads,
and TinyLFU promotion into a 16-slot GPU ring [U: same page]. Its self-reported speeds are for a
Tesla T4 using 12.7 GiB of VRAM (43.28 tok/s on Qwen3.6-35B-A3B against 35.15 for llama.cpp)
[U: same page]. That is more than twice the target's VRAM, so no number transfers [I]. With no
releases, no independent reports found and inconsistent version labels, these claims are treated
as ideas only [I].

---

## 7. HybriMoE

Apache-2.0 research code accompanying arXiv:2504.05897, built on the kTransformers framework
[U: github.com/PKU-SEC-Lab/HybriMoE; arxiv.org/abs/2504.05897]. The paper names three
techniques: dynamic intra-layer scheduling between CPU and GPU, impact-driven inter-layer
prefetching, and score-based expert caching. Its abstract reports average speedups of 1.33x in
prefill and 1.70x in decode against what it calls the leading hybrid MoE inference framework
[U: arxiv.org/abs/2504.05897]. The baseline is not named in the abstract. Not cloned, not run.

Its value here is as independent support for the same three ideas that Magnitude, Mantissa and
Pithos ship: split one layer's experts between CPU and GPU, read ahead by predicted use, and
evict by score rather than recency [I].

---

## 8. Hermes Agent, Junie Local and Ollama

### 8.1 Hermes Agent

MIT [U: github.com/nousresearch/hermes-agent]. The provider documentation was reached through a
permanent redirect from `hermes-agent.nousresearch.com` to `hermesagent.com`.

- Hermes needs a context window of at least 64,000 tokens for agent use with tools, and rejects
  smaller windows at startup [U: hermesagent.com/docs/integrations/providers].
- A custom OpenAI-compatible endpoint is configured in `~/.hermes/config.yaml` under a `model:`
  block with `provider: custom`, `base_url` and an optional `context_length`; `config.yaml` is
  the source of truth for model, provider and base URL [U: same page].
- `HERMES_API_TIMEOUT`: **NOT VERIFIED.** It is not on the part of the providers page that was
  read (the last 8% of the page was not read). The page shows a `request_timeout_seconds` key in
  one provider example.

As first read, MipMoE's Hermes connector did not match this documented shape; see section 11.2.

### 8.2 JetBrains Junie Local

A proprietary product; only its public pages were read, and nothing of it was inspected.

- Requirements: Apple Silicon M5 with 64 GB RAM, or Windows 11 with an NVIDIA RTX card and
  24 GB or more of VRAM. Models: Qwen3.6-27B and a Qwen3.8-3.6-27B blend
  [U: junie.jetbrains.com/local, fetched 2026-12-21].
- Dynamic prompt-vocabulary selector: **NOT VERIFIED.**
- Post-prefill buffer reclaim: **NOT VERIFIED.**
- Sparse KV prefetch: **NOT VERIFIED.**

This is the third pass that failed to find a primary source for the three mechanisms. They must
not be attributed to Junie Local. Open-source mechanisms that do something similar are verified
elsewhere in this document: PolyStrata's draft-vocabulary file (a frequency-ranked token list the
drafter is restricted to) [U: `tools/polystrata/docs/models/qwen4.md`; carried over], Strata's
post-prompt KV cut (section 4.1), and Magnitude's interest ledger (section 3).

The earlier pass also recorded an installer README (`JetBrains/junie`, `local/README.md`) with a
different model list and a 12 GB floor. It was not re-fetched and disagrees with the product
page, so it is dropped here rather than repeated.

### 8.3 Ollama

MIT [U: github.com/ollama/ollama]. Version 0.40.4 is installed on the target machine [B].

- **UX.** The README shows `ollama` (interactive menu), `ollama run <model>`, and
  `ollama launch claude` / `ollama launch openclaw` to start an agent against a local model, with
  Claude Code, Codex, Copilot CLI, Droid and OpenCode listed as integrations
  [U: github.com/ollama/ollama, README].
- **Lifecycle.** Models stay loaded for 5 minutes by default (`OLLAMA_KEEP_ALIVE`, or the
  `keep_alive` request field); an empty request preloads a model [U: docs.ollama.com/faq].
- **Context.** The default context window is 4,096 tokens, changed with `OLLAMA_CONTEXT_LENGTH`
  or `num_ctx` [U: docs.ollama.com/faq].
- **Concurrency.** `OLLAMA_NUM_PARALLEL` defaults to 1 on non-MLX backends; raising it multiplies
  the allocated context by the number of parallel requests. `OLLAMA_MAX_QUEUE` defaults to 512 and
  an overloaded server answers 503. `OLLAMA_MAX_LOADED_MODELS` defaults to 3 per GPU
  [U: docs.ollama.com/faq].
- **Surface found in the binary.** Section 12.

---

## 9. Table of primitives

"Fit" is this document's judgement for 6 GB VRAM and 16 GB RAM and is inference unless a
measurement is cited.

| # | Primitive | Mechanism, in short | Documented by | Licence | Evidence on the target machine | Fit |
|---|---|---|---|---|---|---|
| 1 | Elastic KV | KV takes VRAM only as the context is reached; the expert cache lends and reclaims the rest | Strata/PolyStrata `--kv-grow` | MIT | none | high: VRAM is the scarcest resource [I] |
| 2 | Host or streamed KV | Cold KV lives in host RAM; VRAM keeps the rows attention reads | PolyStrata `--kv-streaming`, Betelgeuse BasinKV, Mantissa | MIT | 6.024 vs 1.598 tok/s at 1M [M: `benchmarks/results/measure_1m_kvtier_needle_check.json`, `measure_1m_cpu100.json`] | high, measured |
| 3 | Post-prompt KV cut | Read the prompt with KV in VRAM, copy rows to RAM, return the VRAM | PolyStrata `--kv-block-cache` | MIT | none | medium: pinned RAM cost is the limiter [I] |
| 4 | 4-bit KV | Quantise KV rows to 4 bits | Strata `--kv q4_0`, Mantissa | MIT | in use for every llama.cpp run here [M: `benchmarks/results/llama_128k_sustained.json`]. In PolyStrata, `nvfp4` KV left a larger expert cache than `q4_0` (1,343 vs 895 MiB) and gave 15.64 vs 10.83 tok/s aggregate in one paired sitting [M: `backend_shootout.json`, `polystrata_kvtype_paired`] | in use; quality cost is upstream's 8–12% perplexity. The KV format is worth choosing per engine by measurement [I] |
| 5 | Three-tier expert placement | Hot experts in VRAM, warm in RAM, cold on NVMe | Magnitude, Mantissa, Pithos | Apache-2.0 / MIT | MoE cache hit 72.21% at 2.56 tok/s in one configuration [M: `benchmarks/results/moe_cache_sweep_wddm.json`] | high |
| 6 | Predictive expert prefetch | Order read-aheads by soonest need and likelihood; never displace a more useful expert | Magnitude interest ledger; HybriMoE | Apache-2.0 | none | unknown: untested here |
| 7 | CPU miss path | Compute a missed expert on the CPU from RAM instead of uploading it | Mantissa, Pithos, DeimosStream, llama.cpp `--cpu-moe` | MIT | CPU share 1.0 gave 1.598 tok/s at 1M but halved 128K speed (6.057 vs 11.85) [M: `measure_1m_cpu100.json`, `llama_128k_cpu100_sustained.json`, `llama_128k_sustained.json`] | context-dependent, measured |
| 8 | RAM expert budget | Cap the RAM the engine holds for experts; leave the rest to the OS file cache | PolyStrata `--ram-experts-mib`, `STRATA_RAM_KEEP_GIB` | MIT | free RAM fell to 0.147 GB in a 128K run [M: `llama_128k_sustained.json`]. `STRATA_RAM_KEEP_GIB` of 4, 6 and 8 all left PolyStrata's hot expert pool at 1,024 MiB [M: `backend_shootout.json`, `polystrata_ramkeep`]. `--ram-experts-mib` was not tested | the keep-free setting had no measured effect: there was no spare RAM to budget. A budget only helps once something else gives RAM back [I] |
| 9 | Batch slots on one weight stream | One verify window carries one token of each conversation, so shared weights are read once | PolyStrata `--batch` | MIT | 18.0 aggregate vs 7.79 single in the best sitting, peak at 4 slots; 7.27 to 18.35 across all four-slot samples [M: `backend_shootout.json`, section 4.3] | high in the best case, measured; unstable between sittings |
| 10 | Server slots with continuous batching | Independent slots multiplexed into one batch | llama.cpp, Betelgeuse, vLLM, Ollama | MIT / Apache-2.0 | 4 slots gave 3.34 aggregate vs 7.54 single [M: `benchmarks/results/swarm_aggregate_128k.json`] | negative here, measured |
| 11 | Prefix cache and slot persistence | Reuse the KV of an unchanged prompt prefix; save and restore slots | llama.cpp `cache_prompt`, `--slot-save-path`; vLLM APC; Magnitude | MIT / Apache-2.0 | prompt evaluation 114.3 s cold vs 5.95 s with 4,226 of 4,769 tokens cached [M: `benchmarks/results/persistent_prefix_latest.json`] | high, measured |
| 12 | Embedded MTP drafting | The model's own multi-token head drafts; the model verifies | PolyStrata, Mantissa, Magnitude | MIT / Apache-2.0 | +31.4% at 1M (1.214 tok/s); neutral at 128K [M: `ASTRA_BUILD_LEDGER.json`, M33 and M34] | modest, measured |
| 13 | External block drafter (DFlash2, DSpark) | A small separate model proposes a block of tokens | Strata, Mantissa, Betelgeuse, Magnitude | MIT / Apache-2.0 (weights Apache-2.0) | none | doubtful: 414–542 MiB of a 4,608 MiB budget [I from U in 4.1] |
| 14 | Draft-vocabulary restriction | Drafter chooses among a ranked token subset | PolyStrata `--draft-vocab-file` | MIT | none | only with primitive 13 |
| 15 | Static CUDA graphs | Record a token's kernel launches once and replay them | Mantissa, Magnitude, vLLM, DeimosStream | MIT / Apache-2.0 | none isolated | engine-internal; comes with the chosen backend |
| 16 | Per-chip kernel tuning | Compile and tune kernels on the user's GPU at download time | Magnitude | Apache-2.0 | none | engine-internal |
| 17 | int8 DP4A expert kernels | Signed-byte dot products for expert matmuls | Mantissa (optional), DeimosStream | MIT | none | unproven: Mantissa reports an accuracy loss |
| 18 | Layer-major prefill | Run all of a prompt's chunks through one layer before the next | Magnitude | Apache-2.0 | none | engine-internal |
| 19 | VRAM reserve and give-back | Leave VRAM for other programs; shrink the cache when the desktop needs it | PolyStrata `--vram-reserve-mib`, Mantissa | MIT | best PolyStrata swarm used a 640 MiB reserve [M: `backend_shootout.json`, `polystrata_tuning`] | high on Windows |
| 20 | Launch-and-connect UX | Pull, run, keep-alive, one command to wire an agent | Ollama, Magnitude, Betelgeuse | MIT / Apache-2.0 | MipMoE connectors exist [R: `mipmoe/connectors/`; as first read, `mipmoe/connectors.py`] | high, gateway-level |

---

## 10. Gaps at 4–6 GB VRAM and 16 GB RAM

### 10.1 What is measured on the target machine

| Quantity | Value | Artifact |
|---|---|---|
| Model file | 11.061 GiB; expert tensors 9.094 GiB; 256 experts, 8 used per token | `benchmarks/results/p1_binary_re_audit.json` |
| VRAM in use during a 128K run | 5,993 of 6,144 MiB | `benchmarks/results/llama_128k_sustained.json` |
| Free RAM during that run | 0.147 GB | same |
| Single stream, 128K context, llama.cpp b13002, 1,000 output tokens | 11.85 tok/s | same |
| Single stream, 1M context configured, baseline | 1.598 tok/s | `benchmarks/results/measure_1m_cpu100.json` |
| Single stream, 1M context configured, host KV tier | 6.024 tok/s | `benchmarks/results/measure_1m_kvtier_needle_check.json` |
| Time to first token, 1M context configured, short prompt | 18.32 s (load 22.0 s) | `benchmarks/results/root_cause_profile.json` |
| Shared GPU memory, 1M, host KV tier on / off | 5,700.7 / 13,895.8 MiB | `ASTRA_BUILD_LEDGER.json`, M15c |
| Cold prompt evaluation | 41.47 tok/s over 4,742 tokens | `benchmarks/results/persistent_prefix_latest.json` |
| llama.cpp, 4 slots, 128K | 3.34 tok/s aggregate vs 7.54 single | `benchmarks/results/swarm_aggregate_128k.json` |
| llama.cpp, 4 slots, 1M, host KV tier | 1.51 tok/s aggregate | `benchmarks/results/swarm_aggregate_1m_tier.json` |
| PolyStrata, 4 batch slots, 1M configured, best sitting | 18.0 tok/s aggregate vs 7.79 single; best single sample 18.35 | `benchmarks/results/backend_shootout.json`, `polystrata_tuning`, `polystrata_optimum` |
| PolyStrata, 4 batch slots, 1M configured, all warm samples | 8.27 to 18.35 tok/s aggregate | same file, sections listed in 4.3 |
| PolyStrata, 4 batch slots, 128K configured | 15.7, 7.7 and 9.5 tok/s aggregate | same file, `polystrata_128k` |
| PolyStrata, hot expert pool with RAM keep of 4, 6, 8 GiB | 1,024 MiB each time | same file, `polystrata_ramkeep` |
| Mantissa, 1M configured, 32 output tokens | 8.6 tok/s | same file, `mantissa_1m` |
| Four requests through MipMoE's gateway (Ollama route) vs direct | 1.25 vs 8.31 tok/s aggregate | same file, `protocol_hub_swarm`, `mantissa_swarm` |
| Pagefile growth during one 64K run / one 1M run (llama.cpp) | 1,709 / 833 MiB | same file, `rows` |

The ledger records two hard limits in its own words: sustained non-speculative 100 tok/s for a
35B model on this hardware was not achieved, and cold 1M prefill remains minutes to hours
[M: `ASTRA_BUILD_LEDGER.json`, `hard_limits`].

**A caution on "1M context".** Every 1M row above is a server *configured* for 1,048,576 tokens
and tested with a short prompt. The needle test that produced the 1.421 tok/s figure used a
45-token prompt [M: `benchmarks/results/live_1m_verified.json`]. No artifact shows a run with a
million tokens actually in the context.

### 10.2 The gaps

1. **No upstream speed exists for this hardware class.** Every upstream row that looks close is
   an 8 GB card with 32 GB of RAM, a 12 GB card, or a 6 GB slice of a 96 GB cloud GPU with a
   48-vCPU host (sections 4.2, 5, 6.1). The nearest real small machines are Pithos on a GTX 1650
   4 GB with 16 GB RAM (18.8–19.0 tok/s on Qwen4 UD-IQ2_XXS) [U: `tools/pithos/README.md`] and
   PolyStrata community rows for a GTX 1650 4 GB (11.6 and 17.8 tok/s on other 35B-A3B models)
   [U: `tools/polystrata/docs/COMMUNITY_BENCHMARKS.md`]. The best single-stream number measured
   here is 11.85 tok/s.

2. **RAM, not VRAM, is the first wall.** Free RAM is about 0.15 GB under load (10.1). Upstream
   designs for long context move KV into pinned RAM at 12.4 GiB per slot at 1M (section 4.1).
   That does not fit beside an 11 GiB model in 16 GB [I]. The same is true of the upstream
   default of copying every expert into pinned RAM [U: `tools/strata/docs/DETAILS.md`; carried
   over]. The measurement agrees: PolyStrata found 4.0–4.6 GiB of RAM free for 7.8 GiB of
   experts outside VRAM, and its hot expert pool stayed at its 1,024 MiB floor whatever keep-free
   value was set (section 4.3).

3. **Windows turns VRAM overflow into silent slowness.** Without the host KV tier the 1M
   configuration put 13.9 GiB into shared GPU memory (10.1). Details and the cure are pain
   point 4 in `docs/PAIN_POINTS_SOLVED.md`.

4. **Independent server slots lower aggregate throughput here.** Four llama.cpp slots produced
   less than half the single-stream speed (10.1). Only PolyStrata's shared-window batching raised
   the aggregate: by a factor of about 2.3 in its best sitting (18.0 ÷ 7.79), and by less, or
   not at all, in later sittings. It stops improving at four slots, because further slots take
   their attention memory from the expert cache (section 4.3).

5. **Prefill dominates long-context use.** At the one measured cold rate, 41.47 tok/s, a full
   1M-token prompt would take about seven hours (1,048,576 ÷ 41.47 ≈ 25,300 s) [I]. That
   extrapolates one 4,742-token measurement and ignores any slowdown at depth, so the real figure
   is unknown and probably worse [I].

6. **Drafters cost VRAM that the budget does not have.** A DFlash2 drafter takes 414–542 MiB
   upstream (section 4.1) out of a 4,608 MiB safe budget. Embedded MTP is the only drafting
   measured here, and it helped only at 1M (table in section 9, row 12).

7. **Several engines exclude this machine outright.** Betelgeuse needs 12 GiB of VRAM and Junie
   Local 24 GB (sections 5 and 8.2).

8. **Evidence for the two most-cited levers is missing.** Predictive expert prefetch and elastic
   KV have upstream descriptions and no measurement on a 6 GB card anywhere in the material read.

---

## 11. Blended MipMoE blueprint

The blueprint is ordered by how much evidence each layer has on the target machine. It does not
promise a number that nobody has measured.

### 11.1 Layers

**Layer 0 — Gateway (engine-agnostic).** One local port that speaks OpenAI chat completions,
OpenAI Responses, Anthropic Messages and the Ollama API; stabilises the prompt prefix; repairs
tool calls; and enforces per-client defaults. As first read, the gateway (`mipmoe/server/app.py`)
served `/v1/chat/completions`, `/v1/messages`, `/api/tags`, `/api/chat` and `/api/generate`, had
no `/v1/responses` route, which Codex CLI requires (pain point 8), and forwarded chat bodies to
the backend unchanged [R]. Appeared later in the same file: routes `/v1/responses`,
`/v1/messages/count_tokens`, `/v1/models`, `/api/show`, `/api/ps` and `/metrics/middleware`, and
a request hook (`_mw_request`) that calls a prefix stabiliser in `mipmoe/proxy_middleware/`; not
reviewed, not run.
*Evidence:* prefix reuse cut a 114 s prompt evaluation to 6 s (section 9, row 11). *Counter
evidence:* the one run through the gateway was far slower than the direct run, 1.25 against
8.31 tok/s (section 6.1), so the gateway's own overhead has to be measured before it is trusted.

**Layer 1 — Backend selection.** Choose the engine per request from measured rows, never from
upstream claims. This exists: `select_backend` in `mipmoe/backends/select.py` reads
`benchmarks/results/backend_shootout.json` and picks by context size [R]. Given the spread in
section 4.3, selection should use a median of several samples and not a single best row [I].

**Layer 2 — KV placement.** Keep the host KV tier as the default above 128K; add elastic growth
so short conversations lend their KV VRAM to the expert cache; add a pinned-RAM budget sized for
16 GB. *Evidence:* the tier is the largest measured win in this repository (6.024 vs 1.598
tok/s). Elastic growth is unmeasured.

**Layer 3 — Expert placement.** A RAM expert budget with a keep-free floor, a CPU miss path
whose share depends on context length, and an interest ledger for read-ahead. *Evidence:* the
CPU-share setting that is best at 1M is harmful at 128K (section 9, row 7), so the share must be
chosen per request. A keep-free floor alone changed nothing in PolyStrata (section 4.3), so the
budget is only useful together with something that frees RAM. The ledger is unmeasured.

**Layer 4 — Swarm.** Route multi-agent work to a backend with shared-window batch slots, capped
at the measured optimum of four, with admission control in the gateway. *Evidence:* section 4.3,
including its spread. As first read, MipMoE's scheduler was a semaphore-bounded fan-out
(`SwarmScheduler` in the former `mipmoe/swarm.py`) and the `serve` command started llama-server
with one slot (`-np 1` in `mipmoe/cli.py`) [R]. Appeared later: a `mipmoe/swarm/` package with a
`ContinuousScheduler`; not reviewed.

**Layer 5 — Drafting.** Embedded MTP on by default at long context and off at short context,
where it was neutral. External drafters only if a measurement shows a net gain after their VRAM
cost.

**Layer 6 — Watchdog.** Stop or shrink before Windows spills into shared GPU memory. As first
read, a VRAM and thermal guard with an idle KV shrink hook existed (`WatchdogGuard.tick` in
`mipmoe/watchdog.py`); it read total dedicated memory from `nvidia-smi` (`read_gpu_metrics`) and
did not see shared GPU memory [R]. Appeared later: a `mipmoe/daemon/` package whose `probes.py`
names per-process GPU counters; not reviewed.

### 11.2 The primitives named in earlier passes

The earlier acronyms are kept so that older notes still resolve. The "Present" column is the
tree as first read on 2026-12-21, and the last column lists what appeared later. Nothing in the
last column was reviewed or run.

| Name | Purpose | Present as first read [R] | To build, as first read | Appeared later (not reviewed) |
|---|---|---|---|---|
| KEL, KV Elastic Ledger | KV grows with reach, is cut after prefill, spills cold rows to host RAM | host KV tier; `engine/kv/qsa_paged_kv.py`, `engine/kv/qsa_mmu.py`, `engine/runtime/kv_slab.cpp` | growth in place, post-prefill cut, RAM budget | — |
| EIL, Expert Interest Ledger | One ordered queue of demand and read-ahead expert reads | MoE cache flags passed to llama-server by the `serve` command in `mipmoe/cli.py` | the ledger itself | — |
| RPB, RAM Pin Budget | What is pinned, in what order, how much RAM stays free | nothing specific | keep-free floor, rank-by-need pinning | `mipmoe/daemon/` |
| PDS, PLE Direct Stream | The n-gram table is never resident | `engine/runtime/ple_reader.cpp`, `ple_prefetcher.cpp` | row cache sizing | — |
| CDS, Compact Drafter Stack | Most draft quality per MiB | `engine/runtime/suffix_drafter.cpp`, `engine/speculative/ngram_burst_editor.py` | only after a net-gain measurement | — |
| PRS, Prefix Reuse Store | A shared prefix is read once and reused across agents | `mipmoe/context_pager/prefix_cache.py` (keys only) | gateway wiring, slot persistence | `mipmoe/proxy_middleware/prefix.py`, `mipmoe/context_pager/slots.py` |
| SRR, Staged Read Ring | Overlap NVMe and PCIe reads with compute | `engine/runtime/arena.cpp` | staging ring | — |
| PHub, Protocol Hub | One port for every client protocol | OpenAI, Anthropic and Ollama routes in `mipmoe/server/app.py`; MCP stdio server in `mipmoe/mcp_server.py` | `/v1/responses`, Codex connector | a `/v1/responses` route; `mipmoe/proxy_middleware/responses_api.py`; a Codex entry in `mipmoe/connectors/apps.py` |
| DW, Discovery Wizard | Find installed runtimes on request | `mipmoe/discovery.py` | not assessed here | — |
| AWR, Adaptive Workload Router | Per-request engine settings | `mipmoe/router.py` classifies and annotates; the gateway reported the plan in a response header only (`route_headers` in `mipmoe/server/app.py`) | make the plan act | — |
| SSS, Swarm Slot Scheduler | Admit and place several agents on one weight stream | `SwarmScheduler` in the former `mipmoe/swarm.py` | batch-slot backend, admission | `mipmoe/swarm/scheduler.py`, `roles.py` |

One correction to the earlier pass: it described the gateway as `server/guardrail_proxy.py` and
backend detection as a single file. The gateway the connectors point at is
`mipmoe/server/app.py`, and backends are a package, `mipmoe/backends/` [R: directory listing].
`server/guardrail_proxy.py` still exists as a separate, older module.

**Connector drift found while checking the protocol hub.** As first read, in the former single
file `mipmoe/connectors.py` [R]: the Hermes connector wrote a JSON file at `~/.hermes/config`
with `provider: "openai-compatible"` under a `mipmoe` key, where Hermes documents
`~/.hermes/config.yaml` with a `model:` block and `provider: custom` (section 8.1), so it did not
configure Hermes as documented [I]. The OpenClaw connector wrote a `context_length` field, where
OpenClaw's documentation names `contextTokens` and `params.num_ctx`
[U: docs.openclaw.ai/providers/ollama/advanced]. There was no Codex connector. The Claude Code
connector did not set `CLAUDE_CODE_ATTRIBUTION_HEADER` (pain point 1).

That file has since been replaced by a `mipmoe/connectors/` package. A text search at about
16:00 found a Codex entry, a Hermes `config.yaml` target and `contextTokens` with
`params.num_ctx` in `apps.py`, and no `CLAUDE_CODE_ATTRIBUTION_HEADER` anywhere under `mipmoe/`.
The package was not reviewed and no connector was run, so whether the drift is fixed is for the
release pass to confirm. It is recorded here and in pain point 8; it is not fixed by this
document.

### 11.3 The three primitives most worth building first

1. **Prefix stabiliser with persistent slot reuse (Layer 0).** It is the only lever with a large
   measured effect that needs no engine work: 114.3 s to 5.95 s of prompt evaluation
   (section 9, row 11), against a time to first token of 18 s even for a short prompt at 1M
   (section 10.1). It works with every backend [I].
2. **Host KV tier with elastic growth (Layer 2).** The tier is the largest measured throughput
   gain in the repository, 3.8 times at 1M, and it cut shared GPU memory from 13.9 to 5.7 GiB
   (section 10.1). Elastic growth extends the same idea to short contexts, where VRAM is
   otherwise reserved for KV that is never used [I].
3. **Shared-window batch slots behind a swarm scheduler (Layer 4).** It is the only measured way
   to raise aggregate throughput on this machine: 2.3 times at four slots in the best sitting,
   where llama.cpp's independent slots lost more than half (section 10.1). The gain is not yet
   dependable: four-slot aggregates ranged from 7.27 to 18.35 tok/s (section 4.3). The scheduler
   is worth building because it also caps slots at the measured optimum and keeps agents from
   queueing blindly; the throughput claim needs repeated samples on an agent workload first.

These three are ranked on evidence, not on expected size of gain.

Free RAM is the resource that is actually exhausted (gap 2), and the first test of a RAM lever
is now in: a keep-free floor did nothing, because there was no spare RAM to hand out
(section 4.3). What remains untested is anything that gives RAM back, such as a hard cap on the
engine's expert pool (`--ram-experts-mib`) or a smaller pinned KV [I]. Elastic KV and predictive
expert prefetch are still unmeasured anywhere on a 6 GB card (gap 8).

### 11.4 Distance to the stated goals

| Goal | Best measured here | Gap | Primitive hypothesised to close it | Status of the hypothesis |
|---|---|---|---|---|
| 100+ tok/s aggregate | 18.35 tok/s in the best single sample, PolyStrata, 4 slots, 32-token outputs; other four-slot samples went as low as 7.27 [M: `benchmarks/results/backend_shootout.json`, `polystrata_optimum`, `polystrata_swarm`] | about 5.4 times from the best sample | batch slots (9) with MTP in slots (12), something that frees RAM for experts (8) and predictive prefetch (6) | unproven. Upstream reports 105 tok/s for three chats on an RTX 4070 Laptop 8 GB [U: `tools/polystrata/docs/BATCHING.md`], a larger and newer card. No measurement shows this machine can reach it. |
| 100+ tok/s single stream | 11.85 tok/s at 128K [M: `benchmarks/results/llama_128k_sustained.json`] | about 8.4 times | none identified | the ledger lists this as a hard limit that was not achieved |
| 1M context, configured | works: needle recalled at 6.024 tok/s [M: `benchmarks/results/measure_1m_kvtier_needle_check.json`] | none for capacity | host KV tier (2) | measured |
| 1M context, populated | never measured | unknown; roughly seven hours of prefill by extrapolation (gap 5) | prefix stabiliser and slot persistence (11) so the cost is paid once; retrieval-first context paging so it is rarely paid at all | unproven |
| Fast first token at long context | 18.32 s at 1M for a short prompt [M: `benchmarks/results/root_cause_profile.json`] | no target set | warm slots and prefix reuse (11) | partly measured (section 9, row 11) |

The honest reading is that the aggregate goal needs a five-fold improvement that no measurement
supports yet, the single-stream goal is recorded as not achieved, and "1M context" is true as a
configured capacity and unproven as a working length.

---

## 12. Binary inspection

**Tool.** `rea-agents@7.2.0` (MIT), run from a scratch directory outside the repository.

**Depth.** No decompiler engine is configured, so inspection stayed at metadata, import tables,
embedded GPU object inventory and printable strings. The `analyze` command failed on every
target with exit code 1 and this message:

> `code: provider_unavailable` — "No analysis tool that can open this file is set up on this
> computer yet."

The reported reasons were that `GHIDRA_INSTALL_DIR` is not set and that no IDA registration file
is configured. Nothing was installed to change that. `rea doctor` also reported
`healthy: false`, citing a stale skill identity and a foreign `rea` registration in another
tool's configuration; that was left untouched.

**Scope.** Only open-source-licensed binaries were inspected.

| Target | Licence basis | Inspected |
|---|---|---|
| Ollama 0.40.4 (`ollama.exe` and its `lib/ollama` directory) | MIT | yes |
| Magnitude CLI 0.3.27 (launcher, `magnitude.exe`, `magnitude-service.exe`) | Apache-2.0; LICENSE file ships beside the binaries | yes |
| `tools/mantissa/build/mantissa.exe` | MIT, built locally | yes |
| `tools/polystrata/build/strata-poly.exe` | MIT, built locally | yes |
| `tools/pithos/build/pithos.exe` | MIT, built locally | yes |
| `tools/llama_src/build/bin/llama-server.exe` | MIT, built locally | yes |
| LM Studio | — | **skipped: proprietary EULA** |
| `tools/seppia/build-win/seppia.exe` | Business Source License 1.1 | skipped: not a permissive licence |
| `ggml-cuda.dll` files (Ollama, `tools/llama`, `tools/llama_src`) | MIT | not inspected in this pass |

### 12.1 Ollama

- **Build** (`inspect-go-binary`): module `github.com/ollama/ollama` v0.40.4, Go 1.26.0, cgo
  enabled, 54 dependencies including the gin HTTP framework, cobra and SQLite.
- **Linked GPU libraries** (`inspect-pe-imports`): none. The executable imports only
  `KERNEL32.dll` and the Windows C runtime. GPU backends are separate files loaded at run time:
  `lib/ollama/cuda_v12` and `cuda_v13` (each with `ggml-cuda.dll` and cuBLAS), a Vulkan
  directory, several `ggml-cpu-*.dll` variants, `libllama.dll`, and a bundled `llama-server.exe`.
- **HTTP surface** (strings and handler symbols): `/api/generate`, `/api/delete`, `/api/blobs/`,
  `/api/usage`, `/v1/chat/completions`, `/v1/responses`, and a truncated `/v1/mess…`. Go stores
  strings concatenated, so some literals are partial. Handler names include Chat, Generate,
  Embed, Ps, Pull, Push, Show, List, Copy, Create and Delete, plus middleware named for Anthropic
  Messages and for Responses.
- **Flags** (environment variable names): `OLLAMA_NUM_PARALLEL`, `OLLAMA_MAX_LOADED_MODELS`,
  `OLLAMA_MAX_QUEUE`, `OLLAMA_KEEP_ALIVE`, `OLLAMA_CONTEXT_LENGTH`, `OLLAMA_KV_CACHE_TYPE`,
  `OLLAMA_SCHED_SPREAD`, `OLLAMA_GPU_OVERHEAD`, `OLLAMA_LOAD_TIMEOUT`, `OLLAMA_LLM_LIBRARY`,
  `OLLAMA_HOST`, `OLLAMA_MODELS`, and the llama.cpp names `LLAMA_ARG_FIT` and
  `LLAMA_ARG_FIT_TARGET`.
- **Scheduler symbols**: methods for processing pending and completed requests, loading,
  choosing a runner to unload, expiring runners, waiting for VRAM recovery, and disabling memory
  mapping under host memory pressure.
- **Release audit** (`audit-release-exposure`): 15 checks; one low-severity finding (a debug
  symbol path), 11 unknown, 3 not assessed.

What this shows [I]: Ollama is a Go scheduler and API layer in front of a bundled llama.cpp
server, with GPU support entirely in swappable backend DLLs. Its concurrency and lifecycle
behaviour is set by the environment variables that its FAQ documents (section 8.3). No IPC
mechanism other than HTTP was identified at this depth.

### 12.2 Magnitude CLI

- The command on the PATH is a 197 KB signed launcher that resolves a versioned install
  directory and starts the real executable.
- `magnitude.exe` is a Bun standalone executable (layout `bun-1.3.9`) with 11 embedded modules.
- `magnitude-service.exe` is a Rust binary. It imports Windows system, crypto and socket
  libraries and **no GPU library**. `inspect-gpu-code-objects` found no embedded CUDA objects.
  Its strings contain NVRTC library names, which suggests kernels are compiled at run time [I].
- **HTTP surface** (strings): `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/responses`,
  `/v1/messages`, `/v1/messages/count_tokens`, `/v1/proxies/codex`, `/v1/proxies/hermes`. Paths
  named `/v1/traces`, `/v1/metrics` and `/v1/logs` also occur and look like telemetry export
  endpoints rather than served routes [I].
- **IPC and configuration** (environment variable names): `MAGNITUDE_OWNER_PIPE`,
  `MAGNITUDE_RPC_VERSION`, `MAGNITUDE_SERVICE_ORIGIN`, `MAGNITUDE_INFERENCE_BASE_URL`,
  `MAGNITUDE_ANTHROPIC_BASE_URL`, `MAGNITUDE_CLAUDE_CODE_PROXY_BASE_URL`,
  `MAGNITUDE_CODEX_PROXY_BASE_URL`, `MAGNITUDE_HERMES_PROXY_BASE_URL`, `MAGNITUDE_USE_LOCAL`,
  `MAGNITUDE_OTEL_ENDPOINT`. The pipe and RPC names indicate a pipe-based channel between the
  CLI and the service [I]; its protocol was not examined.
- **Failures.** `analyze-javascript-application` rejected the executable ("JavaScript application
  analysis accepts only a directory or an .asar file"). After `extract-artifact` unpacked the
  Bun payload, the same command rejected the directory ("the complete inventory has entries but
  no JavaScript, HTML, package.json, source map, or nested ASAR inputs"). The embedded modules
  were therefore not analysed.

### 12.3 Locally built engines

| Binary | GPU library imported | Embedded GPU code objects | Target |
|---|---|---|---|
| `mantissa.exe` | `cublas64_13.dll` (6 functions) | 147 | `sm_86` |
| `strata-poly.exe` | `cublas64_13.dll` (9 functions) | 65 | `sm_86` |
| `pithos.exe` | none; imports `WS2_32.dll` (sockets) | 0 | — |
| `llama-server.exe` | none; imports `llama-server-impl.dll` | 0 | — |

The kernel counts inside those objects are zero because payload decoding was not requested; the
inventory lists objects, not kernels. `sm_86` is the architecture of the RTX 30 series, so both
CUDA engines were built for this card [I]. The Pithos build imports no GPU library; whether it
reaches a GPU through a dynamically loaded API was not determined. The llama.cpp executable is a
thin front for a DLL, and its CUDA code is in `ggml-cuda.dll`, which was not inspected.

### 12.4 Other tool errors, for the record

- `inspect-file-strings` on `ollama.exe`: `resource_constraint`, "The selected window holds more
  than 32768 strings." It was worked around by reading the file in windows (70,430 strings for
  Ollama, 361,403 for the Magnitude service).
- `inspect-pe-imports` with a summary view and no evidence file: `invalid_request`, "Summary
  delivery requires --evidence_output so complete source Evidence remains available." This was a
  usage error and the command succeeded when re-run correctly.

---

## 13. Sources

**Local clones read** (`tools/`): `strata` (v0.2.28), `polystrata` (v0.2.20), `magnitude`
(commit `e0cf574`), `mantissa` (2.1.0), `betelgeuse` (v0.10.1), `pithos` (v0.9.5), `llama_src`
(llama.cpp, commit `630552e`). Licences were read from each clone's LICENSE file.

**Web pages fetched on 2026-12-21:** github.com/vllm-project/vllm;
docs.vllm.ai/en/latest/features/automatic_prefix_caching/; github.com/Niko1221/Strata and its raw
README; github.com/martianacademy/deimos-stream; github.com/PKU-SEC-Lab/HybriMoE;
arxiv.org/abs/2504.05897; github.com/nousresearch/hermes-agent;
hermesagent.com/docs/integrations/providers; junie.jetbrains.com/local; github.com/ollama/ollama;
docs.ollama.com/faq; docs.openclaw.ai/providers/ollama/advanced.

**MipMoE artifacts:** `ASTRA_BUILD_LEDGER.json` and the files under `benchmarks/results/` named
in the tags above.

**Could not be reached or confirmed:**

- The three Junie Local mechanisms (no primary source in three passes).
- `HERMES_API_TIMEOUT`.
- vLLM block tables and vLLM's draft verification.
- Strata 0.2.36 behaviour (only the version number was confirmed).
- The "222.7 MB" selector, `STRATA_RAM_KEEP_GIB=4` as a recommendation, `--parallel 0`, and both
  6 GB speed claims for Strata/PolyStrata.
- TinyLFU in Mantissa, and DeimosStream "v0.10.0" as a release.
- Decompiler-level analysis of any binary.

---

## 14. Addendum 2026-12-21 (doom-hunter pass): expert-cache policy and prefetch mechanisms

Scope: mechanisms found while building `docs/BREAKTHROUGH_RADAR.md`. This addendum adds
to sections 3 to 6 and 9; it changes none of their findings. Static reading only: no code from
the sources below was built, applied or run, and no MipMoE measurement was taken for it.
Tags as defined at the top of this document.

### 14.1 ps5-linux-moe-stream: three cache and prefetch mechanisms

**Source.** `github.com/fernandoislas91/ps5-linux-moe-stream`, created 2026-12-07 [U: `gh api`].
It is one patch file (866,879 bytes) on llama.cpp commit `d2bceda`, and the README names "PS5LM" by
Nicholas Tindle as the origin. **The repository has no LICENSE file** (the licence endpoint returned
404); the README says "MIT / Apache-2.0 matching upstream", which is unverified, and the patch's
origin is unlicensed as far as was found. Treat it as ideas only. The patch text was read with
`grep`; the REA binary tools were not used because the artifact is source text, not a binary.

**What the local tree already has.** `tools/llama_src` (llama.cpp commit `630552e`, 2026-12-18) has
a MoE cache that keeps, per expert, a combined recency-and-frequency score (CRF) that decays with a
fixed half-life of 128 tokens, groups cache slots into 8 power-of-two score classes with one LRU
list per class, and evicts the slot with the greatest age divided by two to the class
[R: `tools/llama_src/src/llama-moe-cache.cpp`, struct `moe_cache_lru`].

**What the patch adds to that cache.**

1. **A runtime half-life.** The half-life becomes a setting (`LLAMA_MOE_CRF_HALF_LIFE`, clamped 8 to
   2048 tokens, patch default 1024), and the number of score classes grows from 8 to 12 so the
   class count covers the longest half-life [U: patch, `src/llama-moe-cache.cpp`].
2. **Transient prefill slots.** When a prefill batch (more than 8 tokens, setting
   `LLAMA_MOE_PREFILL_MIN_NTOK`) fills slots while the cache is already full, those slots are
   flagged transient and are the first victims, so prompt processing does not push out the
   experts a decode run has warmed. In that state a prefill batch also leaves the experts' scores
   and the per-layer decay clock unchanged, and hits it makes are not promoted
   [U: patch, same file; `LLAMA_MOE_PREFILL_PROTECT`].
3. **Predicted-expert prefetch (decode only).** Tensors carry a predicted router top-K for the
   next layer and the one after, computed from the current layer's state; an online conditional-
   probability table over layer-to-layer expert pairs supplies a fallback; prefetch of uncached
   predicted experts is confidence-gated [U: patch, declarations and comments around the router
   hooks; the gate thresholds and the exact predictor maths were not read].

**Why the first two matter on this host [I].** The Dec 5 cache sweep shows the overall hit rate far above the
large-batch hit rate: 68.29% against 14.95% at 1024 MiB, and 53.75% against 5.09% at 512 MiB
[M: `benchmarks/results/moe_cache_sweep_latest.json`]. That is consistent with prefill batches
evicting decode experts, though the file does not isolate the cause, and the same sweep has the
uncached baseline (4.82 tok/s) ahead of every cached row. It is an older, interrupted sweep.

**Claimed result.** The README's table lists an RTX 3050 6 GB desktop (Core i5-6500, 32 GB RAM,
Optane, Linux) at 9.4 tok/s generation for Qwen4-35B-A3B Q4_K_M with a 2.4 GiB cache, and 13.5
tok/s for Qwen3.6-35B-A3B [U: README]. The README publishes no run with and without items 1 to 3,
so the effect of the policy changes themselves is NOT VERIFIED.

**Zero-copy, as claimed.** The README credits "zero-copy" to reads landing in GPU-mapped memory on
the PS5's unified GDDR6. The desktop launch script uses `--moe-cache-mib` as a VRAM cache and a
separate `LLAMA_PREAD_THREADS` pool, so on a discrete card the claim is NOT VERIFIED and is not
carried over.

**Same idea, different direction.** Strata 0.2.37's notes claim the opposite handling of prefill:
"prefill-warmed expert usage seeding", worth "+18%-33%" turn-1 decode [U: Strata release
`v0.2.37`, 2026-12-21]. Both are statements by their authors; a three-arm A/B on this host is
ticket 1 in `docs/BREAKTHROUGH_RADAR.md`.

### 14.2 llama.cpp PR #35007: read-ahead of expert tensors during large batches

Open since 2026-12-17 [U: `github.com/ggml-org/llama.cpp/pull/35007`]. With `--moe-cache-prefetch`
and the direct-I/O expert reader, a prefill batch reads the other expert tensors of the current
layer, and the same tensor of the next layer, into a host buffer while the GPU computes; uploads then
copy from the buffer. It reads only uncached experts, only when the current layer used at least
half its experts, and only for batches over 32 tokens [U: discussion #34818]. Output is stated to be
identical. The author's numbers (+23.4% at 4k, +22.1% at 16k prompt on a 16 GB Mac mini M4) were
taken on Metal only. The mechanism's precondition is that prefill waits on SSD reads with an idle
GPU, which this host's cold prefill (41.47 tok/s [M: `persistent_prefix_latest.json`]) has not been
profiled for; see ticket 5 in the radar.

### 14.3 Magnitude changelog, 0.3.28 to 0.3.47 (public), against the 0.3.27 clone

Only the changelog was read, not the source. Relevant statements [U:
`packages/launcher/CHANGELOG.md` on `main`]: free VRAM under Windows WDDM is bounded by a live NVML reading
with stale-reading refresh; DXGI and Vulkan budgets are tracked live beside physical VRAM;
`cuMemGetInfo` failure under WDDM pressure falls back to NVML instead of panicking; the elastic
expert bank's growth-refusal sawtooth under WDDM is fixed; WDDM "Shared GPU Memory" ceilings enter
the memory budget. These match the gap noted in section 11.1, Layer 6 (the watchdog did not see
shared GPU memory), and are the source of ticket 4 in the radar.

### 14.4 Not carried forward

- **Pack of Pups** (`huggingface.co/loyalai/pack-of-pups`): exists; its card says ternary and does not
  say "1.58-bit". The only speed row is a community GGUF of 17.1 GB that needs a patched fork;
  rejected, reasons in the radar.
- **vLLM `kv_offload.html`**: 404. The KV offloading page is `kv_offloading_usage`; it restates the
  host KV tier already measured here (section 9, row 2).

**Sources fetched 2026-12-21:** the repositories and pages named in `docs/BREAKTHROUGH_RADAR.md`
(its table lists every URL class); llama.cpp pull requests 35007, 31709, 25294 and 21609 and
discussions 23324 and 34818; Strata release `v0.2.37`; `magnitudedev/magnitude` `CHANGELOG.md`.
