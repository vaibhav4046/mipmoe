# Pain points of local agentic inference, and how MipMoE addresses them

Written 2026-12-21. Companion to `docs/REA_SYNTHESIS.md`.

This document covers eight problems that make local models frustrating to use with coding agents
on a small machine. Each section has the same shape: the symptom, the root cause with its source,
the cure as a concrete design, how the cure will be verified, and its status.

The title says "solved" because that is the goal. The Status line of each section says how far
each cure actually is. Most are designs.

## Reading the tags

| Tag | Meaning |
|---|---|
| **[M: path]** | Measured on the target machine (RTX 3050 6 GB, 16 GB RAM, Windows). The path is the artifact holding the number. |
| **[U: source]** | Upstream statement: a project's own documentation or issue tracker, at the URL or local clone path given. Not reproduced here. |
| **[R: file, symbol]** | Read in this repository's code. |
| **[I]** | Inference from the tagged facts. |
| **illustrative, not measured** | A description of a symptom for which this repository has no measurement and no upstream source. |

Upstream documentation is paraphrased, not quoted. Error messages from runs on the target
machine are reproduced exactly.

### A note on the code status in this document

The `mipmoe/` package was being rebuilt by parallel work while this document was written. Between
about 13:30 and 14:00 local time on 2026-12-21 the single files `mipmoe/connectors.py` and
`mipmoe/swarm.py` were replaced by packages, and `mipmoe/proxy_middleware/`, `mipmoe/daemon/`,
`mipmoe/swarm/`, `mipmoe/connectors/` and `mipmoe/agent/` appeared, along with new test files. A
last look at about 16:00 found those packages still changing.

`benchmarks/results/backend_shootout.json` also grew during the day. Numbers from it are quoted
as the file stood at 15:55, with the name of the section of the file they come from.

For that reason:

- Code is cited by file and symbol name, not by line number.
- "As first read" means the tree at about 13:30. "Appeared later" names code that was added
  afterwards. This document read the later code only far enough to name it. It did not review it,
  and it ran no tests.
- Every Status line is "Design — implementation status filled in at release". No cure is
  certified as implemented here. The release pass must re-check each "gap" listed below against
  the final tree.

The module names used in each section are the intended homes for each cure:
`mipmoe/proxy_middleware/`, `mipmoe/context_pager/`, `mipmoe/daemon/`, `mipmoe/swarm/`,
`mipmoe/server/` and the connectors.

---

## 1. Prefix-cache busts

### Symptom

Every turn of an agent loop re-evaluates the whole prompt. The backend reports zero reused
tokens, and the time to first token is the full prefill time again.

On the target machine, a first request of 4,742 prompt tokens with nothing cached spent
114.3 s in prompt evaluation. The next request, 4,769 tokens of which 4,226 were served from
the cache, spent 5.95 s [M: `benchmarks/results/persistent_prefix_latest.json`]. The difference
between those two numbers is what a bust costs on every turn.

Upstream reports show the same shape on other hardware: a 2,811-token prompt fully reprocessed
in about 12.7 s, and prompts of about 70,000 tokens reprocessed three times at about 40 s each
[U: github.com/ggml-org/llama.cpp/issues/24055].

### Root cause

Prefix reuse is exact. llama.cpp compares the new prompt to the previous one and evaluates only
the unseen suffix [U: `tools/llama_src/tools/server/README.md`, `cache_prompt`]. vLLM states the
consequence directly: a prompt that differs at one token recomputes that block and every block
after it [U: docs.vllm.ai/en/latest/features/automatic_prefix_caching/]. Anything that changes
bytes near the start of the prompt therefore discards everything after it.

Four things change those bytes.

1. **A per-conversation block at the very start of the system prompt.** Claude Code prepends an
   attribution block containing a fingerprint derived from the conversation. Anthropic's own
   endpoint strips it, and the documentation says that every other upstream receives the block as
   part of the prompt [U: code.claude.com/docs/en/llm-gateway-protocol]. For a local backend this
   makes the first tokens differ between conversations, so nothing is shared across them [I].
2. **Tool definitions in a different order or with different key order.** The tool list is
   rendered into the prompt ahead of the conversation, so a reordering moves the first differing
   token to the top [I]. No upstream issue naming tool order as the cause was found; this is
   inference from the exact-prefix rule.
3. **Reasoning that is present in one turn and absent in the next.** llama.cpp can leave thoughts
   in the content or move them to a separate `reasoning_content` field
   [U: `tools/llama_src/tools/server/README.md`, `--reasoning-format`]. If a client sends prior
   reasoning back on some turns and not on others, the rendered history diverges at the first
   assistant turn [I]. This too is inference; no upstream issue was found for it.
4. **Whitespace drift** in re-serialised JSON or templates: illustrative, not measured.

There is also a backend-side cause that a gateway cannot fix. On hybrid or recurrent models,
llama.cpp can invalidate its context checkpoints and fall back to reprocessing the whole prompt
[U: github.com/ggml-org/llama.cpp/issues/24055]. Whether the model used here is affected has not
been tested.

### Cure design

Module: `mipmoe/proxy_middleware/` (prefix stabiliser), using the key functions in
`mipmoe/context_pager/prefix_cache.py`.

The stabiliser runs on every request before it is forwarded, and makes the bytes that reach the
backend depend only on the meaning of the request.

1. **Canonical tools.** Sort the tool array by tool name. Rebuild each tool with keys in sorted
   order at every level. Do not change any description text.
2. **Uniform reasoning.** Remove think blocks and `reasoning_content` from every prior assistant
   turn, always. Never keep it on some turns: always-absent is stable, sometimes-present is not.
3. **System prompt bytes are never rewritten.** The stabiliser does not trim, reflow or
   re-encode system or user text. Silent edits there would change model behaviour.
4. **Volatile blocks are removed at the client, not in the gateway.** For Claude Code, the
   connector sets `CLAUDE_CODE_ATTRIBUTION_HEADER=0`, which is the documented way to omit the
   attribution block [U: code.claude.com/docs/en/llm-gateway-protocol].
5. **Slot affinity.** Hash the canonical tools and system prompt, and use the hash to pin the
   conversation to one backend slot (`id_slot`) with `cache_prompt` on
   [U: `tools/llama_src/tools/server/README.md`, `id_slot`, `cache_prompt`]. The hash excludes
   the messages, because a hash that moved every turn would pick a cold slot every turn.
6. **Divergence report.** For each conversation, compare the canonical prefix with the previous
   turn's and record the length of the common prefix. A short common prefix on a later turn is a
   bust, and the offset says which field caused it.
7. **Accounting.** Read the backend's reused-token count (`cached_tokens` in usage,
   `tokens_cached` in timings) and expose reuse ratio per client.

Whitespace is deliberately not normalised. Canonical JSON for the structured parts removes
serialisation drift; free text is left alone.

### How it will be verified

- **Metric:** reused-token ratio on turn 2 and later, `cached_tokens ÷ prompt_tokens`, and time
  to first token on turn 2 against turn 1. The measured reference is 4,226 of 4,769 tokens
  (88.6%) and 5.95 s against 114.3 s [M: `benchmarks/results/persistent_prefix_latest.json`;
  ratio computed here].
- **Unit test:** take one recorded multi-turn request sequence; shuffle the tool order, permute
  tool keys, and toggle reasoning on prior turns; assert the forwarded prefix is byte-identical
  in every variant.
- **Regression test:** assert system and user text pass through unchanged, byte for byte.
- **Live test:** replay the sequence against a real backend with the stabiliser off and on, and
  write both reuse ratios to `benchmarks/results/`.

### Status

Design — implementation status filled in at release.

As first read: think-block removal and a stable prefix hash
[R: `mipmoe/context_pager/prefix_cache.py`, `strip_think_blocks`, `prefix_key`], with a test that
the key ignores reasoning [R: `tests/test_context_pager.py`,
`test_prefix_cache_is_thinking_invariant`]. That module computes keys only; the gateway forwarded
request bodies unchanged.

Appeared later: a stabiliser (`stabilize`, `canonical_tools`, `cache_fields` in
`mipmoe/proxy_middleware/prefix.py`) called from the gateway (`_mw_request` in
`mipmoe/server/app.py`), and a test file `tests/test_proxy_middleware.py`. Not reviewed, tests
not run, and no live reuse ratio has been measured with it.

Gap to re-check at release: the Claude Code connector, as first read, did not set
`CLAUDE_CODE_ATTRIBUTION_HEADER` (`_claude_env` in the former `mipmoe/connectors.py`).

---

## 2. Flaky tool calls, schema violations and broken patches

### Symptom

Illustrative, not measured: the model emits a tool call that is almost valid. The JSON is wrapped
in a code fence, has a trailing comma, uses Python literals, or stops before the closing brace.
The tool name has a prefix the client did not declare. A required argument is missing. A patch
has hunk headers whose line counts do not match the body, so the client's patch tool rejects it
and the agent retries the same edit.

This repository has no measurement of how often this happens with its model. That rate is one of
the things the verification below is meant to produce.

### Root cause

- **Template handling.** llama.cpp supports tool calls through native handlers for recognised
  chat templates and a generic handler otherwise, and notes that the generic path can use more
  tokens and be less efficient than a model's native format
  [U: `tools/llama_src/docs/function-calling.md`]. Parallel tool calls are off by default
  [U: same file].
- **Unconstrained sampling.** The server can constrain output with a grammar or a JSON schema
  [U: `tools/llama_src/tools/server/README.md`, `grammar`, `json_schema`], but a plain chat
  request does not ask for that. Without a constraint, valid JSON is only likely, not guaranteed
  [I].
- **Aggressive quantisation.** A 1–2 bit model is expected to make more near-miss errors than a
  full-precision one [I]. No source or measurement for this was found.
- **Patch arithmetic.** A unified diff states line counts in each hunk header. Counting is a weak
  point for language models [I], and a wrong count makes an otherwise correct patch unusable.
- **Retry loops.** A client that receives an invalid call usually returns an error to the model,
  which costs a full turn each time [I].

### Cure design

Module: `mipmoe/proxy_middleware/` (tool-call repair shield), with patch checking backed by
`mipmoe/context_pager/edit_verify.py`.

The shield sits on the response path. It never invents content; it applies a repair only when
exactly one reading exists.

1. **Buffer.** For streamed responses, hold tool-call fragments until the call is complete. Text
   tokens keep streaming.
2. **Parse, then repair in a fixed order.** Strip one enclosing code fence. Remove trailing
   commas. Map Python literals to JSON literals. Convert single-quoted strings. Close unbalanced
   braces or an unterminated string only when the backend reported that generation stopped for
   length. Record every repair applied.
3. **Resolve the tool name.** Exact match first; then a match after removing a namespace prefix
   and folding case; then a similarity match above a fixed cutoff, accepted only if exactly one
   declared tool passes.
4. **Validate against the declared schema.** Check required properties, types and enums from the
   tool definition the client sent.
5. **Check patches.** If an argument looks like a unified diff, recount each hunk and correct the
   header counts when the body is otherwise well formed. Where the target file is available,
   verify the context lines against it.
6. **Decide.** Valid or repaired: forward. Not repairable: do not forward the broken call. Return
   an error in the client's own protocol, and optionally make one bounded re-ask to the backend
   with the validation error appended. One retry, never a loop.
7. **Constrain at the source where possible.** When the client requires a tool call, pass the
   tool's schema to the backend as a JSON-schema constraint so that the call is valid by
   construction.
8. **Count.** Calls seen, repaired, rejected and schema-invalid, exposed as middleware metrics.

### How it will be verified

- **Metrics:** tool-call validity rate before and after the shield; repairs per 1,000 calls by
  kind; rejected calls; retries avoided.
- **Unit tests:** a corpus of malformed calls, one per repair kind, each with its expected
  output or expected rejection. A property test that a valid call passes through unchanged. A
  test that an ambiguous input is rejected rather than guessed.
- **Patch tests:** diffs with wrong header counts are corrected; diffs with wrong context are
  rejected.
- **Live test:** a fixed set of tool-using tasks run against the real model with the shield off
  and on, with counts written to `benchmarks/results/`. This also yields the baseline error rate
  that is currently missing.

### Status

Design — implementation status filled in at release.

As first read: an edit verifier for patches [R: `mipmoe/context_pager/edit_verify.py`,
`verify_edit`]. Nothing in the gateway inspected tool calls.

Appeared later: `repair_json`, `match_tool_name`, `validate_schema`, `shield_calls` and
`ToolCallBuffer` in `mipmoe/proxy_middleware/repair.py`; a hunk checker in
`mipmoe/proxy_middleware/diffcheck.py`; counters served at `/metrics/middleware`; and
`tests/test_proxy_middleware.py`. Not reviewed, tests not run, and nothing has been measured
against the real model.

---

## 3. Context stuffing and KV-cache exhaustion

### Symptom

An agent pastes whole files and long tool outputs into the conversation. The context grows until
the KV cache no longer fits, and the machine slows down sharply or the server fails.

Measured on the target machine:

- A server configured for 1M tokens used 13,055 MiB of private memory, against 5,953 MiB with the
  cold KV kept in a host tier [M: `ASTRA_BUILD_LEDGER.json`, M15c].
- One 1M run left 95 MiB of RAM available and 7,988.5 MiB in shared GPU memory
  [M: `benchmarks/results/backend_shootout.json`, `rows`].
- A 16-slot batch failed to start with "ERR not enough VRAM to grow the attention cache to 1024
  rows" [M: same file, `polystrata_swarm_16`].
- The KV for 1M tokens at 16-bit precision would be 20 GiB; at 128K with 4-bit KV it is
  0.703 GiB [M: `benchmarks/results/kv_1m_latest.json`].
- Reading a cold prompt runs at 41.47 tok/s [M: `benchmarks/results/persistent_prefix_latest.json`],
  so every stuffed token also costs time.

### Root cause

KV memory grows linearly with the number of tokens in the context [M: geometry above]. The
machine has 6 GB of VRAM and about 0.15 GB of free RAM under load
[M: `benchmarks/results/llama_128k_sustained.json`], so there is nowhere for it to grow.

Clients do not help. Agents default to sending everything they have [I]. Servers allocate for
the declared window: Ollama multiplies the context allocation by the number of parallel requests
[U: docs.ollama.com/faq]. When the window is exceeded, llama.cpp returns a context-limit error
unless context shift is enabled, and context shift is off by default
[U: `tools/llama_src/tools/server/README.md`, `--context-shift`, `context_limit`].

A large configured window is also not the same as a usable one. Every 1M result in this
repository was obtained with a short prompt; the needle test used 45 prompt tokens
[M: `benchmarks/results/live_1m_verified.json`].

### Cure design

Module: `mipmoe/context_pager/`.

The principle is retrieval first: keep a small working window and fetch material when it is
needed, instead of holding everything in the context.

1. **Index, do not paste.** Build a symbol index of the repository once. Store names, kinds,
   paths, line spans and modification times.
2. **Select within a budget.** For each request, score indexed symbols against the query terms,
   prefer recently modified files, and add source until a token budget is reached. The budget
   comes from the workload router, between 32,768 and 131,072 tokens
   [R: `mipmoe/router.py`, `PAGER_MIN_TOKENS`, `PAGER_MAX_TOKENS`, `pager_budget`].
3. **Fixed window layout.** In order: the stable prefix (system prompt and tools, untouched, so
   pain point 1 stays solved); a ledger summary of decisions and facts; the retrieved pages; the
   most recent turns.
4. **Evict by replacing, not truncating.** When the window is full, the oldest tool outputs are
   replaced by a ledger entry and a handle that can be fetched again. The prefix is never
   evicted.
5. **A hard cap.** The gateway refuses a request that exceeds the smaller of the client's
   declared window and the backend's real window minus a reserve, with an error in the client's
   protocol. A clear refusal is better than a spill into shared memory.
6. **Raw long context stays available** as an explicit mode for the cases that need it, with its
   cost stated.

### How it will be verified

- **Metrics:** prompt tokens per turn (median and 95th percentile); peak private memory and
  shared GPU memory; task success on a fixed task set.
- **A/B test:** the same tasks run once with stuffing and once with paging. Paging passes if
  success does not drop while tokens per turn and peak memory fall. The thresholds are set from
  the stuffing baseline, which has to be measured first.
- **Unit tests:** selection respects the budget; the prefix bytes are unchanged by paging;
  eviction leaves a retrievable handle. Existing tests are in `tests/test_context_pager.py`.
- **Needle test with retrieval:** a fact placed in an indexed file, not in the context, is
  recovered.

### Status

Design — implementation status filled in at release.

As first read: repository indexing and budgeted selection
[R: `mipmoe/context_pager/pager.py`, `index_repository`, `select`], a decision ledger
[R: `mipmoe/context_pager/ledger.py`, `append_entry`], and budget sizing
[R: `mipmoe/router.py`, `pager_budget`]. These were reachable from the CLI and the MCP server
[R: `mipmoe/cli.py`, `mipmoe/mcp_server.py`]. The gateway's request path did not page: it
computed a routing plan and reported it in a response header only (`route_headers` in
`mipmoe/server/app.py`).

Appeared later: `mipmoe/context_pager/graph.py` and `slots.py`, a larger `pager.py`, and
`mipmoe/agent/` modules that import the pager. Not reviewed.

Gaps to re-check at release: steps 3 to 5 (window layout, eviction by handle, hard cap in the
gateway), and the A/B result, which does not exist.

---

## 4. Windows: desktop VRAM, the shared-memory cliff and pagefile thrash

### Symptom

Throughput collapses with no error. The model appears to load and run, but slowly and
unevenly.

Measured on the target machine:

- The idle desktop already holds 1,108.3 MiB of shared GPU memory, and `nvidia-smi` cannot
  attribute desktop VRAM use [M: `ASTRA_BUILD_LEDGER.json`, P0_root_cause_profile].
- A 128K run used 5,993 of 6,144 MiB of VRAM and left 0.147 GB of RAM free
  [M: `benchmarks/results/llama_128k_sustained.json`].
- At 1M without the host KV tier, 13,895.8 MiB went to shared GPU memory and the server decoded
  at 4.22 tok/s; with the tier, 5,700.7 MiB and 6.23 tok/s [M: `ASTRA_BUILD_LEDGER.json`, M15c].
- In one configuration that stayed inside dedicated memory, shared GPU memory did not grow above
  its 1,255 MiB baseline [M: `benchmarks/results/moe_cache_sweep_wddm.json`].
- The pagefile grew by 1,709 MiB during one 64K run and by 833 MiB during one 1M run
  [M: `benchmarks/results/backend_shootout.json`, `rows`].
- Identical batch runs differed by a factor of almost three (13.61, 4.64 and 12.66 tok/s) while
  the pagefile was in use [M: same file, `polystrata_swarm_11`].

### Root cause

Under the Windows display driver model, the desktop compositor and every other program share the
card with the engine, and the engine's own free-memory query does not account for them.
PolyStrata documents this for its engines: the free figure does not subtract what the desktop and
other programs hold, and in one case the budget stayed high while the desktop held 2.5 GB and
prompt reading fell to a third of its normal speed [U: `tools/polystrata/docs/AMD_HIP.md`].

When dedicated VRAM runs out on an NVIDIA card, the driver can place allocations in shared GPU
memory, which is system RAM, instead of failing. PolyStrata's documentation recommends setting
`CUDA - Sysmem Fallback Policy` to `Prefer No Sysmem Fallback` for the engine executable
[U: `tools/polystrata/docs/DETAILS.md`]. NVIDIA's own support article on this policy could not
be fetched (HTTP 403), so the driver versions usually quoted for it are not repeated here.

Shared GPU memory is taken from the same 16 GB that holds the model's experts. With 0.15 GB free,
any spill forces the operating system to page [I]. That is the pagefile thrash: the engine waits
on the disk for memory it believes is on the GPU [I].

Process-level counters do not reveal it reliably. PolyStrata notes that Performance Monitor's
per-process GPU memory counters did not separate fast from slow runs
[U: `tools/polystrata/docs/DETAILS.md`].

### Cure design

Module: `mipmoe/daemon/` (watchdog). As first read, the only watchdog was `mipmoe/watchdog.py`.

1. **Measure the real budget before loading.** Read the adapter-level dedicated and shared usage
   and the process's video memory budget from Windows, and subtract what other programs hold.
   The usable budget is the smaller of the operating system's budget and total VRAM minus the
   desktop's share minus a margin. The current fixed rule is total minus 1,536 MiB, which gives
   4,608 MiB [M: `ASTRA_BUILD_LEDGER.json`, `host`]. PolyStrata uses the adapter counter minus
   its own use, with a 1,024 MiB margin [U: `tools/polystrata/docs/AMD_HIP.md`].
2. **Size from the budget.** Pass the budget to the backend as its VRAM reserve, and choose
   context and cache sizes that fit inside it.
3. **Record a shared-memory baseline** at start, before the model loads.
4. **Watch for growth.** On each tick, compare shared GPU memory with the baseline. Growth beyond
   a small threshold means the machine is over the cliff.
5. **Respond in steps.** First ask the backend to shrink its expert cache, where it supports
   that. Then shrink KV when the session is idle. Then restart with a smaller context. Stop the
   server only as a last resort, and say why.
6. **Guard RAM as well.** Refuse to start a configuration whose committed memory would exceed
   physical RAM minus a keep-free floor.
7. **Advise, do not change.** `mipmoe doctor` reports the sysmem fallback policy recommendation.
   MipMoE never changes a driver setting itself.
8. **Prefer designs that do not need the VRAM.** The host KV tier is the measured example: it
   removed about 8 GiB of spill (13,895.8 to 5,700.7 MiB, symptom above).
9. **Do not expect a keep-free setting to create RAM.** Asking PolyStrata to keep 4, 6 or 8 GiB
   of RAM free left its hot expert pool at 1,024 MiB every time, because only 4.0–4.6 GiB was
   free for 7.8 GiB of experts outside VRAM
   [M: `benchmarks/results/backend_shootout.json`, `polystrata_ramkeep`]. The guard in step 6 has
   to refuse or shrink; a floor alone does nothing [I].

### How it will be verified

- **Metric:** shared GPU memory above the idle baseline over a 30-minute run, which should be
  zero growth as in the measured precedent above; and the spread of decode speed across the run.
- **Unit tests:** with injected metrics, a shared-memory rise triggers each response step in
  order and only once per cause. The existing tests cover the VRAM cap, the thermal cap and the
  idle shrink [R: `tests/test_mipmoe_watchdog.py`].
- **Live test:** start a second program that takes VRAM during a run, and confirm the watchdog
  acts before shared memory grows. Results go to `benchmarks/results/`.

### Status

Design — implementation status filled in at release.

As first read: a guard that stops the server when total VRAM use or temperature exceeds a cap,
and requests a KV shrink after an idle period (`WatchdogGuard.tick` in `mipmoe/watchdog.py`). It
read `nvidia-smi`, which reports the whole card and not shared memory or per-program use
(`read_gpu_metrics` in the same file).

Appeared later: a `mipmoe/daemon/` package (`probes.py`, `policy.py`, `governor.py`,
`supervisor.py`, `actions.py`, `sampling.py`) and `tests/test_daemon.py`, and an edited
`mipmoe/watchdog.py`. Not reviewed, tests not run.

Gaps to re-check at release: whether the probes read shared GPU memory and other programs' use
(steps 1, 3 and 4), the response ladder (step 5), the RAM guard (step 6), and a live soak result.

---

## 5. Concurrency collapse under multi-agent load

### Symptom

Several agents share one local server. Either they queue and each waits for all the others, or
the server is told to run them in parallel and the total throughput goes down.

Measured on the target machine:

- **Independent slots.** A llama.cpp server with four slots at 128K gave 3.34 tok/s in total
  against 7.54 for one stream [M: `benchmarks/results/swarm_aggregate_128k.json`]. Four slots at
  1M gave 1.51 tok/s in total [M: `benchmarks/results/swarm_aggregate_1m_tier.json`].
- **Queueing.** On an engine build with no parallel option, four concurrent requests queued in
  one conversation: 8.31 tok/s in total against 8.6 for one stream
  [M: `benchmarks/results/backend_shootout.json`, `mantissa_swarm`].
- **Through MipMoE's own gateway.** The same four requests sent to the gateway's Ollama route
  took 80.12 s and totalled 1.25 tok/s. The engine decoded each at 1.5–2.8 tok/s with 10.4–17.3%
  expert-cache hits. The run's notes also record that the route forwarded only the model,
  messages and stream fields, so the client's 32-token cap never reached the engine
  [M: same file, `protocol_hub_swarm`]. The artifact does not establish why decode was slower
  than in the direct run. The gateway code has been rewritten since, and the run has not been
  repeated.

Ollama itself was not benchmarked here. Ollama ships a llama.cpp server beside its own binary
(`docs/REA_SYNTHESIS.md`, section 12), so the first bullet describes the same kind of engine,
with MipMoE's settings and not Ollama's [I].

### Root cause

- **Queueing by default.** `OLLAMA_NUM_PARALLEL` defaults to 1 on non-MLX backends, up to 512
  requests wait in a queue, and beyond that the server answers 503 [U: docs.ollama.com/faq].
- **Parallelism multiplies memory.** Raising it multiplies the allocated context by the number of
  parallel requests [U: docs.ollama.com/faq]. On a 6 GB card that memory comes out of the expert
  cache. This is measured for one engine: each batch slot beyond four cut PolyStrata's expert
  cache, from 895 MiB at four slots to 639 at five and 383 at six, and its hit rate from about
  63% to 52.3% and 38.1% [M: `benchmarks/results/backend_shootout.json`, `polystrata_optimum`].
- **Independent slots do not share work on a sparse model.** Each conversation routes to
  different experts, so the cache serves each of them worse [I]. PolyStrata says the same of its
  own batching on cards where experts mostly run on the CPU: the gain is latency rather than
  throughput [U: `tools/polystrata/docs/BATCHING.md`].
- **Model churn.** Agents that ask for different model names can force unloads and reloads
  [I, from the documented `OLLAMA_MAX_LOADED_MODELS` limit].

One design did raise the total here, though not reliably. PolyStrata's batch slots decode one
token of each conversation in a single window, so shared weights are read once
[U: `tools/polystrata/docs/BATCHING.md`].

- In its best sitting, four slots at 1M configured gave 18.0 tok/s in total against 7.79 for one
  stream. Repeats of the same setup in that sitting gave between 16.14 and 18.35. Five slots gave
  17.43 and six gave 16.29 [M: `benchmarks/results/backend_shootout.json`, `polystrata_tuning`,
  `polystrata_optimum`].
- Later sittings of the same four-slot setup, with less RAM available to the engine, gave totals
  between 8.27 and 17.26 tok/s. In one of those rows the total (10.93) was below the
  single-stream figure taken beside it (11.57) [M: same file, `polystrata_kvtype`,
  `polystrata_kvtype_paired`, `polystrata_ramkeep`].
- At 128K, three samples of the four-slot setup gave 15.7, 7.7 and 9.5 tok/s
  [M: same file, `polystrata_128k`].
- Eleven slots, the most that would start at 1M, gave 13.61, 4.64 and 12.66 tok/s on three warm
  samples, with the pagefile in use and no expert cache left in VRAM
  [M: same file, `polystrata_swarm_11`].

So the gain is real in the best case and the spread between samples is as large as the gain [I].

### Cure design

Module: `mipmoe/swarm/` (scheduler). As first read, the only scheduler was the single file
`mipmoe/swarm.py`.

1. **The slot count is measured, not requested.** The scheduler takes its slot count from the
   shootout artifact for the active backend. Clients cannot raise it.
2. **Route swarms to a batch-slot backend.** Single requests go to the fastest single-stream
   backend; concurrent work goes to the backend whose batching is measured to help.
3. **One loaded model.** Every client-facing model name maps to the same loaded model, so no
   agent causes a reload. The gateway already maps `claude-*` names this way (`resolve_model` in
   `mipmoe/server/app.py`).
4. **Admission queue with fairness.** Round-robin across agents, shortest prompt first within an
   agent, and a maximum wait after which a request is admitted regardless.
5. **Prefix-aware slot affinity.** Requests with the same canonical prefix go to the same slot
   (pain point 1), so a slot keeps its KV warm.
6. **Backpressure.** Beyond a bounded queue the gateway answers 429 or 503 with a retry interval,
   rather than accepting work it cannot start.
7. **Separate accounting.** Report per-slot speed, total speed and queue wait as three series.
   A total that rises while each agent slows down must be visible as such.

### How it will be verified

- **Metrics:** total tok/s, per-request tok/s and 95th-percentile queue wait with 1, 2, 4 and 8
  agents.
- **Pass condition:** with four agents the total is not below the single-stream speed. The
  references are 18.0 against 7.79 in the best sitting (met), 10.93 against 11.57 in one later
  sitting (not met), and 3.34 against 7.54 for independent slots (not met) [M: artifacts above].
  Because one setup has given totals from 8.27 to 18.35, the condition must be judged on at
  least three samples, and the spread must be reported with the result.
- **Unit tests:** the slot limit is never exceeded (as first read, a test in
  `tests/test_mipmoe_swarm.py` covered this); admission order; maximum wait; backpressure
  response.
- **Workload:** the measured runs used 4, 16 or 32 short prompts with a 32-token output cap. The
  verification run must use agent-shaped requests with long shared prefixes and tool calls,
  because the short workload says little about agents.
- **Gateway overhead:** repeat the four-request run through the gateway and directly, and
  require the two totals to agree within the measured spread. The one existing comparison is
  1.25 against 8.31 tok/s (symptom above).

### Status

Design — implementation status filled in at release.

As first read: a fan-out with a concurrency limit and honest total-throughput accounting
(`SwarmScheduler` in the former `mipmoe/swarm.py`), exposed through the MCP server
(`mipmoe/mcp_server.py`). It limited concurrent HTTP requests; it did not admit, order or route.
The `serve` command started the backend with a single slot (`-np 1` in `mipmoe/cli.py`).

Appeared later: a `mipmoe/swarm/` package (`ContinuousScheduler` in `scheduler.py`, and
`roles.py`) and `tests/test_swarm_scheduler.py`. Not reviewed, tests not run.

Gaps to re-check at release: steps 1, 2, 4, 5 and 6; the gateway-overhead comparison; and a
multi-sample result on an agent-shaped workload.

---

## 6. Cold-start latency

### Symptom

The first request after a start, or after an idle period, takes far longer than the rest.

Measured on the target machine: loading a server configured for 1M tokens took 22.0 s, and the
first token of a short prompt arrived after 18.32 s
[M: `benchmarks/results/root_cause_profile.json`]. The ledger records first-token times of
16–27 s across context sizes for a short prompt [M: `ASTRA_BUILD_LEDGER.json`,
P0_root_cause_profile]. A cold 4,742-token prompt took 114.3 s to read
[M: `benchmarks/results/persistent_prefix_latest.json`]. One backend configuration did not become
ready within 900 s [M: `benchmarks/results/swarm_aggregate_1m_mantissa_parallel.json`]. Backend
load times in the shootout ran from 25.7 to 47.6 s
[M: `benchmarks/results/backend_shootout.json`, `rows`, `mantissa`, `mantissa_1m`,
`protocol_hub_swarm`].

### Root cause

- **Idle unload.** Ollama keeps a model in memory for 5 minutes by default and then unloads it
  [U: docs.ollama.com/faq]. An agent that pauses longer than that pays the load again.
- **Loading under memory pressure.** The model file is 11.061 GiB
  [M: `benchmarks/results/p1_binary_re_audit.json`] and free RAM under load is about 0.15 GB
  [M: `benchmarks/results/llama_128k_sustained.json`], so the file cannot stay in the operating
  system's cache and is read from disk again [I].
- **First-use GPU work.** Engines load CUDA kernels on first use and capture each decode window's
  graph the first time its size occurs [U: `tools/mantissa/docs/SETTINGS.md`]. llama.cpp performs
  a warm-up run at start by default [U: `tools/llama_src/tools/server/README.md`, `--warmup`].
- **The agent's own prefix.** An agent's system prompt and tool list run to thousands of tokens
  and must be read before the first answer. At the measured 41.47 tok/s that alone is minutes
  [I, from the artifact above].

### Cure design

Modules: `mipmoe/daemon/` (lifecycle) and `mipmoe/server/` (gateway).

1. **Stay warm.** The daemon keeps one model loaded. Idleness triggers a KV shrink, not an
   unload. Unloading is an explicit user action.
2. **Warm at start, not at first request.** Load the model and run the warm-up as soon as the
   daemon starts, and report phases (`loading`, `warming`, `ready`) on the health endpoint.
3. **Persist the prefix.** After the first time a client's canonical tools-and-system prefix has
   been read, save that slot's KV to disk keyed by the prefix hash, and restore it at the next
   start. llama.cpp provides slot save and restore for this
   [U: `tools/llama_src/tools/server/README.md`, `--slot-save-path`,
   `POST /slots/{id_slot}?action=save` and `restore`]. This is what produced the 114.3 s to
   5.95 s result above.
4. **Keep prefixes stable** so that a saved slot stays valid (pain point 1).
5. **Tell clients to wait.** Connectors set each client's timeouts long enough for a cold read.
   As first read, the OpenCode connector set a 600,000 ms header timeout (`_connect_opencode` in
   the former `mipmoe/connectors.py`).
6. **Do not pre-load what will not be used.** With almost no free RAM, speculative pre-reading
   of the model file would evict something else [I].

### How it will be verified

- **Metrics:** time from process start to `ready`; time to first token for the first request
  after a restart, with and without a restored prefix; time to first token after a 10-minute
  idle period.
- **Reference:** 114.3 s cold against 5.95 s with reuse
  [M: `benchmarks/results/persistent_prefix_latest.json`]. The verification must reproduce that
  across a full server restart, which the existing artifact does not show.
- **Unit tests:** the daemon issues save after first read and restore at start, against a mock
  backend; the health endpoint reports phases in order.
- **Negative test:** a changed prefix must not restore a stale slot.

### Status

Design — implementation status filled in at release.

As first read: an idle hook that requests a KV shrink instead of an unload
(`WatchdogGuard._shrink` in `mipmoe/watchdog.py`), and a benchmark that exercised slot
persistence once [M: `benchmarks/results/persistent_prefix_latest.json`]. There was no daemon, no
automatic save or restore, and no phased health report.

Appeared later: `mipmoe/daemon/` (see pain point 4) and `mipmoe/context_pager/slots.py`
(`save_slot`, `restore_slot`, `slot_filename`). Not reviewed, tests not run.

Gaps to re-check at release: steps 1 to 3 wired end to end, and a first-token time measured
across a full server restart.

---

## 7. Silent repetition and thinking loops on heavily quantised models

### Symptom

Illustrative, not measured: the model repeats a line, a paragraph or an identical tool call until
it runs out of tokens. Or it opens a reasoning block and never closes it. Because reasoning is
often hidden from the client, the user sees nothing at all until the request times out.

This repository has no measurement of loop frequency on a real model. Its one loop benchmark is
synthetic [M: `benchmarks/results/entropy_loop_latest.json`]. One related observation is real:
turning thinking off changed correctness on a retrieval check for one backend, which failed with
thinking off and passed with the default
[M: `benchmarks/results/backend_shootout.json`, `mantissa`, `mantissa_thinking`]. So simply
disabling reasoning is not a safe cure.

### Root cause

- **Quantisation.** At 1–2 bits per weight the output distribution is noisier, which is expected
  to make repetition more likely to become self-sustaining [I]. No source or measurement was
  found for the size of this effect.
- **Defaults that do not stop it.** In llama.cpp the reasoning budget is unrestricted by default
  (`--reasoning-budget -1`), the DRY repetition sampler is disabled by default
  (`dry_multiplier 0.0`), and the plain repetition penalty defaults to 1.1
  [U: `tools/llama_src/tools/server/README.md`].
- **Hidden reasoning.** With reasoning moved to a separate field, a loop inside it produces no
  visible content [I, from the `--reasoning-format` behaviour documented in the same file].
- **No one is watching the stream.** Neither the server nor most clients check whether new
  output is new [I].

### Cure design

Modules: `mipmoe/proxy_middleware/` (stream detector) and `mipmoe/daemon/` (watchdog policy).

1. **Repetition detector.** Keep a window of recent output tokens. Flag a loop when a span of at
   least L tokens has repeated R times in a row. Use a suffix structure so the check is cheap per
   token; one exists already [R: `mipmoe/context_pager/edit_verify.py`, `SuffixDrafter`]. L
   and R are tuned on a corpus, because code and tables repeat legitimately.
2. **Tool-call detector.** Flag the same tool name with the same canonical arguments three times
   in a row with no change in tool results between them.
3. **Reasoning budget.** Send a per-workload reasoning budget to the backend, and enforce a cap
   in the gateway as well. While reasoning is hidden, send keep-alive events so the client does
   not time out and can show that the model is still thinking.
4. **Respond in steps.** First, stop the generation at the last non-repeating boundary and keep
   what was good. Second, retry once with the repetition sampler enabled and a short note saying
   what went wrong. Third, if it loops again, return a normal protocol response that ends with a
   clear reason, not a silent timeout.
5. **Never drop reasoning globally** as a shortcut, given the measurement above.
6. **Count** interventions and the tokens generated after loop onset.

### How it will be verified

- **Metrics:** interventions per 1,000 requests; tokens wasted after loop onset; false positives
  on legitimately repetitive output.
- **Unit tests:** synthetic streams with planted loops of several lengths are caught within a
  bounded number of tokens; a corpus of legitimate repetition (tables, generated code, lists) is
  not flagged.
- **Real-model test:** record a set of long generations from the actual quantised model and
  label the loops by hand. This gives the baseline rate that does not exist today and the corpus
  for tuning L and R.

### Status

Design — implementation status filled in at release.

As first read: an entropy-based gate with a synthetic benchmark only
[R: `engine/looping/entropy_gate.py`; M: `benchmarks/results/entropy_loop_latest.json`]. Nothing
in the gateway inspected the output stream for repetition.

Appeared later: `mipmoe/daemon/sampling.py`, which a text search shows mentions repetition. Not
reviewed, tests not run.

Gaps to re-check at release: the stream detector, the tool-call detector, the stepped response,
and the real-model baseline, which does not exist.

---

## 8. Mismatched client protocols and defaults

### Symptom

A client is pointed at a local server and fails in a way that looks like a model problem.

- Codex CLI gets a not-found error from a server that only offers chat completions.
- Hermes Agent refuses to start.
- OpenClaw silently works with a quarter of the context the user configured.
- Claude Code cannot talk to an OpenAI-style endpoint.
- A client using Ollama's API gets a 4,096-token window.

Those five are the failures the upstream documents below predict; none was reproduced here
(illustrative, not measured). One mismatch was measured in MipMoE's own gateway: its Ollama route
forwarded only the model, messages and stream fields, so a client's 32-token output cap did not
reach the engine, and the reply carried no token count
[M: `benchmarks/results/backend_shootout.json`, `protocol_hub_swarm`]. That gateway code has been
rewritten since.

### Root cause

Each client has its own wire protocol and its own assumptions.

| Client | What it requires | Source |
|---|---|---|
| Codex CLI | The Responses API. `wire_api` accepts only the value `responses`, which is also the default. Custom providers are declared under `model_providers` with `base_url` and `env_key`. `--profile name` overlays `~/.codex/name.config.toml`. The stream idle timeout defaults to 300,000 ms. | [U: learn.chatgpt.com/docs/config-file/config-reference and config-advanced, reached by redirect from developers.openai.com/codex] |
| Hermes Agent | A context window of at least 64,000 tokens for agent use with tools; smaller windows are rejected at startup. Configured in `~/.hermes/config.yaml` under `model:` with `provider: custom`, `base_url`, and `context_length` when detection is wrong. | [U: hermesagent.com/docs/integrations/providers] |
| OpenClaw | Local discovery normally limits `contextTokens` to 32,768. `options.num_ctx` is taken from `params.num_ctx`, then from `contextTokens`. On the OpenAI-compatible `/v1` path the field is ignored and does not set the server's context size. | [U: docs.openclaw.ai/providers/ollama/advanced] |
| Claude Code | The Anthropic Messages format at `ANTHROPIC_BASE_URL`: `/v1/messages`, with `/v1/messages/count_tokens` optional. Inference requests post to `/v1/messages?beta=true`. The `anthropic-version` and `anthropic-beta` headers must be forwarded. | [U: code.claude.com/docs/en/llm-gateway-protocol] |
| Ollama API clients | A default context window of 4,096 tokens unless `num_ctx` or `OLLAMA_CONTEXT_LENGTH` is set. | [U: docs.ollama.com/faq] |

Two caveats belong here.

First, Anthropic's documentation says that routing Claude Code to non-Claude models through a
gateway is not supported [U: code.claude.com/docs/en/llm-gateway]. Connecting Claude Code to a
local model is therefore an unsupported configuration, and users should be told so.

Second, a 64,000-token floor is expensive on this machine. Reading 64,000 cold tokens at the
measured 41.47 tok/s would take about 26 minutes [I, from
`benchmarks/results/persistent_prefix_latest.json`]. The floor is a declared window, not a
prompt size, but it shows why pain points 1 and 6 have to be solved for these clients to be
usable.

### Cure design

Modules: `mipmoe/server/` (gateway) and `mipmoe/connectors/`.

1. **One port, every protocol.** The gateway serves OpenAI chat completions, the OpenAI Responses
   API, Anthropic Messages with token counting, and the Ollama API, all backed by one model.
   Responses and Messages are translated to and from the backend's chat format, including
   streaming event sequences and tool calls. Every route forwards the client's generation
   options (output cap, temperature, stop strings) in the backend's own names, and returns token
   counts in the client's own fields.
2. **Tell the truth about context.** The model listing and the Ollama `show` response report the
   backend's real context window, so clients that detect it get the right number.
3. **One connector per client, writing that client's documented shape.**
   - Codex: a `model_providers` entry with `base_url` and `env_key`, in a separate profile file
     so the user's main configuration is untouched.
   - Hermes: the `model:` block in `config.yaml`, `provider: custom`, with `context_length` of at
     least 64,000.
   - OpenClaw: `contextTokens` and `params.num_ctx` of at least 64,000, using the native Ollama
     route where the value is honoured.
   - Claude Code: `ANTHROPIC_BASE_URL` and model aliases in `settings.json`, plus
     `CLAUDE_CODE_ATTRIBUTION_HEADER=0` (pain point 1).
4. **Safe writes.** Every connector copies the existing file to a timestamped backup, merges
   rather than replaces, removes only its own keys on disconnect, and can restore the backup byte
   for byte.
5. **Probe after connecting.** Send the client's own first-request shape to the gateway and check
   for success and a declared context at or above the client's floor. Report failure in plain
   words.
6. **Floors in one place.** A table of per-client minimums lives in the connector module, each
   with the URL it came from, so that a changed upstream default is a one-line fix.

### How it will be verified

- **Contract tests per protocol:** recorded request fixtures for each client; assert status, the
  response shape and the streaming event order. As first read, tests for the chat and Messages
  shapes were in `tests/test_mipmoe_server.py`.
- **Option pass-through test:** a request with an output cap on each route reaches the backend
  with that cap. This is the defect measured above.
- **Connector tests:** for each client, connect on a temporary home directory and assert the
  written file matches the client's documented shape; disconnect; restore; compare bytes. As
  first read, backup and restore tests were in `tests/test_mipmoe_connectors.py`.
- **Floor tests:** the written context value is never below the client's floor.
- **Live smoke test:** each real client completes one tool-using turn through the gateway. This
  is a manual step and must be recorded as done or not done.

### Status

Design — implementation status filled in at release.

As first read:

- Gateway routes for chat completions, Anthropic Messages and the Ollama API, with Messages
  translated in both directions (`anthropic_to_openai`, `openai_to_anthropic` in
  `mipmoe/server/app.py`). There was no Responses route.
- Connectors with backup, merge, disconnect and restore for OpenCode, Claude Code, Antigravity,
  a generic OpenAI-compatible template, Hermes and OpenClaw, in the former single file
  `mipmoe/connectors.py`.
- Four defects in that file. There was no Codex connector. The Hermes connector wrote JSON to
  `~/.hermes/config` with `provider: "openai-compatible"` under a `mipmoe` key, where Hermes
  documents `~/.hermes/config.yaml`, a `model:` block and `provider: custom`, so it did not
  configure Hermes [I]. The OpenClaw connector wrote `context_length`, where OpenClaw documents
  `contextTokens` and `params.num_ctx`. The Claude Code connector did not set
  `CLAUDE_CODE_ATTRIBUTION_HEADER`. No connector probed the gateway after writing.

Appeared later:

- Routes `/v1/responses`, `/v1/messages/count_tokens`, `/v1/models`, `/api/show` and `/api/ps` in
  `mipmoe/server/app.py`, with Responses translation in
  `mipmoe/proxy_middleware/responses_api.py`, and test files `tests/test_gateway_v2.py` and
  `tests/test_mipmoe_protocol_hub.py`.
- A `mipmoe/connectors/` package (`core.py`, `apps.py`, `textedit.py`). A text search at about
  16:00 found a Codex entry, a Hermes `config.yaml` target, and `contextTokens` with
  `params.num_ctx` for OpenClaw in `apps.py`. The same search found no
  `CLAUDE_CODE_ATTRIBUTION_HEADER` anywhere under `mipmoe/`.

None of the later code was reviewed, no test was run, and no real client has been run against the
gateway.

Gaps to re-check at release: that each connector writes its client's documented shape (the four
defects above); option pass-through on the Ollama route (the measured defect); the post-connect
probe; and the live smoke test for each client.

---

## Summary

Every status is "Design — implementation status filled in at release". The last column says what
the release pass has to settle first.

| # | Pain point | Strongest evidence | Module | First thing to settle at release |
|---|---|---|---|---|
| 1 | Prefix-cache busts | 114.3 s vs 5.95 s prompt evaluation, measured | `mipmoe/proxy_middleware/` | live reuse ratio with the stabiliser on; the Claude Code attribution setting |
| 2 | Broken tool calls and patches | none measured | `mipmoe/proxy_middleware/` | the baseline error rate on the real model |
| 3 | Context stuffing | 13,055 vs 5,953 MiB private memory at 1M, measured | `mipmoe/context_pager/` | paging in the gateway's request path; the A/B result |
| 4 | Windows shared-memory cliff | 13,895.8 vs 5,700.7 MiB shared GPU memory, measured | `mipmoe/daemon/` | whether the probes see shared GPU memory; a live soak |
| 5 | Concurrency collapse | 3.34 vs 7.54 tok/s (collapse); 18.0 vs 7.79 in the best sitting, 8.27 to 18.35 across sittings (cure), measured | `mipmoe/swarm/` | three or more samples on an agent-shaped workload |
| 6 | Cold start | 22.0 s load, 18.32 s first token, measured | `mipmoe/daemon/`, `mipmoe/server/` | first-token time across a full restart |
| 7 | Loops on low-bit models | none on a real model | `mipmoe/proxy_middleware/`, `mipmoe/daemon/` | the baseline loop rate on the real model |
| 8 | Protocol mismatches | upstream documentation; one measured gateway defect | `mipmoe/server/`, `mipmoe/connectors/` | each connector's written shape; a live turn per client |

Two of the eight have no measurement of the problem itself (2 and 7). For those, the first
verification step is to measure the baseline, and the cure should not be called effective before
that exists.

## Sources

Upstream pages fetched on 2026-12-21: docs.ollama.com/faq;
hermesagent.com/docs/integrations/providers; docs.openclaw.ai/providers/ollama/advanced;
learn.chatgpt.com/docs/config-file/config-reference and config-advanced;
code.claude.com/docs/en/llm-gateway and llm-gateway-protocol;
docs.vllm.ai/en/latest/features/automatic_prefix_caching/;
github.com/ggml-org/llama.cpp/issues/24055.

Local upstream documentation: `tools/llama_src/tools/server/README.md`,
`tools/llama_src/docs/function-calling.md`, `tools/polystrata/docs/DETAILS.md`,
`tools/polystrata/docs/AMD_HIP.md`, `tools/polystrata/docs/BATCHING.md`,
`tools/mantissa/docs/SETTINGS.md`.

Not obtained: NVIDIA's support article on the system memory fallback policy (HTTP 403);
`HERMES_API_TIMEOUT` (not found on the page read); any upstream issue that names tool ordering
or reasoning removal as a cause of cache misses; OpenClaw's full configuration schema.
