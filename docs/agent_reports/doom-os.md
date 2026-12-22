# doom-os report

Scope: governance, workflows, vault + job pipeline, tokenomics, registry uncensored/adapters, connector round trips.
Everything is CPU-only; no GPU, no model load, no weight download. Tests use fakes/mocks.

## Status

| # | Item | Status | Tests |
|---|------|--------|-------|
| 1 | `mipmoe/governance/` | DONE | 42 (`tests/test_governance.py`) |
| 2 | `mipmoe/workflows/` (router, checkpoint loop, shield, grading, versioned skills) | DONE | 21 (`tests/test_workflows.py`) |
| 3 | `mipmoe/vault/` + `mipmoe/mcp_tools/jobs/` | DONE | 12 + 23 (`test_vault.py`, `test_jobs.py`) |
| 4 | `mipmoe/tokenomics/` | DONE | 12 (`tests/test_tokenomics.py`) |
| 5 | registry uncensored + LoRA adapter mechanism, loopback | PARTIAL | 24 (`tests/test_workflows_adapters.py`) |
| 6 | connectors round trips | DONE (verified, no connector code changes needed) | 65 (`tests/test_connectors_roundtrip.py`) |

199 new tests pass in 27.6 s. Neighbouring suites (server, gateway, proxy middleware, ui, registry, connectors v2/legacy): 562 passed, 1 skipped.

## What exists

### 1. Governance
- `policy.py`: `Manifest` (agent_id, delegating_user_id, task, allow, deny, tool_actions). Deny wins; anything not allowed is denied, including unknown actions. High-risk actions (`delete_weights`, `submit_external`, `spend`) cannot be put on an allow list at all.
- `provenance.py`: JSONL, SHA-256 chain (`prev`/`hash`/`seq`) plus a `<log>.head` anchor. `verify_chain()` catches edited, deleted (first, middle, tail), inserted and reordered lines. Tamper-evident, not tamper-proof: someone who rewrites the log and the anchor together defeats it. Prompt bodies are hashed (`body_sha256`, `body_bytes`), never stored unless `MIPMOE_GOVERNANCE_VERBOSE=1`.
- `middleware.py`: pure ASGI middleware mounted in `server/app.py` (two additive lines). Covers `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat`, `/api/generate`, model listings; any other `/v1/*` or `/api/*` path is default-denied. Identity headers `X-MipMoE-Agent-Id`, `X-MipMoE-User-Id`; `X-MipMoE-Action` can only declare extra actions that must also pass; declared tools in the body are classified (send/submit/post -> `submit_external`, buy/pay -> `spend`, delete/remove -> `delete_weights`). Non-loopback peers get 403 even if someone binds `0.0.0.0`.
- `enforce.py`: `enforce(agent_id, action, tool=..., body=...)` and `guard_mcp_call(tool, arguments)` for the MCP server (unlisted MCP tools = unknown action = denied). Mode `MIPMOE_GOVERNANCE` = `off|audit|enforce|auto` (default `auto`: anonymous traffic passes through unlogged when no manifests exist; a request naming an agent is always enforced). State dir `MIPMOE_GOVERNANCE_DIR` (default `$MIPMOE_WORK_DIR/governance`).
- `certification.py`: score = passed/total from a pytest junit XML (skips excluded), level bronze/silver/gold at 0.80/0.90/0.95, fewer than 3 tests = uncertified, evidence hash recorded.

### 2. Workflows
- `neuro_router.py`: continuous score (0.25 length, 0.25 multi-file, 0.20 ambiguity, 0.15 tool count, 0.15 caller-supplied low-confidence) -> `fast | deep | swarm | chief_of_staff`. Hybrid is opt-in and always `requires_approval`; `dispatch()` refuses it without approval. Weights/thresholds are heuristics, not tuned on benchmarks.
- `checkpoint.py`: atomic JSON checkpoint after every turn, resume without re-running finished turns (torn checkpoint = start over), compaction past a token threshold that keeps system + first user + tail and never orphans a tool result.
- `shield.py`: reuses `proxy_middleware` (prefix stabilizer: sorted tool defs, think-invariant; repair shield for tool-call JSON). Unrepairable calls are dropped and noted, never executed.
- `grading.py`: verifiers over recorded outcomes (exit code, notes, final answer); `export_passing()` writes de-duplicated, think-stripped, secret-scrubbed JSONL of passing trajectories only.
- `skill_versions.py`: SKILL.md versions (`versions/vN.md`, `version.json`) with a stored regression suite; an update that fails a stored case raises `RegressionError` and nothing is written.
- `adapters.py`: see item 5.

### 3. Vault + jobs
- `vault/`: SQLite store, in-memory BM25, symbol index (reuses `context_pager.symbols`), optional vector leg through an `Embedder` protocol (`HashingEmbedder` is lexical, test/offline only), reciprocal-rank fusion. Ingests .md/.txt/.tex/.rst/code; .pdf only if `pypdf` is already installed (it is on this host). Facts get stable ids (`f-<sha256[:12]>` of normalised text). Zero network: test patches `socket` and `getaddrinfo` and runs a full ingest + search; a second test asserts no network module is imported by the package.
- `mcp_tools/jobs/`: JD match (weighted term coverage against vault facts, cites fact ids), SQLite tracker, LaTeX CV where every bullet cites fact ids (written as `% facts:` comments) and is rejected when a number, name or content word is absent from the cited facts or the id does not exist; one-page heuristic (no TeX engine is run). `gate.py` is the only place `.submit(` is called: raises `ApprovalRequired` unless a human approval record exists for that job and that exact CV hash; approval is spent on use; editing the CV voids it; `approval_required` cannot be switched off; an `agent_id` can never pass. The only built-in submitter is a dry run that writes an outbox file. An AST test proves no other module calls `.submit(`. `tools.py` exposes agent tool specs (`vault_search`, `job_match`, `job_suggest_bullets`) and deliberately no approve/submit tool.
- Limit: an in-process caller can still call `record_approval` directly. The guard against agents is governance (agents cannot hold `submit_external`) and the absence of an approve tool, not process isolation.

### 4. Tokenomics
- `GET /metrics/tokenomics` (full JSON, schema `mipmoe.tokenomics.v1`) and `GET /metrics/tokenomics/host` (host readings only), mounted in `server/app.py`.
- A middleware times real gateway responses and reads the usage fields the backend returned (OpenAI, Anthropic, Ollama; JSON, SSE or NDJSON). `single_stream_tok_s` counts only requests with no overlap and is end-to-end (includes prompt processing, so it understates decode); `swarm_aggregate_tok_s` is overlapping requests only; `ttft_s` is gateway-observed, streaming only. All are `null` until there is data.
- Prefix-cache hit % comes from the existing `proxy_middleware` counters (upstream-reported only). VRAM/temp from `nvidia-smi`; shared-GPU spill from the `typeperf` "GPU Adapter Memory(*)\Shared Usage" counter (Windows only, `null` elsewhere or on failure); RAM and pagefile from psutil.
- `active_bytes_per_token` is an estimate (local variant file bytes x active/total params parsed from the model name), labelled as such.
- `estimated_cloud_savings` uses a placeholder price table (`MIPMOE_PRICE_TABLE` to override) and carries an "ESTIMATE ONLY" label. It is not measured savings.
- Not exercised live: the `typeperf` spill parser is tested against a synthetic CSV, not against a real GPU counter read on this host.

### 5. Registry, adapters, loopback
- New top-level keys `uncensored` and `adapters` in `registry/models.json`; the `models` array is untouched (`tests/test_registry.py` pins its id set). Every size and sha256 (HF LFS oid) was copied from the Hugging Face API responses fetched on 2026-12-21 by a script, not typed.
  - Verified: `huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF` (variants UD-IQ2_XXS, UD-IQ1_M, UD-Q3_K_XL; UD-IQ2_XXS has the same file names and total size as the local stock quant), `huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF` (Q2_K), `mradermacher/Huihui-Qwen3-Coder-30B-A3B-Instruct-abliterated-GGUF` (Q2_K), `mradermacher/Huihui-Qwen3.5-35B-A3B-abliterated-GGUF` (Q2_K).
  - Unverified placeholder: Gemma4-26B-A4B abliterated (no repo, size or hash).
  - Entries use the registry's existing `verified: {status: "verified"|"unverified", ...}` object, not a bare `verified: false`.
- Adapter: `arcane-intelligence/Qwen4-35B-A3B-GSQ-RCO-abliteration-LoRA-GGUF` (IQ3_S and IQ3_XXS builds, 138 MB each). Per its README these are quant-specific and derived from the dequantized bytes of the named GSQ-RCO quant; llama.cpp loads a mismatched one without an error. So both are recorded with `compatible_with_local_base: false`: **they do not apply to the local UD-IQ2_XXS model.** That is why item 5 is PARTIAL: the on/off mechanism is complete and tested against a fake llama-server, but there is no verified adapter for the local base quant, and I did not enable anything on a real server.
- `workflows/adapters.py` `AdapterManager`: `--lora <file> --lora-init-without-apply` launch args, enable/disable through `POST /lora-adapters` (scale 1.0/0.0, read back via `GET /lora-adapters`), state in `<work dir>/adapters/state.json`, sha256 check of the adapter file against the registry, base-file pattern check, loopback-only server URL. Source: llama.cpp `tools/server/README.md`.
- Loopback: `loopback_only()`, adapter manager URL check, gateway peer check, and a test that `serve-api` and `ui` default to `127.0.0.1`. The `--host` flag in `cli.py` can still be overridden by the user; the middleware peer check is what refuses remote peers in that case.

### 6. Connectors
The v2 connectors in `mipmoe/connectors/` already covered claude, codex, hermes, openclaw, opencode, antigravity, cursor, cline, roo, pi, ollama, openai, anthropic with timestamped `.bak` and restore, so I changed no connector code. `tests/test_connectors_roundtrip.py` adds, on a temp HOME: connect -> restore byte-exact for every file mode and every legacy id, absent config -> connect -> disconnect leaves nothing, second connect is idempotent with no second backup, the real home's config files are unchanged, and per-app checks:
- Codex: `wire_api = "responses"`, `base_url = http://127.0.0.1:8081/v1` (Codex requests `<base_url>/responses` = `/v1/responses`); probe hits `/v1/responses`. The provider is in `~/.codex/config.toml`; the profile is a separate `mipmoe.config.toml` (Codex >= 0.134 no longer reads `[profiles.*]` in config.toml, per `apps.py`).
- Hermes: `request_timeout_seconds: 1800` and context_length >= 64K are written to `config.yaml`. `HERMES_API_TIMEOUT=1800` is NOT written: it is an env/`.env` value and the connector never opens `.env`; it is shown as a next step.
- OpenClaw: primary plus Ollama-protocol fallback, every model `contextWindow >= 64000`. Note `apps.py` records that OpenClaw documents no 64K rule; it is used as a floor.
- Claude Code: default mode is the stdio MCP registration (Inverted MCP), no credential files touched; `base-url` (local proxy) is opt-in, `subscription_safe: False`, placeholder token only.
- Cursor/Cline/Roo/Ollama: guided copy-paste or MCP file; nothing binds beyond 127.0.0.1.
- Not done: no live launch of any of these apps; probes in tests use injected HTTP clients.

## Wiring for the lead

cli.py (doom-engine owns it), inside `build_parser()` after `sub = parser.add_subparsers(...)`:
```python
from mipmoe.governance.cli import register as register_governance
from mipmoe.vault.cli import register as register_vault
from mipmoe.mcp_tools.jobs.cli import register as register_jobs
from mipmoe.workflows.cli import register as register_workflow
for register in (register_governance, register_vault, register_jobs, register_workflow):
    register(sub)
```
Commands: `governance policy-add|verify-log|certify`, `vault ingest|search|facts|stats`, `jobs add|match|cv|approve|submit|list` (submit is dry-run only), `workflow route|export|adapter list|enable|disable|launch-args`.

mcp_server.py (owner: another agent), at the top of `McpServer._call_tool` after the name check:
```python
from mipmoe.governance import PolicyDenied, guard_mcp_call
try:
    guard_mcp_call(name, params.get("arguments"))
except PolicyDenied as exc:
    return _error_result(str(exc))
```
Agent identity for stdio comes from env `MIPMOE_AGENT_ID`.

## Open issues
- `ruff check mipmoe/connectors` reports 18 pre-existing findings (import order, `Callable` import, implicit string concatenation, naive `datetime.now()`), none in files I touched. My packages and tests are clean.
- Full-repo `pytest tests -x` (run with a doubled `-q`, so no summary line) reached 100% with no F or E marks at the time of the run; other agents were editing files concurrently, so re-run before release.
