# doom-fixer report (2026-12-21)

Files touched: `mipmoe/mcp_server.py`, `tests/test_mcp_v2.py`, `meta_harness/eval/run_eval.py`,
`meta_harness/domain_spec.md`, `meta_harness/pareto_frontier.py`, `meta_harness/branch_router.py`,
`meta_harness/pareto.json` (regenerated), `meta_harness/candidates/cand_0000_baseline/harness.py`;
new: `tests/test_mh_variants.py`, `tests/test_mh_eval_gates.py`, `tests/test_mh_branches.py`.
No model/GPU used, no git commit/push/stash, traces and held-out files untouched, `eval/validator.py` untouched.

## (a) MCP HTTP 401 ConnectionAbortedError: DONE
Reproduction (the test passed 5/5 on first try; the failure is a race): 200 POSTs with a 100-byte body and a wrong token
-> `body 100 fails 3 ConnectionAbortedError(10053, 'An established connection was aborted by the software in your host machine')`.
Root cause: `Handler._send` already sent `Connection: close` and `Content-Length`, but every early reply (401, 403, 404, 411, 413,
Origin reject) closed the socket with the request body still unread in the receive queue. Windows then sends RST, and the
client can lose the response. Fix at the shared path: `_send` now calls `_drain_request_body()` first (reads the declared
body once if no handler consumed it, capped at MAX_BODY_BYTES; handler `timeout = 30` so a stalled client can't pin a thread).
`do_POST` marks the body consumed after its own read. All callers (`_reject`, 405 GET/DELETE, 401, 404, 202, results) route through `_send`.
After the fix: bodies of 100 B / 100 kB / 2 MB x3 repro runs -> `fails 0` everywhere.
Regression test added: `test_http_rejection_drains_unread_body_so_client_sees_status` (300 x 401 + 200 kB 404).
```
test_http_bearer_token_and_bind_rules x5: 1 passed (x5)
python -m pytest tests/test_mcp_v2.py -q -> 53 passed
```

## (b) 8 swarm variants: DONE
`VARIANTS` in `cand_0000_baseline/harness.py`: 3 -> 8 distinct suffixes (plain, final-value-only, double-check, quote-evidence,
step-by-step, rule-out-distractors, re-read-question, not-found-else-value). `tests/test_mh_variants.py` (5 tests) mocks `_post` and
proves swarm_slots 1/4/8 send 1/4/8 distinct prompts, 12 slots caps at 8. `5 passed`.
Note: existing candidates carry their own `harness.py` copies and their recorded metrics used the old 3-variant cap
(swarm_slots 4/8 effectively ran 3 variants); only candidates copied from the baseline from now on get 8.

## (c) Eval v3 gate deadlock: DONE (cached mode implemented; live probe hook wired, not executed)
`eval/run_eval.py`: `--cached-gates` / `MIPMOE_MH_CACHED_GATES=1`, `--results-dir`, `--live-probe MODULE:FUNC`.
- needle_1m_recall <- `benchmarks/results/live_1m_verified.json` (`needle_test.recalled`) AND `measure_1m_kvtier_needle_check.json` (`recalled`), both must be true.
- ppl_delta_pct <- `benchmarks/results/ppl_kv_ab.json` (`delta_pct`, <= 3.0).
- Output per gate: value, pass, `status` (`verified_cached` | `verified_live` | `unverified`), `evidence[]` with path, mtime, sha256, `scope` note.
- Missing/unreadable/malformed artifact -> `status: unverified`, `pass: null` -> still blocks admission. Mock backend + cached -> unverified.
- Default (no flag) behaviour unchanged. Validator and held-out refusal unchanged (test asserts exit 2 / REFUSED).
Real cached verdict printed from the repo artifacts:
```
needle_1m_recall: value true, pass true, verified_cached; live_1m_verified.json mtime 2026-12-15T22:46:16+00:00 sha256 0b9d34ab...; measure_1m_kvtier_needle_check.json mtime 2026-12-20T04:05:53+00:00 sha256 41c62ed4...
ppl_delta_pct: value -0.169, pass true, limit 3.0; ppl_kv_ab.json mtime 2026-12-18T08:25:55+00:00 sha256 7e9f3826...
CLI, mock backend + --cached-gates: verifier=mock gate_mode=cached gate_pass=False needle status=unverified "cached gates apply only to a real backend (verifier=mock)"
```
Caveats (also in domain_spec.md): cached evidence is engine-level (q4_0 KV, one single-needle probe; PPL is q4_0-vs-f16 KV on a 35 KB corpus),
not each candidate's own run and not multi-needle recall (`phase1_1m_root_cause.json` has `multi_needle_recall_ge_90pct: false`).
A live probe should supersede it. Logged as dated entry "Change log: 2026-12-21" in `meta_harness/domain_spec.md`.
Not done: mh_loop's `eval_subprocess` is not changed; the loop inherits `MIPMOE_MH_CACHED_GATES=1` from the environment if you want it.
Tests: `tests/test_mh_eval_gates.py` 10 tests pass (cached pass, missing, failing values, malformed, mock refusal, probe wins/falls back, real repo artifacts).

## (d) Per-branch winners: DONE
`pareto_frontier.py` emits top-level `branches` (winner from the gated frontier, config inlined from candidate config.json, metrics copied,
`selection.order`, `scope`, `unverified_gates`). Orders: coding = pass rate > single-stream > context; research = pass rate > swarm aggregate > context;
chat = single-stream > pass rate > context. Regenerated `pareto.json` from the existing measured `metrics.json` files (no invented values):
```
coding_long_horizon   -> cand_0015_backend-mantissa  (pass 1.0, single 1.761, swarm 1.477)
research_1m_retrieval -> cand_0012_pager_budget_tokens-4096 (pass 1.0, single 1.618, swarm 1.603)
chat_fast_tools       -> cand_0015_backend-mantissa
```
Frontier list identical to the old file; the only other diff is cand_0019 now listed as dropped (old pareto.json predated it).
Honest limit: `tasks_search.jsonl` (3 tasks) isn't split by workload, so the branch winners rank measured metrics, they are not per-workload measurements;
needle/ppl gates are unverified for all of them (eval_version predates v3). `branch_router.route_request` now returns
`config_source: pareto.json:branches.<branch>`, `fallback_reason: None` for all three branches (checked live). Docstring updated.
Tests: `tests/test_mh_branches.py` 6 pass.

## Final verification
```
python -m pytest tests/test_mcp_v2.py tests/test_mh_variants.py tests/test_mh_eval_gates.py tests/test_mh_branches.py tests/test_meta_harness.py tests/test_mipmoe_meta_loop.py tests/test_agent_runtime.py -q
-> 148 passed in 27.86s
python -m ruff check meta_harness mipmoe/mcp_server.py tests/test_mcp_v2.py tests/test_mh_variants.py (+ my 2 new test files)
-> Found 64 errors (47 BLE001, 5 ISC004, 3 RUF100, 2 SIM115, 2 PLW1510, 1 each RUF010/UP037/FURB167/FURB192/S110)
```
Ruff is NOT clean: all 64 are pre-existing in meta_harness/*, mipmoe/mcp_server.py (4 ISC004, 2 BLE001) and mh_loop etc.; the count was 64 before
my new files and is 64 after (my new code adds none; my probe `except` carries a `# noqa: BLE001`). I did not mass-fix them (outside the task, touches immutable eval code).
I did not run the full `pytest tests` suite (other agents are editing other directories concurrently); only the files above.
A stray `git stash` was typed in one command and was blocked by the permission classifier; `git stash list` is empty and nothing was stashed.
