# Round 1 hypothesis

Read 60 raw trace lines from the filesystem with plain file reads (no summaries).

## Cited raw evidence
- `meta_harness/candidates/cand_0013_backend-mantissa_pager_budget_tokens-8192/traces/task_t2_count_ab.jsonl:4`
  ```json
  {"kind": "final", "task_id": "t2_count_ab", "answer": "**3**\n\nThe substring \"ab\" appears at positions 0\u20131, 3\u20134, and 5\u20136.", "passed": false, "grader": {"type": "last_int", "expected": 3, "passed": false}, "elapsed_s": 224.660679, "error": null}
  ```
- `meta_harness/candidates/cand_0014_max_tokens-64_pager_budget_tokens-8192/traces/task_t2_count_ab.jsonl:4`
  ```json
  {"kind": "final", "task_id": "t2_count_ab", "answer": "", "passed": false, "grader": {"type": "last_int", "expected": 3, "passed": false}, "elapsed_s": 125.064122, "error": null}
  ```
- `meta_harness/candidates/cand_0014_max_tokens-64_pager_budget_tokens-8192/traces/task_t3_off_by_one.jsonl:4`
  ```json
  {"kind": "final", "task_id": "t3_off_by_one", "answer": "", "passed": false, "grader": {"type": "contains_any", "expected": ["xs[-1]", "xs[len(xs)-1]"], "passed": false}, "elapsed_s": 133.591178, "error": null}
  ```

## Diagnosis
- Task `t2_count_ab` failed: answer `'**3**\n\nThe substring "ab" appears at positions 0–1, 3–4, and 5–6.'` vs expected `3` (raw line 4 of `meta_harness/candidates/cand_0013_backend-mantissa_pager_budget_tokens-8192/traces/task_t2_count_ab.jsonl`).
- Task `t2_count_ab` failed: answer `''` vs expected `3` (raw line 4 of `meta_harness/candidates/cand_0014_max_tokens-64_pager_budget_tokens-8192/traces/task_t2_count_ab.jsonl`).
- Task `t3_off_by_one` failed: answer `''` vs expected `['xs[-1]', 'xs[len(xs)-1]']` (raw line 4 of `meta_harness/candidates/cand_0014_max_tokens-64_pager_budget_tokens-8192/traces/task_t3_off_by_one.jsonl`).
- The harness is losing the exact answer format; keep prompts explicit and raise max_tokens before widening the swarm.

## Proposal (parents come from the whole frontier)
- From `cand_0011_pager_budget_tokens-2048`: `max_tokens=64`, `pager_budget_tokens=16384` -> `{"backend": "polystrata", "max_tokens": 64, "pager_budget_tokens": 16384, "routing": "psr", "swarm_slots": 4}`.
- From `cand_0011_pager_budget_tokens-2048`: `backend=mantissa` -> `{"backend": "mantissa", "max_tokens": 128, "pager_budget_tokens": 2048, "routing": "psr", "swarm_slots": 4}`.
