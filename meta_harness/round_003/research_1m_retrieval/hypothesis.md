# Round 0 hypothesis

Read 244 raw trace lines from the filesystem with plain file reads (no summaries).

## Cited raw evidence
- `meta_harness/candidates/cand_0000_baseline/traces/task_t2_count_ab.jsonl:4`
  ```json
  {"kind": "final", "task_id": "t2_count_ab", "answer": "**3**\n\nThe substring \"ab\" appears at positions 0\u20131, 3\u20134, and 5\u20136.", "passed": false, "grader": {"type": "last_int", "expected": 3, "passed": false}, "elapsed_s": 228.632998, "error": null}
  ```
- `meta_harness/candidates/cand_0001_backend-polystrata_pager_budget_tokens-4096/traces/task_t2_count_ab.jsonl:4`
  ```json
  {"kind": "final", "task_id": "t2_count_ab", "answer": "**3**\n\nThe substring \"ab\" appears at indices 0\u20131, 3\u20134, and 5\u20136.", "passed": false, "grader": {"type": "last_int", "expected": 3, "passed": false}, "elapsed_s": 181.701821, "error": null}
  ```
- `meta_harness/candidates/cand_0002_max_tokens-64_pager_budget_tokens-16384/traces/task_t2_count_ab.jsonl:4`
  ```json
  {"kind": "final", "task_id": "t2_count_ab", "answer": "", "passed": false, "grader": {"type": "last_int", "expected": 3, "passed": false}, "elapsed_s": 113.746316, "error": null}
  ```

## Diagnosis
- Task `t2_count_ab` failed: answer `'**3**\n\nThe substring "ab" appears at positions 0–1, 3–4, and 5–6.'` vs expected `3` (raw line 4 of `meta_harness/candidates/cand_0000_baseline/traces/task_t2_count_ab.jsonl`).
- Task `t2_count_ab` failed: answer `'**3**\n\nThe substring "ab" appears at indices 0–1, 3–4, and 5–6.'` vs expected `3` (raw line 4 of `meta_harness/candidates/cand_0001_backend-polystrata_pager_budget_tokens-4096/traces/task_t2_count_ab.jsonl`).
- Task `t2_count_ab` failed: answer `''` vs expected `3` (raw line 4 of `meta_harness/candidates/cand_0002_max_tokens-64_pager_budget_tokens-16384/traces/task_t2_count_ab.jsonl`).
- The harness is losing the exact answer format; keep prompts explicit and raise max_tokens before widening the swarm.

## Proposal (parents come from the whole frontier)
- From `cand_0012_pager_budget_tokens-4096`: `pager_budget_tokens=8192` -> `{"backend": "polystrata", "max_tokens": 128, "pager_budget_tokens": 8192, "routing": "psr", "swarm_slots": 4}`.
