# Round 2 hypothesis

Read 36 raw trace lines from the filesystem with plain file reads (no summaries).

## Cited raw evidence
- `meta_harness/runs/dry_run_20261220_235812/candidates/cand_0002_max_tokens-64_pager_budget_tokens-16384/traces/task_t2_count_ab.jsonl:4`
  ```json
  {"kind": "final", "task_id": "t2_count_ab", "answer": "3", "passed": true, "grader": {"type": "last_int", "expected": 3, "passed": true}, "elapsed_s": 0.03689, "error": null}
  ```
- `meta_harness/runs/dry_run_20261220_235812/candidates/cand_0002_max_tokens-64_pager_budget_tokens-16384/traces/task_t3_off_by_one.jsonl:4`
  ```json
  {"kind": "final", "task_id": "t3_off_by_one", "answer": "xs[-1]", "passed": true, "grader": {"type": "contains_any", "expected": ["xs[-1]", "xs[len(xs)-1]"], "passed": true}, "elapsed_s": 0.041701, "error": null}
  ```

## Diagnosis
- All 9 graded tasks passed in the traces read so far, so the next proposals trade context cost against throughput.
- 27 raw request lines were available for context accounting.

## Proposal (parents come from the whole frontier)
- From `cand_0001_backend-polystrata_pager_budget_tokens-4096`: `backend=mantissa`, `pager_budget_tokens=8192` -> `{"backend": "mantissa", "max_tokens": 128, "pager_budget_tokens": 8192, "routing": "none", "swarm_slots": 4}`.
- From `cand_0001_backend-polystrata_pager_budget_tokens-4096`: `max_tokens=64`, `pager_budget_tokens=16384` -> `{"backend": "polystrata", "max_tokens": 64, "pager_budget_tokens": 16384, "routing": "none", "swarm_slots": 4}`.
