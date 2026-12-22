# Round 1 hypothesis

Read 12 raw trace lines from the filesystem with plain file reads (no summaries).

## Cited raw evidence
- `meta_harness/runs/dry_run_20261221_000101/candidates/cand_0000_baseline/traces/task_t2_count_ab.jsonl:4`
  ```json
  {"kind": "final", "task_id": "t2_count_ab", "answer": "3", "passed": true, "grader": {"type": "last_int", "expected": 3, "passed": true}, "elapsed_s": 0.032019, "error": null}
  ```
- `meta_harness/runs/dry_run_20261221_000101/candidates/cand_0000_baseline/traces/task_t3_off_by_one.jsonl:4`
  ```json
  {"kind": "final", "task_id": "t3_off_by_one", "answer": "xs[-1]", "passed": true, "grader": {"type": "contains_any", "expected": ["xs[-1]", "xs[len(xs)-1]"], "passed": true}, "elapsed_s": 0.039586, "error": null}
  ```

## Diagnosis
- All 3 graded tasks passed in the traces read so far, so the next proposals trade context cost against throughput.
- 9 raw request lines were available for context accounting.

## Proposal (parents come from the whole frontier)
- From `cand_0000_baseline`: `backend=polystrata`, `pager_budget_tokens=4096` -> `{"backend": "polystrata", "max_tokens": 128, "pager_budget_tokens": 4096, "routing": "none", "swarm_slots": 4}`.
- From `cand_0000_baseline`: `max_tokens=64`, `pager_budget_tokens=16384` -> `{"backend": "llama", "max_tokens": 64, "pager_budget_tokens": 16384, "routing": "none", "swarm_slots": 4}`.
