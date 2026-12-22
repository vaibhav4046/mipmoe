# doom-scientist report (2026-12-21)

| Task | Status | Evidence |
|---|---|---|
| 1 7-stage loop + tests | DONE | `meta_harness/mh_loop.py` (`--branches`), `tests/test_mh_loop_stages.py` 10 pass; mock dry run wrote 3 `stages.json` with all 7 stages |
| 2 bounded optimization rounds | BLOCKED (host RAM) | `meta_harness/round_004/<branch>/stages.json`; 0 rounds run per branch |
| 3 one-shot held-out eval | BLOCKED, NOT spent | `tasks_heldout2.jsonl` = 2 tasks, parses, no report written |
| 4 ledger + study | DONE | `ASTRA_BUILD_LEDGER.json` M45, M46; `docs/META_HARNESS_STUDY.md` appended |

Why blocked: free RAM 3.2-4.2 GiB over a 5 minute poll, 3.5 GiB at last check; floor 8 GiB (cand_0015 server RSS 8.5 GiB, pagefile ~7.5 GB
already used). GPU 0 MiB, 60 C. The server on 127.0.0.1:8088 is the doom-ui gateway (no model; `/v1/models` is policy-denied) and was not touched or used.
No GPU benchmark was run, no model loaded, no process of mine left running. No commit/push. `eval/validator.py`, held-out files and
`candidates/*/traces` untouched. `round_003` is a superseded duplicate BLOCKED record (proposal-direction bug fixed before round_004).

No Pareto deltas were measured this sitting. Existing frontier spreads (single stream 1.62-1.76 tok/s over 3 tasks) are inside the +/-20% host noise.
Wall-clock: the 120 min budget was not consumed; the loop stopped on the blocked pre-flight.

## Update after Comet closed (live attempt)
Floor 6.5 GiB, live aborts added (pagefile growth, available RAM < 1 GiB, GPU temp > 82 C), real llama-server on 127.0.0.1:8099
(ctx 32768, PID 3884, stopped after). `round_005`: coding ABORTED (pagefile +38.6 MiB, min available 1.01 GiB), research ABORTED
(available 0.93 GiB), chat BLOCKED (0.94 GiB). 70 s, no eval completed, no medians, no Pareto deltas. Task 2 ABORTED, Task 3 NOT run
(held-out unspent, 2 tasks). Ledger M47 and the study section record this. Tests: `python -m pytest tests/test_mh_*.py` below.
