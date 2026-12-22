# MipMoE Meta-Harness Domain Spec

Source directive: Meta-Harness, "End-to-End Optimization of Model Harnesses"
(arXiv:2603.28052, accessed 2026-12-20). The paper's loop is: an agentic
proposer inspects the full filesystem history of prior candidates (code,
scores, raw execution traces), proposes new harnesses, and the loop keeps a
Pareto frontier. This repo applies that loop to the MipMoE runtime harness.

## 1. System under optimization

The harness around a frozen local llama-server compatible MipMoE backend. The
runtime resources in play are the backend engine, KV/context budget, RAM kept
resident, swarm slots and the context routing policy. The candidate's
`config.json` exposes the bounded knobs the outer loop may mutate (the exact
space lives in `eval/validator.py`):

| knob | values | effect |
|---|---|---|
| `backend` | llama, mantissa, polystrata | engine label sent with each request |
| `max_tokens` | 64, 128, 256 | completion cap per request |
| `pager_budget_tokens` | 2048, 4096, 8192, 16384 | context page budget (4 chars/token) |
| `swarm_slots` | 2, 4, 8 | prompt variants fanned out in parallel |
| `routing` | none, psr | head page vs query-relevant page |

KV and RAM-keep are backend-side resources: the harness constrains them
through the context budget and they are checked by the gates below, not set by
the harness.

## 2. Metrics (written to each candidate's `metrics.json`)

All four are computed from the raw request records in `traces/`:

- `task_pass_rate` (maximize): passed search tasks / total search tasks.
- `single_stream_tok_s` (maximize): completion tokens / wall time over the
  lone first request of each task (a genuine single stream).
- `swarm_aggregate_tok_s` (maximize): completion tokens / wall time of the
  parallel swarm batch (variants 1..n-1). `null` when `swarm_slots` yields no
  swarm: not measured, never estimated.
- `mean_context_tokens` (minimize): mean `usage.prompt_tokens` over all
  requests.

The Pareto frontier keeps the non-dominated set over
(`task_pass_rate`, `single_stream_tok_s`, `swarm_aggregate_tok_s`,
`-mean_context_tokens`).

## 3. Gates

A measured gate that fails drops the candidate from the frontier. A gate this
host cannot measure is `null` and is reported as unmeasured; it is never
guessed. Under eval v3 an unmeasured gate also blocks admission: only gates
that are measured AND pass admit a candidate (no null-pass).

| gate | limit | source |
|---|---|---|
| `needle_1m_recall` | must be true | 1M-context needle probe |
| `ppl_delta_pct` | <= 3% | held-out perplexity vs baseline |
| `ram_gib` | <= 13 GiB | llama-server process RSS (psutil), else host used RAM (eval v2) |
| `temp_c` | <= 82 C | GPU temperature (nvidia-smi) |
| `raw_traces` | every task has request+final records | `traces/task_<id>.jsonl` (eval v3) |

Note: `BASELINE_FACTS.json` records a looser operational RAM ceiling of
14.5 GiB; this harness uses the 13 GiB gate from the Meta-Harness directive.

## 4. Honest current baselines

These are context for judging candidates, not candidate measurements:

- Single stream, 1M context: **4.74 tok/s** (shootout run) and **5.16 tok/s**
  best measured server-side (193.7 ms/token; `docs/PHASE0_EXECUTION_LOG.md`).
- Swarm aggregate throughput: **not measured**. `swarm_aggregate_tok_s`
  stays `null` until a real multi-slot run is recorded.
- `candidates/cand_0000_baseline/metrics.json` is a placeholder: no candidate
  has been evaluated on this host yet. `run_eval.py` overwrites it with
  measured values only.
- Meta-harness rounds: real measured range **0.76-1.76 tok/s** in the harness;
  **18.35 tok/s** best aggregate in the backend shootout
  (`benchmarks/results/backend_shootout.json`). The mock dry-run rounds
  (55-395 tok/s) carry `verifier: mock` in `ASTRA_BUILD_LEDGER.json` and are
  not measurements; `meta_loop_rounds` carry `verifier: synthetic`.

## 5. Immutable evaluation surface

**`meta_harness/eval/` is IMMUTABLE during a search.** Do not edit
`validator.py`, `run_eval.py`, `tasks_search.jsonl` or `tasks_heldout.jsonl`
while the loop is running; a search that can edit its own evaluator is not a
search. `tasks_heldout.jsonl` is never read by the search: `run_eval.py`
refuses the path before opening any file, and the loop only ever evaluates
`tasks_search.jsonl`.

### 5.1 Held-out set status (2026-12-21)

- The original held-out set `eval/tasks_heldout.jsonl` was spent on
  2026-12-21: the frontier was evaluated on it exactly once. The report is
  preserved at `benchmarks/results/release_report_20261221.json`, moved out of
  the search tree. Search continued after that evaluation, so the old set is
  burned: its answers may have leaked into later choices, and a fresh set is
  needed before any further release evaluation.
- `eval/tasks_heldout2.jsonl` is the fresh set: 2 new tasks, different from
  both the search tasks and the old held-out tasks. It is reserved for the next
  single evaluation only. No eval logic changed: `run_eval.py` refuses it by
  name like any held-out file, and `release_eval.py` gets it via `--heldout`
  for that one evaluation.

## 6. Search loop (`mh_loop.py`)

Per round: read every raw trace with plain file reads, write
`hypothesis.md` citing exact trace lines (`file:line` + verbatim JSON),
propose k=1..2 config mutants drawn from the whole frontier (no rigid parent
rule), validate each candidate, evaluate the valid ones, rebuild `pareto.json`,
and append the round to `ASTRA_BUILD_LEDGER.json` under
`meta_harness_rounds`. A round that adds no frontier member is flat; the loop
stops after 3 flat rounds. A candidate that fails validation or crashes the
evaluation is rolled back to `<run>/rolled_back/` with its reason.

`--dry-run` starts a deterministic mock OpenAI backend in-process; its metrics
are labeled `mock` and exercise the loop without the model.

## Eval v2 note
The RAM gate now measures the llama-server process RSS instead of whole-host used RAM. The change was made between search rounds, not during one. Reason: unrelated sessions keep the host at ~14.5 GiB used, so every candidate failed a 13 GiB host-wide gate.

## Eval v3 note
Eval v3 (`EVAL_VERSION = 3` in `eval/run_eval.py`) enforces every gate:
`needle_1m_recall`, `ppl_delta_pct`, `ram_gib`, `temp_c` and the raw-trace gate
(every task must have a trace with both request and final records). A candidate
is admitted to the frontier only when every gate is measured AND passes; an
unmeasured gate (`pass` is null) is a failure, never a pass. `metrics.json`
records `eval_version`, `unmeasured_gates` and the enforced `gate_pass`.

The v2 RAM redefinition is kept: `ram_gib` is the llama-server process RSS from
psutil when that process is visible, falling back to host used RAM. v3 was
applied after the search closed (`meta_harness/eval/` was edited outside a
search round), so it does not change any round already recorded in
`ASTRA_BUILD_LEDGER.json`.

## Change log: 2026-12-21 (after the search closed; no round in `ASTRA_BUILD_LEDGER.json` is affected)

### Eval v3.1: cached-artifact gate verification (`eval/run_eval.py`)
Problem: under eval v3 `needle_1m_recall` and `ppl_delta_pct` were always `null`
on this host (no live probe is wired in), so no candidate could ever be
admitted: a gate deadlock. Change, all opt-in and default-off:

- `--cached-gates` (or `MIPMOE_MH_CACHED_GATES=1`) reads the existing measured
  artifacts under `benchmarks/results/`: `needle_1m_recall` needs
  `live_1m_verified.json` (`needle_test.recalled`) and
  `measure_1m_kvtier_needle_check.json` (`recalled`) to both be `true`;
  `ppl_delta_pct` reads `ppl_kv_ab.json` (`delta_pct`, limit <= 3.0).
  `metrics.json` records each artifact's path, mtime and sha256 under
  `gates.<name>.evidence`, plus `status: "verified_cached"` and a `scope` note.
- A missing, unreadable or malformed artifact gives `status: "unverified"` with
  `pass: null`. That still blocks admission (`gates_enforced` is unchanged: only
  `pass is True` passes). Cached gates are applied only when the backend probe
  says `real`; a mock backend stays unverified.
- `--live-probe MODULE:FUNC` (or `MIPMOE_MH_LIVE_PROBE`) is a hook called as
  `func(gate_name)` returning `{"value", "pass", ...}`; it wins over the cache
  (`status: "verified_live"`). Nothing runs a probe by default and none is shipped.
- `metrics.json` gains `gate_mode` (`none`, `cached`, `live_probe`,
  `live_probe+cached`). `pareto_frontier.py` now names the unverified gates in the
  drop reason.

Caveat: the cached artifacts verify the serving stack that produced them (q4_0 KV,
1M context, one single-needle probe; the PPL delta is q4_0 KV vs f16 KV on a
35 KB corpus), not each candidate's own run. They are not a multi-needle recall
measurement: `benchmarks/results/phase1_1m_root_cause.json` records
`multi_needle_recall_ge_90pct: false`. A live probe supersedes them when one exists.
Unchanged: `eval/validator.py`, the held-out refusal in `run_eval.py`, `grade`.

### Baseline harness: 8 swarm variants
`candidates/cand_0000_baseline/harness.py` `VARIANTS` grows from 3 to 8 distinct
prompt suffixes, so `swarm_slots` 4 and 8 fan out 4 and 8 different prompts (they
were silently capped at 3). Existing candidates keep their own `harness.py` copy
and their recorded metrics were measured with the 3-variant cap; only candidates
copied from the baseline after this date use 8.

### Per-branch winners in `pareto.json`
`pareto_frontier.py` emits `branches` (coding_long_horizon, research_1m_retrieval,
chat_fast_tools): the winner from the gated frontier by a fixed metric order
(coding: pass rate, single stream, context; research: pass rate, swarm aggregate,
context; chat: single stream, pass rate, context). `tasks_search.jsonl` is not
split by workload, so these rank measured metrics and are not per-workload
measurements; each entry carries that `scope` and its `unverified_gates`.
`branch_router.py` reads them and falls back to defaults only when absent.
