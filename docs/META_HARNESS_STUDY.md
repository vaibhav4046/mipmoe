# Meta-Harness Study: Sources, Algorithms, and Design Rules for MipMoE

Status: research note, compiled 2026-12-21. It guides the implementation of the
automated harness-optimization loop in `meta_harness/`.

## 1. How to read this document

Every statement is one of three kinds, and the kind is always marked:

- **Paper** or **Repo**: a claim made by the cited source, as read on 2026-12-21.
- **[inference]**: a conclusion drawn here from the sources. It is not a claim of
  any paper.
- **local design choice**: a MipMoE decision that no found source prescribes.

Reading method and its limit. All pages were read through a fetch tool that
returns a model-written digest of the page rather than the raw text. Numbers,
equation numbers, and table numbers below are reproduced from those digests.
Key items were read twice with independent questions, but nothing here was
checked against the PDFs by eye. Before quoting a number outside this repo,
open the cited section and confirm it. Where a source did not state something,
this document says "not stated" instead of filling the gap.

## 2. Source ledger

The identifiers were supplied second-hand. This table records what each one
actually resolved to.

| Requested | Status | What it is (title and authors as shown on the page) | URLs read |
|---|---|---|---|
| arXiv:2603.28052 "Meta-Harness" | FOUND, matches | "Meta-Harness: End-to-End Optimization of Model Harnesses". Yoonho Lee, Roshen Nair, Qizheng Zhang, Kangwook Lee, Omar Khattab, Chelsea Finn. v1, 30 Mar 2026. | https://arxiv.org/abs/2603.28052 , https://arxiv.org/html/2603.28052v1 |
| github.com/stanford-iris-lab/meta-harness | FOUND, matches | Official code for the paper. MIT licence. | https://github.com/stanford-iris-lab/meta-harness and the files listed in section 4 |
| arXiv:2609.37834 "Mixture of Self-Improving Branches" | FOUND, matches | "Mixture of Self-Improving Branches For Agent Harness Optimization". Haoyu Dong, Yuhang Zhou, Zihao Lin, Yifan Wu, Bo Peng, Mingyi Wang, Xiangjun Fan, Lizhu Zhang, Zhuokai Zhao. v1, 29 Sep 2026. | https://arxiv.org/abs/2609.37834 , https://arxiv.org/html/2609.37834v1 |
| "RRSI" | FOUND | "RRSI: Regularized Recursive Self-Improvement of Agent Harnesses". Peng Xia, Rujun Han, Zifeng Wang, Yanfei Chen, Yufan Zhuang, Yoonho Lee, Chengsong Huang, Han Yu, Zhongying CuiZhu, Yifei Ming, Huaxiu Yao, Burak Gokturk, Tomas Pfister, Chen-Yu Lee. v3, 4 Oct 2026 (v1 21 Sep 2026). Located through the "Research built on Meta-Harness" list in the Meta-Harness README. | https://arxiv.org/abs/2609.24972 , https://arxiv.org/html/2609.24972v3 |
| "HarnessPro" | FOUND, differs from the brief | "HarnessPro: Recursive Harness Self-Improvement with Pareto Optimization for Performance-Cost Trade-offs". Zhuoshi Pan, ZhiYuan Feng, Yukuo Cen, Honglin Lin, Junru Lu, Zhongxia Chen, Shuo Yang, H. Vicky Zhao, Jie Tang. v2, 20 Oct 2026. | https://arxiv.org/abs/2610.26770 , https://arxiv.org/html/2610.26770 |
| "VERSE" | FOUND, differs from the brief | "VERSE: Verified Self-Evolving Optimizer for Agent Harnesses". Zekai Wang, Yingqiang Ge, Zekun Wang, Hai Wang, Yuhui Xu, Joshua Frandsen, Shancong Fu, Ashia C. Wilson, Chandan K. Reddy. v1, 2 Oct 2026. | https://arxiv.org/abs/2610.02616 , https://arxiv.org/html/2610.02616v1 (first 200,000 of 233,632 characters; the last 33,632 were not read) |

Where the brief and the sources disagree:

1. **RRSI's edit budget is a cap on bundled edits, not a spending budget.** It
   limits how many independently attributable edits one candidate may contain,
   and it shrinks over the run (section 6).
2. **HarnessPro's tiers are named lite, medium, and heavy.** There is no
   "Balanced" tier. The tiers are **not separate lineages**: all three are
   picked each epoch from one shared pool, and they express a cost preference,
   not a hardware class (section 7).
3. **VERSE is not a skill-learning loop.** It is an add-on to an existing
   harness optimizer that gives the optimizer execution-based checks, and lets
   the optimizer revise its own prompts, skills, tools, hooks, and notes. Its
   checks do not block a submission (section 8).
4. **The Mixture paper's branches are learned, not assigned.** Its experiments
   use two branches whose task subsets are derived from coverage votes. They
   are not workload categories (section 5).

Not read, and therefore not used: `template/proposer.py`, the
`experimental/harbor_meta_harness/` directory, the separate
`stanford-iris-lab/meta-harness-tbench2-artifact` repository, the project site
`yoonholee.com/meta-harness`, and the code repositories of RRSI
(`google-research/rrsi`), HarnessPro (`pzs19/HarnessPro`), and VERSE
(`wzekai/VERSE`).

## 3. Meta-Harness, the paper (arXiv:2603.28052)

### 3.1 The search algorithm (Algorithm 1, Section 3)

Paper:

- **Inputs:** a task set, a frozen LLM `M`, a proposer `P`, and an iteration
  count `N`.
- **Initialisation:** the population is a set of valid initial harnesses. The
  filesystem `D` starts empty.
- **Seeding:** each initial harness is evaluated, and the harness together with
  its evaluation results is written to `D`.
- **Loop, for t = 1 to N:**
  1. The proposer queries the filesystem `D`.
  2. The proposer proposes `k` new harnesses.
  3. Each proposed harness that passes interface validation is evaluated and
     added to `D`.
- **Output:** the Pareto frontier of the harnesses stored in `D`.

Details the paper gives around the algorithm:

- **Filesystem as the feedback channel.** "Each evaluated harness contributes a
  directory containing its source code, scores, and execution traces." Traces
  include prompts, tool calls, model outputs, and state updates. The filesystem
  is much larger than the proposer's context window, so the proposer reads it
  selectively with terminal tools such as `grep` and `cat` instead of receiving
  it as one prompt.
- **No parent selection.** The method "imposes no parent-selection rule." The
  proposer may inspect any prior harness and its traces and decides for itself
  what to build on.
- **Proposer.** Claude Code running Opus 4.6, guided by a minimal
  domain-specific skill that says where to write harnesses, how to read prior
  ones, and which files it may modify. The paper evaluates only this one
  proposer and names a broader comparison as future work.
- **What is evaluated and kept.** Candidates are scored on a search set. All
  evaluated candidates stay in the filesystem. A Pareto frontier is maintained
  over them.
- **Stopping.** "We run evolution for a fixed number of iterations." No
  convergence criterion is given.
- **Run sizes.** Section 3 says a typical run evaluates about 60 harnesses over
  20 iterations. Text classification (Section 4.1) is reported as 20 iterations
  with two candidates each, 40 candidates. Math retrieval (Section 4.2) ran 40
  iterations on a 250-problem search set and produced 109 candidates.
  TerminalBench-2 (Appendix A) ran 10 iterations. Algorithm 1 does not fix `k`.
- **How much the proposer reads (Appendix A.1, Table 8, TerminalBench-2 run).**
  A median of 82 files per iteration, range 69 to 99. Of those reads, 41% were
  harness source code, 40% execution traces, 6% score or summary files, and 13%
  other. Section 1 adds that the proposer referenced over 20 prior candidates
  per step.
- **Scale of feedback (Table 1).** The paper estimates 10.0 million tokens of
  context per iteration for Meta-Harness in its largest setting, against 0.002
  to 0.026 million for OPRO, TextGrad, AlphaEvolve, GEPA, Feedback Descent, and
  TTT-Discover.

### 3.2 The trace-access ablation (Table 3, Section 4.1)

Paper. The ablation is run on online text classification. All three conditions
give the proposer scores and code. They differ in what else it sees.

| Condition | Summaries | Raw traces | Median accuracy | Best accuracy | Runs above zero-shot |
|---|---|---|---|---|---|
| Scores only | no | no | 34.6 | 41.3 | 26 |
| Scores + summary | yes | no | 34.9 | 38.7 | 23 |
| Meta-Harness (full filesystem) | n/a | yes | 50.0 | 56.7 | 39 |

The paper's reading: access to raw execution traces is the key ingredient.
LLM-generated summaries do not recover the missing signal and may hurt by
compressing away diagnostically useful detail (the best accuracy with summaries
is lower than with scores alone). The median candidate with full access beats
the best candidate of either ablation.

Not stated in the text read: how many iterations each condition ran, which
model wrote the summaries, and the zero-shot value used for the last column.

### 3.3 Pareto frontier and objectives

Paper:

- "we evaluate candidates under Pareto dominance and report the resulting
  frontier." The paper does not spell out a dominance formula beyond that.
- Text classification uses two objectives: accuracy and additional input
  context tokens (Figure 3). The reported harness reaches 48.6 average accuracy
  with 11.4K additional context tokens, against 40.9 with 50.8K for ACE
  (Table 2). This is the "7.7 points better with 4x fewer context tokens" of
  the abstract.
- The paper does not describe a frontier for math retrieval. There, a single
  harness is selected by search-set performance. TerminalBench-2 is reported as
  pass rate.
- Test-set evaluation is run on the frontier. The exact rule for choosing the
  one text-classification harness reported in Table 2 is not stated in the text
  read.

### 3.4 Search set versus held-out set

Paper:

- "The proposer never sees test-set results." Its only feedback is search-set
  scores and the traces logged during search.
- **Text classification.** Search uses three datasets (LawBench,
  Symptom2Disease, USPTO-50k). Selection uses search-set performance only. Test
  sets are held out until final evaluation. Nine further datasets, unseen
  during search, test out-of-distribution generalisation.
- **Math retrieval.** A 250-problem search set. Final evaluation on 200
  held-out IMO-level problems. The retrieval corpus was deduplicated and
  decontaminated against both the evaluation benchmarks and the search set.
- **TerminalBench-2.** Search and final evaluation use the same 89 tasks. The
  authors present this as a discovery setting, say the benchmark is too small
  and expensive to split, and check for overfitting by manual inspection and
  regex audits for task-specific string leakage.

[inference] The TerminalBench-2 result is therefore not a held-out result. It
is not a precedent for skipping a held-out split when one is affordable.

### 3.5 Interface validation and broken candidates

Paper: Algorithm 1 evaluates a candidate only "if H passes interface
validation." Appendix D (tip 5) describes the check as a small test that
imports the module, instantiates the class, and calls its methods on a tiny set
of examples, passed before any full evaluation. The paper does not say what
happens to a failing candidate beyond its not being evaluated. It mentions one
TerminalBench-2 iteration that crashed before evaluation.

### 3.6 Stated design rules (Appendix D, "Practical Implementation Tips")

Paper. The appendix calls these engineering lessons, not scientific claims.

1. **Write a good skill.** The skill text is the main lever on search quality.
   It should constrain outputs and safety-relevant behaviour (what is
   forbidden, what artifacts to produce, what to optimise) without dictating
   the diagnosis procedure. Iterating on the skill mattered more than changing
   the iteration count or population size. Debug the skill with a few short
   runs of 3 to 5 iterations before a full run.
2. **Start with a baseline and a hard search set.** Write a simple baseline.
   Build the search set from examples the baseline gets wrong, or from a
   diverse hard subset. Keep a run to roughly 50 full evaluations. Sizes given:
   50 to 100 examples for classification, 88 problems for math retrieval.
3. **Log everything in a navigable format.** Machine-readable formats such as
   JSON, a hierarchical layout, consistent file names, and naming schemes that
   work with regex search.
4. **Optionally make logs queryable through a small CLI** that lists the
   frontier, shows the top-k harnesses, and diffs code and results between
   runs. Offline experience can be converted into the same directory structure
   to warm-start a search.
5. **Run lightweight validation before expensive benchmarks** (see 3.5).
6. **Automate evaluation outside the proposer.** A separate harness scores
   candidates and writes results to the filesystem.

### 3.7 Observed proposer behaviour and limitations

Paper (Appendix A, TerminalBench-2 run):

- **Confounded edits.** Early candidates bundled structural fixes with prompt
  rewrites, and both regressed. The proposer inferred that the shared prompt
  change was the likely cause and then isolated the structural changes.
- **Late wins.** After six consecutive regressions from the baseline, the
  proposer switched to a purely additive change, which became the best
  candidate of that run.
- **Composition and transfer.** The proposer later composed the winning change
  with an earlier fix and used lessons from a separate earlier run.

Limitations the paper states: one proposer only; co-evolving harness and model
weights is future work; the TerminalBench-2 harness is specialised to that
benchmark regime.

## 4. Meta-Harness, the repository

Repo, read on 2026-12-21. The README describes the release as a cleaned-up
version of the paper's code that has only been checked to run.

### 4.1 Directory layout

Top level: `.github/workflows/`, `assets/`, `experimental/harbor_meta_harness/`,
`reference_examples/`, `template/`, `.env.example`, `.gitignore`,
`CITATION.cff`, `LICENSE`, `ONBOARDING.md`, `README.md`.

- `template/` is a zero-dependency starter: `meta_harness.py`, `evaluate.py`,
  `proposer.py`, `candidates/`, `tests/`, `README.md`.
- `reference_examples/text_classification/` holds `meta_harness.py`,
  `inner_loop.py`, `benchmark.py`, `memory_system.py`, `llm.py`,
  `claude_wrapper.py`, `config.yaml`, `agents/`, `data/`, `tests/`, and the
  proposer skill at `.claude/skills/meta-harness/SKILL.md`.
- `reference_examples/terminal_bench_2/` holds `meta_harness.py`,
  `claude_wrapper.py`, `anthropic_caching.py`, `agents/`, `prompt-templates/`,
  `scripts/`, `tests/`, `SETUP.md`, and the skill at
  `.claude/skills/meta-harness-terminal-bench-2/SKILL.md`.

### 4.2 How a domain is specified

Repo (`ONBOARDING.md`). A coding assistant interviews the user and writes
`domain_spec.md`. The file must contain:

1. The task and success criterion, with an example.
2. What the harness may change, what stays fixed, and its required interface.
3. How candidates are evaluated and selected, including what the proposer can
   see and how final testing is kept separate.
4. The starting baseline, the search budget, and the stopping rule.
5. The execution evidence saved for diagnosing failures.
6. The smallest first implementation and its acceptance check.

Confirmed decisions must be distinguished from proposed defaults, and
unresolved items are marked `unknown`. Rules in the same file that bear
directly on implementation:

- Keep evaluation code fixed.
- Keep final test data and results outside the optimizer's accessible
  workspace, and out of both candidate generation and selection.
- Prevent leakage through data splits **and through persistent state**. For
  stateful harnesses, define how memory is updated and reset between tasks and
  between evaluation splits.
- Select the final candidate before viewing test results. Without an untouched
  test set, label results as exploratory.
- Evaluate baselines under the same conditions as candidates.
- Per candidate, set a wall-clock budget, progress-stall detection, and
  process-group cleanup for hung code. For killed candidates, save explicit
  timeout or stall markers together with the partial traces.
- Save candidate source, evaluation configuration, scores, and execution
  traces, including errors and costs. Associate every result with the exact
  candidate that produced it. Start with ordinary files and directories.
- Specify total and per-candidate limits, the stopping conditions, and how
  failed evaluations are handled.
- Start with a few iterations to check proposal quality and cost before
  committing a larger budget.

`ONBOARDING.md` has no section on objectives or Pareto optimisation.

### 4.3 How candidates and traces are stored (template)

Repo (`template/README.md`, `template/meta_harness.py`, `template/evaluate.py`).
A run lives under `--work-dir`:

```
<work-dir>/
  candidates/
    baseline.py
    candidate_001.py ...          one Python module per candidate
  frontier_val.json               every evaluated candidate, sorted by score
  evolution_summary.jsonl         one row per iteration
  iterations/
    iter_000/                     baseline evaluation
    iter_NNN/
      proposer/                   proposer prompt and logs
      eval_result.json
      traces.jsonl                one JSON object per task
      pending_eval.json           present only while an evaluation is running
```

- **Loop order:** `propose -> validate -> evaluate -> log -> update_frontier`.
- **Candidate interface:** a `Harness` class with `predict(self, task: dict) -> str`.
- **Validation (`validate_candidate`):** loads the module, checks that a
  `Harness` class with a callable `predict` exists, and instantiates it. It
  returns `(True, "ok")` or `(False, "<ExceptionType>: <message>")`.
- **Invalid candidate:** a record with `"status": "invalid"` and the error is
  written to `eval_result.json` and appended to `evolution_summary.jsonl`. The
  candidate is not evaluated and not added to the frontier. There is no retry.
- **No candidate produced:** a `no_candidate` record with the proposer's exit
  code and timeout flag.
- **Trace record fields:** `task_id`, `input`, `expected`, `predicted`,
  `correct`, `error`.
- **Evaluation result fields:** `candidate`, `score`, `passed`, `total`,
  `traces`.
- **Summary row (evaluated):** `iteration`, `candidate`, `status`, `score`,
  `passed`, `total`, `pre_iteration_best`, `delta_vs_frontier`, `proposer`,
  `timestamp`.
- **Proposer prompt:** tells the proposer to read `frontier_val.json`,
  `evolution_summary.jsonl`, `candidates/`, and prior traces under
  `iterations/`, to write `candidates/candidate_NNN.py`, and not to modify
  `evaluate.py` or `meta_harness.py`.
- **Stopping:** the `--iterations` count only. There is no convergence check.
- **Proposer adapters:** `claude`, `codex`, `opencode`, `gemini`, `command`
  (any CLI via `--proposer-cmd`), and `mock` (no API keys, used for the smoke
  test). The proposer timeout defaults to 600 seconds, and the README says
  process-group cleanup on timeout is POSIX-only.

Three properties of the template that an implementer must not assume away:

1. `frontier_val.json` is a **single-score leaderboard**, not a Pareto
   frontier. Nothing is pruned from it. Multi-objective dominance is not
   implemented in the template.
2. The rule against modifying the evaluator is **a sentence in the proposer
   prompt**. The template does not enforce it.
3. `evaluate.py` has **no timeout** on evaluation, and exceptions from loading
   a candidate inside `evaluate_candidate` propagate.

### 4.4 The text-classification reference example

Repo (`README.md` and `SKILL.md` of that example):

- Per-run artifacts follow
  `logs/<dataset>/<memory>/<model>/{val.json, log.jsonl, memory.json}`. Test
  results go to a separate `results/<dataset>/<memory>/<model>/test.json` that
  is never exposed during evolution.
- "Evolution uses validation results only." Running the test set finalises a
  named run and "permanently blocks more evolution under that run name." The
  README is explicit that, because test data ships in the public repository,
  this is "operational isolation, not access control."
- The skill tells the proposer to run exactly one iteration, to implement
  exactly 3 new candidates mixing exploitation and exploration, not to run
  benchmarks itself, not to delegate to subagents, and never to declare the
  frontier optimal or stop early.
- Each iteration: write any missing post-evaluation reports (30 lines or
  fewer), read `evolution_summary.jsonl`, `frontier_val.json`, `config.yaml`,
  and recent `log.jsonl` traces, form 3 falsifiable hypotheses that target
  different mechanisms, prototype each in a throwaway script against real
  logged examples, implement, run an import check, and write
  `pending_eval.json` listing each candidate's `name`, `file`, `hypothesis`,
  `axis`, `base_system`, and `components`.
- **Anti-parameter-tuning rule.** The skill states that parameter sweeps (pool
  sizes, retrieval counts, context budgets, similarity metrics) usually regress
  or tie, and asks for candidates that change a mechanism. If the last 3
  iterations explored the same axis, the proposer must pick different axes.
- **Anti-overfitting rule.** No dataset-specific hints. Dataset names must
  never appear in candidate code, prompts, or comments.

Discrepancy to be aware of: the skill asks for 3 candidates per iteration (and
Section 3 of the paper says about 60 harnesses over 20 iterations), while
Section 4.1 of the paper was read as two candidates per iteration.

### 4.5 The TerminalBench-2 reference example

Repo: the default search uses the full 89-task dataset with two trials per task
at concurrency 50. A 30-task `hard` subset is recommended for validating ideas
first. The README estimates 4 to 6 hours and roughly $500 per iteration for the
default configuration. The README does not state where job results and
trajectories are written.

## 5. Mixture of Self-Improving Branches (arXiv:2609.37834)

The paper gives its method no acronym.

Paper (Section 3, Algorithm 1; hyperparameters in Section 4.1):

- **Motivation.** Meta-Harness-style search with a fixed development set and a
  fixed proposal policy can settle in a local optimum.
- **Branch.** A separate search process with its own development subset, its
  own candidate history, and its own proposal guidance (a per-branch
  `SKILL.md`). All branches start from the same seed harnesses, the full
  development set, and the same initial guidance. After that, each branch has
  its own filesystem, and its proposer explores execution traces and other
  artifacts within that branch's filesystem.
- **Development-subset evolution.** Every `C_p` iterations, once every branch
  has at least `q` candidates, each branch's frontier (its top-`q` harnesses by
  mean reward on its current subset) votes on each case. A branch's vote on a
  case is the number of its frontier harnesses that solve it (Eq. 2).
  - A case solved by every frontier harness in every branch is removed from all
    subsets.
  - Otherwise, a branch owns a case when its vote exceeds every other branch's
    vote by at least `Δ`. An owned case is removed from the other branches'
    subsets.
  - Otherwise subset memberships stay unchanged.
- **Guidance revision.** Every `C_s` iterations, the same proposer model
  rewrites each branch's guidance from the current guidance and that branch's
  recent records.
- **Router.** After the search, each branch's head is its candidate with the
  highest mean development reward on its final subset. Training examples for
  the router are the cases solved by exactly one head. The router's instruction
  is optimised with GEPA. At deployment the router picks one head per input
  before execution and sees no outputs or correctness feedback.
- **Settings used.** `B = 2` branches, `N = 20` iterations, frontier size
  `q = 5`, margin `Δ = 2`, `C_p = 1`, `C_s = 5`, one candidate per branch per
  iteration. Proposer: Claude Opus 4.6.
- **Stopping.** A fixed `N`. No convergence criterion. No edit budget.
- **Splits.** Math: 250 development problems, 200 held-out test problems.
  Terminal-Bench 2.0: 88 tasks split at random into 30 development and 58 test.
  SWE-bench Lite: 300 tasks split into 50 development and 250 test. Harness and
  router selection use development data only. Section 4.6 reports test-best
  scores only as a reference and notes that selecting on test inflates results.
- **Results against Meta-Harness (Table 1).** Math with Gemini 3 Flash 46.0 to
  62.0. Math with Claude Sonnet 4.5 29.0 to 30.5. Terminal-Bench 2.0 44.8 to
  50.0. SWE-bench Lite 63.6 to 66.0.
- **Ablations (Table 3, Math with Gemini).** Subset updates every iteration
  62.0, every 3 iterations 56.0, every 5 iterations 53.0. Neither component
  51.0, guidance updates only 50.0, subset pruning only 54.0, both 62.0.
- **Stated limitations.** Token use is 1.21x to 1.71x that of Meta-Harness.
  Repeated evaluations are limited. Routing falls slightly below the stronger
  single head in two settings. The component ablations do not establish that
  each change caused its later test gain.

Not stated: whether a branch's proposer may read another branch's candidates;
any minimum subset size or guard against a subset collapsing.

## 6. RRSI (arXiv:2609.24972)

RRSI stands for Regularized Recursive Self-Improvement. Meta-Harness is one of
its baselines. The paper does not say RRSI is built on Meta-Harness code.

Paper (Section 3, Algorithms 1 and 2; hyperparameters in Appendix E.1, Table 5):

- **Problem.** Unregularised harness evolution overfits. Named failure modes:
  benchmark-specific fitting, noise chasing (promoting candidates favoured by
  evaluation noise), complexity accumulation (cost grows without a better
  mechanism), and adaptive overfitting from repeated reuse of the evolve set.
- **Loop.** For rounds `t = 0 .. T-1`, starting from a base harness: analyse
  the incumbent's failures into feedback, propose candidates, screen them,
  evaluate the survivors, select at most one.
- **Candidate.** A set of atomic edits. Each edit carries a component tag from
  a fixed vocabulary (`prompt`, `control_flow`, `config`, `output_plumbing`,
  `context_mgmt`, `client_tool`, `skill`, `memory`, `subagent`), a hypothesis,
  and its source diff.
- **Annealed edit budget (Eq. 4).**
  `b_t = ceil(b_min + (b_max - b_min) * 0.5 * (1 + cos(pi * t / T)))`.
  A candidate may contain at most `b_t` independently attributable edits. The
  budget falls from `b_max` (4 for coding and engineering design, 3 for
  agentic workspace) to `b_min = 1`.
- **Edit ledger (Eq. 10).** Each measured edit is recorded with its round,
  component, hypothesis, diff, score change, cost change, and an acceptance
  flag. Bundled edits share their candidate's score and cost change.
  Candidates that fail before a valid measurement are left out of the ledger.
- **Stall-triggered exploration (Eq. 13).** The search is stalled when progress
  over the last `w` rounds stays within the noise band `δ`. When stalled,
  `m_draft` candidate slots are reserved for components never exercised by a
  measured edit. Values: `w = 3`, `m_draft = 1`, two candidates per round.
- **Leakage critic.** Before evaluation, a critic reads each candidate's diff
  (not the proposer's rationale) and rejects edits that encode task names,
  entity names, task-specific values, answers, or benchmark-specific logic, and
  edits that add inert machinery. Rejected candidates are never scored.
- **Pruner (Eqs. 11 and 14).** A component's measured gain is the best score
  change among its edits within the last `n_prune` rounds. A component that has
  been exercised and whose measured gain is at or below zero is flagged, and
  the flag is passed to the proposer as a deletion target. `n_prune` is 4
  (5 for engineering design).
- **Noise band.** Before evolution the unchanged base harness is evaluated
  repeatedly to estimate `δ` (0.017 coding, 0.004 agentic workspace, 0.020
  engineering design).
- **Acceptance (Algorithm 2).** A screened candidate is evaluated on the full
  evolve set with `k` trials per task (2, or 4 for engineering design). It is
  admissible only if it passes all of:
  1. Stability floor: its score is at least the running best minus `δ` (Eq. 5).
  2. Cost gate: if the gain exceeds `δ`, the relative growth in policy tokens
     must satisfy `ΔC <= β0 + β1 * ΔS` (Eq. 7). If the gain is within the
     noise band, a weighted combination of gain, cost change, and novelty must
     be positive (Eq. 17).
  3. A per-domain guard.
  The admissible candidate with the highest score becomes the next incumbent.
  If none is admissible, the incumbent is kept. The running best never moves
  down.
- **Stopping.** A fixed `T` (20, or 40 for engineering design). No early stop.
- **Hyperparameter discipline.** All values are fixed in advance and never
  tuned on held-out or out-of-distribution benchmarks.
- **Splits.** Evolve sets: Terminal-Bench 2.1 (89 tasks), Harvey LAB (120
  tasks, with 40 more held out in-distribution), EngDesign (61 tasks).
  Out-of-distribution sets never seen during evolution: SWE-bench Verified,
  JobBench, GDPval, APEX-Agents, Frontier-Eng. Baselines run in the same
  evaluation window as the base harness.
- **Ablation (Table 2, Harvey LAB).**

  | Variant | Evolve | In-distribution held-out | Out-of-distribution average | Tokens per trial (M) |
  |---|---|---|---|---|
  | Base harness | 89.4 | 86.9 | 39.7 | 1.56 |
  | Unregularised | 92.8 | 88.9 | 40.3 | 3.80 |
  | Without proposal regularisers | 90.7 | 88.8 | 41.9 | 2.69 |
  | Without acceptance regularisers | 91.5 | 88.7 | 41.0 | 3.59 |
  | RRSI | 90.5 | 89.2 | 43.6 | 2.42 |

  The unregularised run scores highest on the evolve set and lowest of the
  evolved variants out of distribution, at more than twice the base token
  cost. Over 20 rounds RRSI accepted four edits out of 32 evaluated candidates
  (Table 9).
- **Stated limitations.** Frozen backbones only. A finite evolve set and
  several hyperparameters whose sensitivity is not characterised.

Not stated in the text read: whether RRSI's proposer reads raw traces. The
paper says trajectories are summarised into failure feedback by an analyst.
How a candidate that crashes during evaluation is handled is also not stated.

## 7. HarnessPro (arXiv:2610.26770)

Paper (Section 3, Algorithm 1; weights in Appendix A.2). Meta-Harness is not
mentioned in the text read. The main baseline is RHO.

- **Setup.** A seed harness, a train set, a validation set, three planner
  instructions, `G = 3` rollouts per task, and an epoch limit `T`. The method
  is label-free: candidates are scored against LLM-synthesised tests, which are
  fixed across all candidates.
- **Per epoch.**
  1. *Diagnosis.* Each current parent runs `G` rollouts on each training task.
     A trajectory analyser reads the raw trajectories and writes a diagnosis.
  2. *Generation.* For each parent and each of the three instructions (one per
     performance-cost priority), a planner writes a plan from the parent's
     diagnoses and from diffs against peer candidates. An editor implements
     each plan in its own Git-committed workspace. The planner works from
     diagnoses and metrics by default and can open trajectory files on demand.
  3. *Evaluation and selection.* Parents and children are each run once per
     validation task. The pool is filtered, and one harness is chosen per tier.
- **Frontier.** Two objectives: validation pass rate (maximise) and mean
  validation cost (minimise). `h'` dominates `h` if it is no worse on both and
  strictly better on at least one. Candidates below the seed harness's
  validation pass rate are discarded as well.
- **Tier selection (Eqs. 8 and 9).** With pass rate and cost normalised to
  `[0, 1]` over the filtered pool:
  `d_perf = (P_max - PR) / (P_max - P_min)`,
  `d_cost = (C - C_min) / (C_max - C_min)`,
  `J_m = α_m * d_perf^2 + β_m * d_cost^2`.
  Weights `(α, β)`: lite `(1, 2)`, medium `(1, 1)`, heavy `(2, 1)`, fixed
  across epochs. Each tier takes the harness that minimises its `J_m`.
- **Lineages.** There are none. All three tiers are chosen from one shared
  filtered pool each epoch, and the three chosen harnesses together form the
  next epoch's parent set. The filtered pool may hold fewer than three distinct
  harnesses.
- **Execution profiles and hooks.** The evolved harnesses choose a profile per
  task (a reasoning-effort level and a tool-call budget). Runtime hooks enforce
  the budget with reminders and then a hard block. Reminders are appended to
  tool results so that the prompt prefix stays cacheable.
- **Splits.** Train: a 10-task coreset per benchmark, fixed across epochs.
  Validation: the remaining non-test tasks, used for filtering and selection.
  Test: 59 (Terminal-Bench 2), 100 (SWE-Bench Pro), 100 (ProgramBench) tasks,
  used only after evolution. Validation and test are hidden from the planner.
- **Stopping.** A fixed `T`: three epochs, four for ProgramBench.
- **Results (GPT-5.5 with Codex, pass rate % / mean cost $).** Terminal-Bench
  2: RHO 76.3 / 1.09, lite 72.9 / 0.43, medium 76.3 / 0.56, heavy 80.8 / 0.72.
  The abstract reports that heavy averages +2.0 points pass rate and -26.1%
  cost per task against RHO across benchmarks.
- **Ablation (Table 3).** Removing the test synthesiser lowers pass rate by 3.4
  to 10.0 points.
- **Caveats found in the text.** No dedicated limitations section. The test
  synthesiser's failure recall is 83.3% in a preliminary study. Results come
  from a small number of repeated runs.

## 8. VERSE (arXiv:2610.02616)

Paper. VERSE attaches to an existing harness optimizer (the "host"). Hosts
tested: Meta-Harness, AHE, Self-Harness, HarnessX, all reimplemented by the
VERSE authors. Model weights stay frozen.

- **Attribution.** Trace minimisation re-runs subsets of a failed trajectory
  and keeps the steps that still reproduce the error. The median failed
  trajectory shrinks from 129 steps to 8.
- **Verification tools.** A *verification* tool runs a draft edit on up to
  three targeted training tasks, and a task counts as fixed only after two
  passes. A *replay* tool re-runs a recorded trajectory to confirm that a
  failure reproduces. A *perturbation* tool removes or replaces one step and
  replays the rest to test whether that step causes the failure.
- **Training audit.** Per failure mode, a record of which training tasks still
  fail after each round and which earlier fixes later broke.
- **Self-evolution.** After each round the optimizer gets up to 30 turns to
  revise its own harness. Optimizer-written code is loaded only if it passes a
  safety check and a test run. A rejected version leaves the previous one in
  place.
- **What "verified" means.** Execution-based checks on training tasks before
  submission. It is not formal proof and not a gate: "no check result blocks a
  submission." The optimizer decides whether to revise, re-check, or submit.
- **Round selection.** Candidates in a round are compared by net training tasks
  fixed, on up to 12 training tasks, with ties going to the candidate with more
  verified passes. The chosen harness must pass a smoke check, with up to three
  repair attempts. If none passes, or nothing was submitted, the round keeps
  the parent harness.
- **Reproduction rule on validation.** A validation task whose outcome differs
  from the parent's is rerun once, and the change is kept only if it
  reproduces.
- **Setup.** Six rounds, three candidates per round. Training 110 tasks and
  validation 50 tasks from SWE-rebench. In-distribution test 108 tasks.
  Out-of-distribution test 107 tasks in five languages. The optimizer's
  validation feedback is a summary only (per-round accuracy, IDs of tasks whose
  outcome changed, error rates) and never task content or trajectories.
- **Key results.**
  - Controlled study on the Meta-Harness host: self-evolution without
    verification selected round 0 at 31.79%, below the blank harness at 33.95%.
    Simple verification alone reached 39.81%. Self-evolution with simple
    verification reached 41.05%.
  - Validation-selected, in-distribution: Meta-Harness 39.20% to 42.28% with
    VERSE.
  - Ablation on the AHE host: full 37.96%; without attribution and
    minimisation 35.80%; without the training audit 36.73%; AHE alone 33.95%.
- **Evidence on how unreliable single measurements and trace reading are.**
  - Only 17 of 170 draft evaluations showed a draft fixing its targeted
    failing task.
  - Across 18 runs, submitted edits fixed 148 validation tasks and broke 134.
  - Half of the validation outcome changes did not reproduce on rerun.
  - In a replay study, an LLM reading traces named the injected faulty step or
    a neighbour only 57.3% of the time. The authors conclude that trace reading
    identifies the kind of failure more reliably than the failing step, which
    is why the optimizer is given execution tools.
- **Cost.** VERSE runs take 1.3 to 2.5 times the baseline wall-clock time.
- **Caveats.** Most rows are single evolution runs. Self-evolution lowered
  selected accuracy in five of eight host-by-test-set comparisons relative to
  VERSE without it. Validation accuracy can overstate test accuracy.

## 9. Design rules for MipMoE

The setting: candidates are runtime configurations plus small harness code
changes (backend choice and flags, KV cache settings, context-pager retrieval
budget, prefix-cache normalisation, tool-call repair rules, swarm slot count).
There are three workload branches (`coding_long_horizon`,
`research_1m_retrieval`, `chat_fast_tools`) and three hardware lineages
(`lite_4gb`, `balanced_6gb`, `heavy_8gb+`). The reference machine has 6 GB of
VRAM and 16 GB of RAM.

Each rule ends with its source tag. "local design choice" means no found source
prescribes it. Paths refer to the existing `meta_harness/` tree as described in
`meta_harness/domain_spec.md`; only that file was read for this study, not the
loop code.

### 9.1 What the sources do not cover

Read this first. Four parts of the MipMoE design have no published support in
the five sources, so they must be treated as experiments, with their own logs.

1. **Workload branches.** The Mixture paper's branches are two learned
   partitions of one development set. Fixed branches per workload are a
   different mechanism. — local design choice
2. **Hardware lineages.** HarnessPro has no lineages and its tiers express cost
   preference. Hardware classes are a different axis. — local design choice
3. **Stopping after 3 flat rounds.** Every source stops on a fixed budget:
   Meta-Harness fixed `N`, Mixture `N = 20`, RRSI `T = 20` or `40`, HarnessPro
   3 or 4 epochs, VERSE 6 rounds. None uses a convergence stop. — local design
   choice
4. **A proposer other than a frontier coding agent.** Meta-Harness evaluated
   one proposer, Claude Code with Opus 4.6. Results with a rule-based mutator
   or a local model as proposer are outside what the paper measured.
   — [inference]

### 9.2 Candidate storage and traces

1. **One directory per candidate** containing its configuration, its harness
   code, its scores, and its execution traces
   (`meta_harness/candidates/<id>/{config.json, harness.py, metrics.json, traces/}`).
   Every result is tied to the exact candidate that produced it. — Meta-Harness
   Section 3; Meta-Harness `ONBOARDING.md`
2. **Keep raw traces uncompressed and never replace them with summaries.** The
   proposer must be able to open the raw request and response records. In the
   Meta-Harness ablation, summaries without raw traces gave a median of 34.9
   against 50.0 with raw traces. — Meta-Harness Table 3
3. **Derived notes are additions, not substitutes.** A per-round
   `hypothesis.md` or a post-evaluation report may sit beside the traces.
   — Meta-Harness text-classification `SKILL.md` (post-evaluation reports);
   the rule that they never replace traces follows from Table 3 [inference]
4. **Trace format:** JSON or JSONL, hierarchical directories, consistent file
   names, names that work with regex search. — Meta-Harness Appendix D, tip 3
5. **Record failures as data.** Traces include errors, costs, and explicit
   timeout or stall markers with whatever partial trace exists. — Meta-Harness
   `ONBOARDING.md`
6. **"Raw traces present" is a hard gate.** A candidate whose `traces/` is
   missing, empty, or does not cover every search task it was scored on is not
   admissible to the frontier. — local design choice, motivated by Meta-Harness
   Table 3
7. **Keep every evaluated candidate on disk, including dominated and failed
   ones.** The proposer learns from regressions, and Meta-Harness keeps all
   candidates in the filesystem while reporting only the frontier.
   — Meta-Harness Algorithm 1 and Appendix A

### 9.3 Proposer access and guidance

8. **No fixed parent rule.** The proposer may read and build on any prior
   candidate. — Meta-Harness Section 3
9. **Cross-cell reads, own-cell writes.** A proposer working on one
   (branch, lineage) cell may read candidates and traces from every cell but
   writes only into its own. The Mixture paper gives each branch its own
   filesystem and does not say whether cross-branch reads are allowed, so this
   is not taken from it. — local design choice
10. **The proposer never sees held-out tasks or held-out results.**
    — Meta-Harness Section 3; `ONBOARDING.md`; HarnessPro (validation and test
    hidden from the planner)
11. **The proposer does not run the benchmark.** Evaluation is a separate
    process that writes results to disk. — Meta-Harness Appendix D, tip 6;
    text-classification `SKILL.md`
12. **Write the guidance file to constrain, not to prescribe.** State what is
    forbidden, what to produce, and what to optimise. Do not dictate the
    diagnosis procedure. Debug the guidance with short runs of 3 to 5 rounds
    before a long run. — Meta-Harness Appendix D, tip 1
13. **Per-branch guidance, revised on a schedule.** Each workload branch keeps
    its own guidance file, rewritten every 5 rounds from that branch's own
    recent records. — Mixture of Self-Improving Branches (`C_s = 5`). Applying
    it to fixed workload branches is an adaptation [inference]
14. **Each candidate carries a falsifiable hypothesis that cites trace
    evidence.** — Meta-Harness text-classification `SKILL.md` (falsifiable
    hypotheses); RRSI edit records (hypothesis field). Citing exact trace
    lines is a local design choice.

### 9.4 Mutations

15. **Cap the number of edits per candidate, and shrink the cap over the run.**
    One edit is one knob change or one code change within one component. Use
    RRSI's schedule
    `b_t = ceil(b_min + (b_max - b_min) * 0.5 * (1 + cos(pi * t / T)))` with
    `b_min = 1` and `b_max` of 3 or 4. This needs a planned round count `T`
    even when an early stop is also in force. — RRSI Eq. 4 and Table 5.
    Supported by the confounded-edit regressions in Meta-Harness Appendix A.
16. **Tag every edit with a component** from a fixed vocabulary. A mapping for
    this runtime: `backend`, `kv_cache`, `context_pager`, `prefix_cache`,
    `tool_repair`, `swarm`. — RRSI (component-tagged edits). The vocabulary
    itself is a local design choice.
17. **Keep an edit ledger.** Per edit: round, component, hypothesis, diff,
    change in each objective, accepted or not. Bundled edits share their
    candidate's measured change. Candidates that never produced a valid
    measurement stay out of the ledger. — RRSI Eq. 10
18. **Force exploration when the search stalls.** When progress over the last
    3 rounds stays within the noise band, reserve one candidate slot for a
    component that no measured edit has touched yet. — RRSI Eq. 13
    (`w = 3`, `m_draft = 1`)
19. **Flag dead weight for removal.** A component that has been exercised and
    whose best measured gain over the last 4 rounds is at or below zero is
    handed to the proposer as a deletion target. — RRSI Eqs. 11 and 14
20. **Screen each diff for task-specific content before evaluation.** Reject a
    candidate whose code or configuration contains search-task identifiers,
    needle strings, expected answers, or logic keyed to a specific task. A
    deterministic string and regex scan against `tasks_search.jsonl` is
    sufficient as a first implementation. — RRSI leakage critic; Meta-Harness
    text-classification `SKILL.md` anti-overfitting rules; Meta-Harness regex
    audit on TerminalBench-2. Using a regex scan instead of an LLM critic is a
    local design choice.
21. **Treat pure knob sweeps as the weak part of the search.** The
    Meta-Harness skill reports that parameter sweeps usually regress or tie and
    asks for mechanism changes. In MipMoE the mechanism changes are the code
    edits (pager retrieval, prefix normalisation, tool-repair rules).
    — Meta-Harness text-classification `SKILL.md`. [inference] That statement
    was made for a memory-system search scored on accuracy. For throughput
    objectives on a real runtime, knobs such as backend flags and slot count
    are legitimate levers, and a bounded sweep run outside the proposer loop
    may cover them more cheaply.

### 9.5 Validation, rollback, and process safety

22. **Validate the interface before any expensive evaluation.** Load the
    candidate, instantiate it, and call it on a tiny set of examples.
    — Meta-Harness Algorithm 1 and Appendix D, tip 5; template
    `validate_candidate`
23. **An invalid candidate is recorded, not evaluated, and not retried.** Write
    a record with status `invalid` and the exact error text. — Meta-Harness
    template `meta_harness.py`
24. **Auto-rollback keeps the incumbent.** When a candidate fails validation,
    crashes, times out, or fails a hard gate, the frontier and the current
    best are left as they were. — RRSI (no admissible candidate means the
    incumbent is kept); VERSE (the round keeps the parent harness)
25. **Rollback moves, it does not delete.** The broken candidate's directory,
    reason, and partial traces go to `<run>/rolled_back/` and stay readable by
    the proposer. — Meta-Harness `ONBOARDING.md` (save partial traces and
    markers for killed candidates). The directory name is a local design
    choice.
26. **Per-candidate wall-clock budget, stall detection, and process-tree
    cleanup.** — Meta-Harness `ONBOARDING.md`. [inference] The template's
    process-group cleanup is POSIX-only and its evaluator has no timeout, so
    on Windows this must be implemented locally.
27. **Rollback also restores the runtime.** After a failed candidate, kill the
    backend process tree, confirm VRAM is released, and restart from the
    last-known-good configuration before the next evaluation. — local design
    choice
28. **Write a pending marker while an evaluation runs** and remove it on
    completion, so an interrupted run is detectable on restart. — Meta-Harness
    template (`pending_eval.json`)

### 9.6 Evaluation integrity

29. **The evaluation directory is immutable during a search, and this is
    enforced.** Hash `meta_harness/eval/` at the start of a run, re-check the
    hash every round, and abort the run on a mismatch. Meta-Harness says to
    keep evaluation code fixed, but its template only asks the proposer not to
    edit the evaluator. — Meta-Harness `ONBOARDING.md` (rule); enforcement by
    hash is a local design choice
30. **An evaluator change starts a new run.** If a gate or metric definition
    changes, re-evaluate the baseline and the current frontier under the new
    evaluator and do not mix scores across evaluator versions. — Meta-Harness
    `ONBOARDING.md` (baselines under the same conditions as candidates); RRSI
    (baselines run in the same evaluation window). Treating it as a new run is
    a local design choice.
31. **Measure the noise band before searching.** Evaluate the unchanged
    baseline several times and derive a tolerance `δ` for each objective. A
    difference within `δ` is a tie. — RRSI Section 3.3. [inference] This
    matters more here than in the papers, because tokens per second on a
    laptop varies with temperature and background load.
32. **Re-run flips before believing them.** A search task whose pass or fail
    outcome differs from the parent's is rerun once, and the change counts
    only if it reproduces. In VERSE half of such changes did not reproduce.
    — VERSE reproduction rule
33. **Reset persistent state between candidates and between splits.** Clear
    the prefix cache, KV cache slots, and any pager index before each
    candidate and before the held-out run. Otherwise `prefix_cache_hit_rate`
    and throughput are contaminated by the previous candidate. — Meta-Harness
    `ONBOARDING.md` (prevent leakage through persistent state; define resets
    between splits). Applying it to these caches is [inference].
34. **Keep the search set small and hard.** Prefer tasks the baseline fails.
    Meta-Harness suggests about 50 full evaluations per run. — Meta-Harness
    Appendix D, tip 2. [inference] At single-digit tokens per second for
    1M-context work, the per-candidate cost should be measured on the baseline
    before the round count is fixed.
35. **Drop saturated cases from the search signal, not from the report.** A
    case that every frontier member in every branch already solves tells the
    proposer nothing. — Mixture of Self-Improving Branches (removal rule).
    [inference] Removing cases changes the denominator, so keep the full-set
    `task_pass_rate` for gates and reporting, and add a minimum subset size,
    which the paper does not provide.

### 9.7 Frontier, gates, and lineages

36. **Dominance.** Candidate A dominates B when A is no worse on every
    objective and strictly better on at least one. — HarnessPro (explicit
    definition); Meta-Harness Section 3 (Pareto dominance, no formula)
37. **Use the noise band inside the dominance test.** "Strictly better" means
    better by more than `δ` for that objective. — local design choice,
    motivated by RRSI's noise band
38. **Hard gates come before frontier membership.** A candidate that fails
    1M needle recall, perplexity delta <= 3%, peak RAM <= 13 GiB, pagefile
    delta == 0, GPU temperature <= 82 C, or raw traces present is excluded
    from the frontier and stays on disk. — local design choice. The structure
    parallels RRSI's admissibility gates.
39. **An unmeasured gate is not a pass.** Record it as `null`. A candidate with
    any unmeasured gate may sit in the search archive but cannot be promoted.
    — local design choice (already stated in `meta_harness/domain_spec.md`)
40. **Apply a baseline floor.** Discard a candidate whose `task_pass_rate` is
    below the baseline's by more than `δ`, however fast it is. — HarnessPro
    (candidates below the seed's validation pass rate are discarded); RRSI
    stability floor (Eq. 5)
41. **Expect the five-objective frontier to be wide.** [inference] With five
    objectives and a few dozen candidates, most candidates are mutually
    non-dominated, so the frontier alone will not rank them. Rules 37 and 40,
    and the selection rule 45, are what keep it usable. Meta-Harness used two
    objectives and HarnessPro two.
42. **Optional cost gate on context growth.** Allow `mean_context_tokens` to
    grow only in proportion to the pass-rate gain: `ΔC <= β0 + β1 * ΔS`, with
    the coefficients fixed before the run. — RRSI Eq. 7
43. **One frontier per (branch, lineage) cell.** Measurements taken under one
    hardware class or one workload are not comparable with another's.
    — local design choice. HarnessPro's shared pool does not transfer, because
    its tiers share one measurement setting [inference].
44. **Only lineages that were actually measured may be promoted.** On the 6 GB
    reference machine, `balanced_6gb` is measured natively. `lite_4gb` can be
    measured only under an enforced VRAM cap, and must be labelled as such.
    `heavy_8gb+` cannot be measured on this machine and must be reported as
    unmeasured, never extrapolated. — local design choice
45. **Pick the promoted point with a rule fixed in advance.** To choose one
    profile from a cell's frontier, normalise the objectives over the gated
    pool and minimise a weighted squared distance to the ideal point, as
    HarnessPro does with `J = α * d_perf^2 + β * d_cost^2` and weights
    `(1, 2)`, `(1, 1)`, `(2, 1)`. — HarnessPro Eqs. 8 and 9. Extending the
    formula from two objectives to five, and the weights for that, are local
    design choices and must be written down before the held-out run.

### 9.8 Held-out protocol

46. **Held-out is evaluated once, at the end, on candidates already chosen.**
    Freeze the selection, then run held-out. — Meta-Harness Section 3 and
    `ONBOARDING.md` (select before viewing test results); HarnessPro (test
    used only after evolution); Mixture paper Section 4.6 (selecting on test
    inflates results)
47. **Keep held-out data outside the tree the proposer can read.** The
    Meta-Harness template says to keep final test data outside the work
    directory. A path check inside the evaluator is what the text-
    classification README calls "operational isolation, not access control."
    — Meta-Harness `template/README.md` and `ONBOARDING.md`. [inference]
    `tasks_heldout.jsonl` currently sits in `meta_harness/eval/` according to
    `domain_spec.md`; moving it out is the stronger form of this rule.
48. **Finalising locks the run.** After the held-out evaluation, write a
    finalisation marker and refuse further search rounds under that run name.
    — Meta-Harness text-classification README
49. **No hyperparameter is tuned on held-out results.** Noise bands, weights,
    budgets, and patience are fixed before the run. — RRSI Appendix E.1
50. **If held-out has been seen, say so.** A run whose held-out set was used
    more than once, or was readable by the proposer, is labelled exploratory.
    — Meta-Harness `ONBOARDING.md`
51. **Build any router from search data only.** If a router maps an input to a
    branch head, it is constructed and tuned on search data and then evaluated
    on held-out once. — Mixture of Self-Improving Branches. [inference] Where
    the workload is already known from the user's mode setting, a static
    mapping is enough and no learned router is needed.

### 9.9 Stopping

52. **Stop a branch after 3 flat rounds.** A round is flat when no candidate
    enters the cell's frontier by more than the noise band. — local design
    choice. The definition of "flat" through `δ` follows RRSI's stall test.
53. **Use the stall for exploration before using it to stop.** In each round
    that follows a flat round, apply rule 18. — RRSI Eq. 13, combined with the
    local stopping rule
54. **Set a hard cap as well.** Fix a maximum round count and a per-candidate
    budget per branch. — Meta-Harness `ONBOARDING.md` (total and per-candidate
    limits); all five sources stop on a fixed budget
55. **Record the stop reason, and make the patience a configuration value.**
    Meta-Harness reports a run whose best candidate came only after six
    consecutive regressions. [inference] A patience of 3 flat rounds can end a
    search before such a late win, so the value should be easy to change and
    its effect visible in the logs. — Meta-Harness Appendix A (observation);
    the rule is a local design choice

### 9.10 Differences from the current `meta_harness/domain_spec.md`

Observed by reading that file only:

- It lists four objectives. The target design adds `prefix_cache_hit_rate`.
- It lists four gates. The target design adds pagefile delta == 0 and raw
  traces present.
- Its "Eval v2 note" records a change to the RAM gate between search rounds.
  Under rule 30, candidates scored before and after that change belong to
  different runs.
- It defines neither workload branches nor hardware lineages.

## 10. Open items

- The Meta-Harness numbers for per-condition iteration counts in the Table 3
  ablation, and the exact rule that selected the reported text-classification
  harness, were not found in the text read.
- The candidates-per-iteration figure differs between the paper's Section 4.1
  (two) and the repository skill (three).
- Meta-Harness Appendix D gives 88 problems as the math-retrieval search-set
  size, while Section 4.2 was read as a 250-problem search set. Not reconciled.
- RRSI's abstract cites 30% fewer policy tokens than unregularised evolution;
  Table 2 as read gives 2.42 against 3.80 million tokens per trial. The two
  were not reconciled.
- VERSE's abstract cites 29.3% for the strongest out-of-distribution baseline;
  the table rows as read did not obviously match. Not reconciled.
- The last 33,632 characters of the VERSE HTML page were not read.
- No source code of RRSI, HarnessPro, or VERSE was read. Everything about them
  comes from the papers.

## 2026-12-21: 7-stage branch rounds (doom-scientist)

`python -m meta_harness.mh_loop --branches` now runs one record per (round, branch) with the stages Frame, Observe,
Define, Design, Run, Analyze, Evolve, written to `meta_harness/round_NNN/<branch>/stages.json` for the branches
`coding_long_horizon`, `research_1m_retrieval` and `chat_fast_tools`. Frame routes a probe request through
`branch_router` before anything runs and starts from that branch's best candidate. Observe reads every raw trace line in
full (plain reads, nothing summarized) and only counts them. Define states the hypothesis and prediction before the run.
Design is one knob (edit budget 1). Run needs a pre-flight pass (free RAM >= 8 GiB, GPU memory ~0), validator, pytest,
and 3 evals each for the candidate and the parent. Analyze compares medians inside a +/-20% host-noise band (pass rate is
compared absolutely) and checks the gates: needle/ppl via cached engine-level artifacts, RAM peak <= 13 GiB, GPU temp
<= 82 C, pagefile delta 0. Evolve keeps only a beyond-noise improvement; everything else is moved to `rolled_back/` with its
evidence. A branch stops after 3 flat rounds; all branches stop at the wall-clock budget (120 min) or on a blocked pre-flight.
Tests: `tests/test_mh_loop_stages.py` (10 tests, fake evaluator, no model).

Result of this sitting: no optimization round could run. Free host RAM stayed at 3.2-4.2 GiB (floor 8 GiB; the cand_0015
server measured 8.5 GiB RSS and the pagefile was already ~7.5 GB used), so `round_004` records all three branches as
BLOCKED with those numbers and no candidate was created or measured. The first-round proposals are on disk
(`round_004/*/stages.json`): coding and chat raise `max_tokens` 128 -> 256 because 2 of 9 request lines in
`cand_0015_backend-mantissa` traces stopped at the 128 cap; research changes `pager_budget_tokens` 4096 -> 8192 from
`cand_0012`. These are untested hypotheses, not results. `round_003` is an earlier BLOCKED record whose proposals were
superseded by a fix to the `max_tokens` direction rule.

Held-out: `eval/tasks_heldout2.jsonl` (2 tasks) was NOT evaluated and remains unspent, because no real backend was safely
loadable and the listener on 8088 was the model-less UI gateway. Two tasks could not support a significance claim anyway.
Nothing is promoted; `pareto.json` is unchanged.

### Live attempt after Comet was closed (2026-12-21)

Start floor lowered to 6.5 GiB free; `mh_loop` gained live aborts (pagefile growth, available RAM < 1 GiB, GPU temp > 82 C)
and `--server-up`. With 7.4 GiB free and GPU 0 MiB a real llama-server (project serve flags, ctx 32768, port 8099) was
started and the branch rounds launched (`round_005`). Right after load free RAM was 3.4 GiB and the server working set 6.9 GiB.
coding_long_horizon aborted on the first parent re-run (pagefile +38.6 MiB, min available 1.01 GiB, max 58.1 C);
research_1m_retrieval aborted on its first parent re-run (available RAM 0.93 GiB < 1 GiB, pagefile delta 0, 58.0 C);
chat_fast_tools was blocked (0.94 GiB free). 70 s elapsed, no eval finished, so there are no medians and no Pareto
deltas. The server was stopped (host back to 7.4 GiB free). The held-out set (2 tasks) was not spent: `release_eval` has no
live guard and the same memory edge applies. Under these safety limits the 3-run protocol cannot complete on this host
with the model loaded; it needs either a lower floor accepted by the user or a smaller resident footprint.
