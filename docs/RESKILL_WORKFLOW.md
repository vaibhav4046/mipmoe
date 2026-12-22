# ReSkill workflow in MipMoE

Two ideas are combined:

1. **Declarative skill packaging.** `skills/skills.json` names the three engineering
   playbooks; any agent (OpenCode, Claude Code, Cursor, Hermes) can load the same
   `SKILL.md` files. This mirrors the npm-style `skills.json` pattern.

2. **Closed-loop co-evolution.** `scripts/reskill_loop.py` runs
   `tests/self_healing_eval.py`, reads `eval_outputs/eval_report.json`, and on any
   failure:
   - snapshots the active `mipmoe-self-heal-eval/SKILL.md` into `skills/.versions/`,
   - appends a guardrail derived from the actual Chromium error trace,
   - re-runs all three app benchmarks,
   - promotes on 100% pass, rolls forward/prints the report otherwise.

This turns a one-off generation failure into a permanent, versioned rule — the same
spirit as RL-in-the-loop skill creation, without needing to fine-tune model weights.

Note: the loop tests *code generation quality* of the connected backend. With the
mock fixture it proves the loop mechanics; with a real local model it measures that
model's ability to produce zero-error single-file apps.
