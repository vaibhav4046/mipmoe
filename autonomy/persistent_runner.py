"""Serialized single-model 24/7 persistent autonomy state machine.

One loaded Qwen4 instance is cycled through Architect -> Implementer ->
Verifier -> Design Critic -> Fixer by reusing a warm prefix cache; roles are a
system-prompt switch, never a second model process. Context is compacted into
the atomic ledger each iteration so multi-hour runs stay inside 16K-64K.

Default step calls the OpenAI-compatible gateway. A ``step_fn`` can be injected
for deterministic smoke tests with no model and no GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):  # running as `python autonomy/persistent_runner.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autonomy.task_ledger import TaskLedger

ROLES = ("Architect", "Implementer", "Verifier", "DesignCritic", "Fixer")
API_URL = os.environ.get("MIPMOE_API_URL", "http://127.0.0.1:8080/v1/chat/completions")
MODEL_ID = os.environ.get("MIPMOE_ACTIVE_MODEL", "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS")

StepFn = Callable[[int, str, dict[str, Any]], dict[str, Any]]


def model_step(iteration: int, role: str, ledger: dict[str, Any]) -> dict[str, Any]:
    """One role turn against the warm gateway. Keeps prompts compact."""
    import httpx

    compact = {
        "goal": ledger.get("goal"),
        "iteration": iteration,
        "best_score": ledger.get("best_score"),
        "tried": ledger.get("tried_hypotheses", [])[-5:],
        "failures": ledger.get("failures", [])[-3:],
    }
    response = httpx.post(
        API_URL,
        json={
            "model": MODEL_ID,
            "messages": [
                {"role": "system", "content": f"You are the {role} in a serialized MipMoE autonomy loop."},
                {"role": "user", "content": json.dumps(compact)},
            ],
            "temperature": 0.4,
            "max_tokens": 512,
        },
        timeout=120,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    return {"role": role, "output": content, "score": float(ledger.get("best_score", 0.0))}


def run_loop(
    goal: str,
    workspace: str | Path,
    max_hours: float = 24.0,
    max_iterations: int = 10_000,
    step_fn: StepFn | None = None,
) -> dict[str, Any]:
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    ledger = TaskLedger.load_or_create(workspace / "task_ledger.json", goal, max_hours)
    step = step_fn or model_step
    started = time.time()
    iterations_run = 0

    while iterations_run < max_iterations:
        if time.time() - started > max_hours * 3600:
            ledger.finish("time_limit")
            break
        i = ledger.begin_iteration()
        iterations_run = i
        role = ROLES[(i - 1) % len(ROLES)]
        hypothesis = f"{role}:iter{i}"
        ledger.record_hypothesis(hypothesis)
        try:
            result = step(i, role, ledger.data)
        except Exception as exc:
            ledger.record_failure({"iteration": i, "role": role, "error": str(exc)})
            continue
        if not isinstance(result, dict):
            ledger.record_failure({"iteration": i, "role": role, "error": "step_fn must return dict"})
            continue
        score = float(result.get("score", 0.0))
        ledger.record_score(score)
        for artifact in result.get("artifacts", []):
            ledger.record_artifact(str(artifact))
        if result.get("done"):
            ledger.finish("completed")
            break
        if result.get("failure"):
            ledger.record_failure({"iteration": i, "role": role, "detail": result["failure"]})

    if ledger.data.get("status") == "running":
        ledger.finish("iteration_limit")
    return {"summary": ledger.summary(), "iterations_run": iterations_run}


def main() -> int:
    parser = argparse.ArgumentParser(description="Serialized persistent MipMoE autonomy runner")
    parser.add_argument("--goal", required=True)
    parser.add_argument("--workspace", default="autonomy_runs")
    parser.add_argument("--max-hours", type=float, default=24.0)
    parser.add_argument("--max-iterations", type=int, default=10_000)
    parser.add_argument("--dry-run", action="store_true", help="use a no-op step, no model calls")
    args = parser.parse_args()

    step = None
    if args.dry_run:
        step = lambda i, role, ledger: {"role": role, "output": "dry-run", "score": 0.0}
    result = run_loop(
        args.goal, args.workspace, args.max_hours,
        min(args.max_iterations, 2) if args.dry_run else args.max_iterations,
        step_fn=step,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
