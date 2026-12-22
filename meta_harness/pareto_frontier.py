"""Pareto frontier over evaluated meta-harness candidates.

Reads candidates/*/metrics.json, drops every candidate that fails a measured
gate, and keeps the non-dominated set over:

  task_pass_rate        (max)
  single_stream_tok_s   (max)
  swarm_aggregate_tok_s (max)
  mean_context_tokens   (min)

Unmeasured values (null) never dominate and never block a candidate: a gate or
metric that this host cannot measure is reported as such instead of guessed.

The output also carries a top-level ``branches`` key: one winner per workload
branch (coding_long_horizon, research_1m_retrieval, chat_fast_tools), chosen from
the gated frontier by a fixed lexicographic order over measured metrics. The
search tasks are not split by workload, so the branch orders are routing
heuristics over measured numbers, not per-workload measurements; each entry says
so. ``branch_router.py`` reads this key.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

OBJECTIVES = (
    "task_pass_rate",
    "single_stream_tok_s",
    "swarm_aggregate_tok_s",
    "mean_context_tokens",
)
MINIMIZE = {"mean_context_tokens"}

# Branch -> objectives in priority order (direction from MINIMIZE). Pool = frontier.
BRANCH_ORDERS = {
    "coding_long_horizon": ("task_pass_rate", "single_stream_tok_s", "mean_context_tokens"),
    "research_1m_retrieval": ("task_pass_rate", "swarm_aggregate_tok_s", "mean_context_tokens"),
    "chat_fast_tools": ("single_stream_tok_s", "task_pass_rate", "mean_context_tokens"),
}
BRANCH_SCOPE = (
    "winner over the gated frontier by the listed metric order; tasks_search.jsonl is not "
    "split by workload, so this ranks measured metrics and is not a per-workload measurement"
)


def load_metrics(candidates_dir: str | Path) -> dict[str, dict]:
    metrics = {}
    for path in sorted(Path(candidates_dir).glob("*/metrics.json")):
        try:
            metrics[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            metrics[path.parent.name] = {"error": f"invalid metrics.json: {exc}"}
    return metrics


def gate_failures(metrics: dict) -> list[str]:
    """Reasons this candidate is out, from measured gates only."""
    failures = []
    if metrics.get("error"):
        failures.append(str(metrics["error"]))
    for name, gate in (metrics.get("gates") or {}).items():
        if isinstance(gate, dict) and gate.get("pass") is False:
            failures.append(f"gate {name} failed (value={gate.get('value')})")
    if metrics.get("gate_pass") is False and not failures:
        unmeasured = metrics.get("unmeasured_gates")
        failures.append(
            f"gate_pass is false (unverified gates: {', '.join(unmeasured)})"
            if unmeasured
            else "gate_pass is false"
        )
    return failures


def _value(metrics: dict, objective: str) -> float | None:
    value = metrics.get(objective)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def dominates(a: dict, b: dict) -> bool:
    """True when a is no worse than b everywhere and better somewhere."""
    strictly_better = False
    for objective in OBJECTIVES:
        va, vb = _value(a, objective), _value(b, objective)
        if va is None or vb is None:
            continue
        sign = -1.0 if objective in MINIMIZE else 1.0
        if va * sign < vb * sign:
            return False
        if va * sign > vb * sign:
            strictly_better = True
    return strictly_better


def _branch_key(metrics: dict, order: tuple[str, ...], name: str) -> tuple:
    """Sort key: best first; an unmeasured value sorts after every measured one."""
    key = []
    for objective in order:
        value = _value(metrics, objective)
        sign = 1.0 if objective in MINIMIZE else -1.0
        key.append((value is None, sign * value if value is not None else 0.0))
    return (*key, name)


def _candidate_config(candidates_dir: Path, name: str) -> dict | None:
    try:
        config = json.loads((candidates_dir / name / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return config if isinstance(config, dict) else None


def branch_winners(gated: dict[str, dict], frontier: list[str], candidates_dir: Path) -> dict:
    """One measured winner per branch from the frontier; a branch with none is omitted."""
    winners = {}
    for branch, order in BRANCH_ORDERS.items():
        pool = [name for name in frontier if _value(gated[name], order[0]) is not None]
        if not pool:
            continue
        name = min(pool, key=lambda item: _branch_key(gated[item], order, item))
        entry = {
            "candidate": name,
            "metrics": {objective: gated[name].get(objective) for objective in OBJECTIVES},
            "selection": {"pool": "frontier", "order": list(order)},
            "scope": BRANCH_SCOPE,
            "unverified_gates": sorted(
                gate_name
                for gate_name, gate in (gated[name].get("gates") or {}).items()
                if isinstance(gate, dict) and gate.get("pass") is None
            ),
        }
        config = _candidate_config(candidates_dir, name)
        if config is not None:
            entry["config"] = config
        winners[branch] = entry
    return winners


def build_frontier(candidates_dir: str | Path) -> dict:
    """Return the gated non-dominated set plus the drop log."""
    metrics = load_metrics(candidates_dir)
    gated = {}
    dropped = []
    for name, candidate_metrics in metrics.items():
        failures = gate_failures(candidate_metrics)
        if failures:
            dropped.append({"candidate": name, "reason": "; ".join(failures)})
        elif all(_value(candidate_metrics, objective) is None for objective in OBJECTIVES):
            dropped.append({"candidate": name, "reason": "no measured metrics"})
        else:
            gated[name] = candidate_metrics
    frontier = []
    for name, candidate_metrics in gated.items():
        if not any(
            dominates(other_metrics, candidate_metrics)
            for other_name, other_metrics in gated.items()
            if other_name != name
        ):
            frontier.append(name)
    frontier.sort()
    for name, candidate_metrics in gated.items():
        if name in frontier:
            continue
        dominator = sorted(
            other_name
            for other_name, other_metrics in gated.items()
            if other_name != name and dominates(other_metrics, candidate_metrics)
        )[0]
        dropped.append({"candidate": name, "reason": f"dominated by {dominator}"})
    return {
        "objectives": [
            {"name": objective, "direction": "min" if objective in MINIMIZE else "max"}
            for objective in OBJECTIVES
        ],
        "frontier": [
            {
                "candidate": name,
                "metrics": {objective: gated[name].get(objective) for objective in OBJECTIVES},
            }
            for name in frontier
        ],
        "dropped": dropped,
        "branches": branch_winners(gated, frontier, Path(candidates_dir)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the meta-harness Pareto frontier.")
    parser.add_argument(
        "--candidates-dir",
        default=str(Path(__file__).resolve().parent / "candidates"),
        help="directory containing candidate subdirectories",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="output pareto.json (default: <candidates-dir>/../pareto.json)",
    )
    args = parser.parse_args(argv)
    candidates_dir = Path(args.candidates_dir)
    frontier = build_frontier(candidates_dir)
    out_path = Path(args.out) if args.out else candidates_dir.parent / "pareto.json"
    out_path.write_text(json.dumps(frontier, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(
        f"pareto: {len(frontier['frontier'])} kept, {len(frontier['dropped'])} dropped -> {out_path}"
    )
    for item in frontier["frontier"]:
        print(f"  keep {item['candidate']}: {json.dumps(item['metrics'])}")
    for item in frontier["dropped"]:
        print(f"  drop {item['candidate']}: {item['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
