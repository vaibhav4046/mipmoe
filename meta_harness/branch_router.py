"""Pre-execution workload router: request -> branch -> that branch's best config.

A request is classified with the existing deterministic classifier in
``apex_harness.router`` (no model call) and mapped onto one of three branches:

  coding   -> coding_long_horizon
  research -> research_1m_retrieval
  chat     -> chat_fast_tools

The branch's configuration is read from ``meta_harness/pareto.json``. A
per-branch entry is looked up as::

    {"branches": {"<branch>": {"candidate": "<name>", "config": {...}}}}

(or ``"<branch>": "<name>"`` as shorthand for a candidate without inline config)

where ``config`` holds harness knobs (``backend``, ``max_tokens``,
``pager_budget_tokens``, ``swarm_slots``, ``routing``). With ``candidate`` but
no ``config`` the knobs come from ``candidates/<name>/config.json`` next to
the pareto file. ``pareto_frontier.py`` writes that ``branches`` key (one winner per
branch, chosen from the gated frontier over measured metrics, with the inline
``config``). When the file or a branch entry is missing or unusable the router
returns ``DEFAULT_CONFIGS[branch]`` and says so in ``config_source`` and
``fallback_reason``. The defaults are unmeasured starting points inside the
knob space of ``domain_spec.md``, not tuned results.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from apex_harness import router

WORKLOAD_BRANCHES = {
    "coding": "coding_long_horizon",
    "research": "research_1m_retrieval",
    "chat": "chat_fast_tools",
}
BRANCHES = tuple(WORKLOAD_BRANCHES.values())
DEFAULT_PARETO_PATH = Path(__file__).with_name("pareto.json")
DEFAULT_CONFIGS: dict[str, dict] = {
    "coding_long_horizon": {
        "backend": "llama", "max_tokens": 256, "pager_budget_tokens": 16384,
        "swarm_slots": 2, "routing": "psr", "context_mode": "virtual-1m",
    },
    "research_1m_retrieval": {
        "backend": "llama", "max_tokens": 256, "pager_budget_tokens": 16384,
        "swarm_slots": 4, "routing": "psr", "context_mode": "virtual-1m",
    },
    "chat_fast_tools": {
        "backend": "llama", "max_tokens": 128, "pager_budget_tokens": 2048,
        "swarm_slots": 2, "routing": "none", "context_mode": "virtual-1m",
    },
}
# A candidate is one directory name; "..", separators and drive letters never match.
_CANDIDATE_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_DECIDING = (
    "coding_score", "research_score", "code_fences", "file_paths", "code_tools",
    "has_diff", "strong_terms", "soft_terms", "long_document", "question", "chars",
)


def _rule(workload: str, features: dict) -> str:
    coding, research = features["coding_score"], features["research_score"]
    if workload == "coding":
        return f"coding_score {coding} >= 2 and >= research_score {research}"
    if workload == "research":
        return f"research_score {research} >= 2 and coding_score {coding} did not win"
    return f"coding_score {coding} and research_score {research} are both below 2"


def branch_config(branch: str, pareto_path: str | Path | None = None) -> dict:
    """Best known config for a branch, or the documented default with the reason."""
    if branch not in DEFAULT_CONFIGS:
        raise ValueError(f"unknown branch: {branch!r} (choose from {', '.join(BRANCHES)})")
    path = Path(pareto_path) if pareto_path is not None else DEFAULT_PARETO_PATH
    default = dict(DEFAULT_CONFIGS[branch])

    def fallback(reason: str) -> dict:
        return {"config": default, "config_source": "default", "candidate": None,
                "fallback_reason": reason}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return fallback(f"{path.name} unreadable: {type(exc).__name__}")
    if not isinstance(data, dict):
        return fallback(f"{path.name} is not a JSON object")
    branches = data.get("branches")
    entry = branches.get(branch) if isinstance(branches, dict) else None
    if isinstance(entry, str):  # shorthand: just the candidate name
        entry = {"candidate": entry}
    if not isinstance(entry, dict):
        return fallback(
            f"{path.name} has no per-branch entry branches.{branch} "
            f"(top-level keys: {', '.join(sorted(map(str, data)))})"
        )
    candidate = entry.get("candidate")
    config = entry.get("config")
    source = f"{path.name}:branches.{branch}"
    if not isinstance(config, dict) and isinstance(candidate, str) and _CANDIDATE_RE.match(candidate):
        try:
            config = json.loads(
                (path.parent / "candidates" / candidate / "config.json").read_text(encoding="utf-8")
            )
            source = f"candidates/{candidate}/config.json via {source}"
        except (OSError, ValueError):
            config = None
    if not isinstance(config, dict):
        return fallback(f"{source} has no usable config")
    return {"config": {**default, **config}, "config_source": source,
            "candidate": candidate if isinstance(candidate, str) else None,
            "fallback_reason": None}


def route_request(messages: list[dict] | str, pareto_path: str | Path | None = None) -> dict:
    """Classify a request into a branch and return its config with the evidence."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    features = router.features(messages)
    workload = router.classify(messages)
    branch = WORKLOAD_BRANCHES[workload]
    return {
        "branch": branch,
        "workload": workload,
        "rule": _rule(workload, features),
        "features": {name: features[name] for name in _DECIDING},
        "ctx_tokens_estimate": router.estimate_tokens(messages),
        **branch_config(branch, pareto_path),
    }
