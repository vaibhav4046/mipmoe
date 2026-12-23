"""System 1 -> System 2 neuro-router.

A continuous complexity score in [0, 1] picks how much machinery a request
gets:

  fast            single pass on the local model, thinking off (System 1)
  deep            single local stream, thinking on, larger budget (System 2)
  swarm           PolyStrata swarm: decompose, run slots in parallel
  chief_of_staff  hybrid: the Inverted MCP hands the plan to a frontier model.
                  Opt-in only, and ALWAYS flagged ``requires_approval`` because
                  it leaves the machine (CLAUDE.md safety law).

Score = 0.25 length + 0.25 multi-file + 0.20 ambiguity + 0.15 tool count
        + 0.15 low-confidence signal, each feature scaled to [0, 1].
``low_confidence`` is an optional caller-supplied 0..1 signal (for example
1 - the gate margin of a previous attempt); absent means 0, never a guess.
Weights and thresholds are plain dataclass fields so they can be tuned
against ``benchmarks/``; they are heuristics, not measured optima.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .. import router as base

ROUTES = ("fast", "deep", "swarm", "chief_of_staff")
_HEDGES = re.compile(
    r"\b(maybe|perhaps|somehow|not sure|figure out|any ?way|something like|or so|"
    r"whatever|etc|unclear|investigate|explore|best way|should i|what if)\b",
    re.IGNORECASE,
)
_WEIGHTS = {"length": 0.25, "files": 0.25, "ambiguity": 0.20, "tools": 0.15, "low_confidence": 0.15}


@dataclass(frozen=True)
class RouterConfig:
    deep_at: float = 0.25
    swarm_at: float = 0.55
    chief_at: float = 0.80
    length_tokens: int = 8000  # prompt size that saturates the length feature
    files: int = 6
    tools: int = 10
    hedges: int = 5
    weights: dict = field(default_factory=lambda: dict(_WEIGHTS))


@dataclass(frozen=True)
class RouteDecision:
    route: str
    score: float
    features: dict
    reason: str
    thinking: bool
    parallel: bool
    requires_approval: bool

    def to_dict(self) -> dict:
        return {
            "route": self.route, "score": self.score, "features": self.features,
            "reason": self.reason, "thinking": self.thinking, "parallel": self.parallel,
            "requires_approval": self.requires_approval,
        }


def _unit(value: float) -> float:
    return max(0.0, min(1.0, value))


def complexity_features(
    messages: list[dict], tools: list | None = None, low_confidence: float | None = None,
    config: RouterConfig | None = None,
) -> dict:
    cfg = config or RouterConfig()
    text = base.message_text(messages)
    paths = len(set(base._FILE_PATH_RE.findall(text)))
    hedges = len(_HEDGES.findall(text)) + text.count("?") // 2
    return {
        "length": _unit(base.estimate_tokens(messages) / cfg.length_tokens),
        "files": _unit(paths / cfg.files),
        "ambiguity": _unit(hedges / cfg.hedges),
        "tools": _unit(len(tools or []) / cfg.tools),
        "low_confidence": _unit(low_confidence or 0.0),
    }


def score(features: dict, config: RouterConfig | None = None) -> float:
    weights = (config or RouterConfig()).weights
    return round(_unit(sum(weights[k] * features[k] for k in weights)), 4)


def route_task(
    messages: list[dict], tools: list | None = None, *, low_confidence: float | None = None,
    allow_chief_of_staff: bool = False, config: RouterConfig | None = None,
) -> RouteDecision:
    cfg = config or RouterConfig()
    feats = complexity_features(messages, tools, low_confidence, cfg)
    value = score(feats, cfg)
    if value >= cfg.chief_at and allow_chief_of_staff:
        route, why = "chief_of_staff", "score above hybrid threshold and hybrid is opted in"
    elif value >= cfg.swarm_at:
        route, why = "swarm", "score above swarm threshold"
        if value >= cfg.chief_at:
            why += " (hybrid not opted in, staying local)"
    elif value >= cfg.deep_at:
        route, why = "deep", "score above deep-reasoning threshold"
    else:
        route, why = "fast", "low complexity: single pass"
    top = max(feats, key=feats.get)
    return RouteDecision(
        route, value, feats, f"{why}; dominant feature: {top}",
        thinking=route != "fast", parallel=route == "swarm",
        requires_approval=route == "chief_of_staff",
    )


def dispatch(decision: RouteDecision, handlers: dict, *, approved: bool = False):
    """Call ``handlers[route]()``. A hybrid route without approval is refused."""
    if decision.requires_approval and not approved:
        raise PermissionError("chief_of_staff sends work off-device: approval_required=True, no approval given")
    return handlers[decision.route]()
