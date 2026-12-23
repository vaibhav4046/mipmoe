"""Tier router: complexity -> tier -> model, with verifier-driven escalation and de-escalation.

Complexity comes from ``apex_harness.workflows.neuro_router.route_task`` (reused, not
re-implemented). Mapping: fast -> light, deep -> mid, swarm / chief_of_staff -> heavy.
The pool never sends work off-device: ``chief_of_staff`` is capped at heavy-local.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from ..workflows.neuro_router import route_task
from .catalog import DISCLAIMER, FIT_RANK, TIERS, FitResult, PoolModel, Profile, fits_for

ROUTE_TO_TIER = {"fast": "light", "deep": "mid", "swarm": "heavy", "chief_of_staff": "heavy"}


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str = ""


def verify_json(text: str) -> Verdict:
    try:
        json.loads(text)
        return Verdict(True)
    except (ValueError, TypeError) as exc:
        return Verdict(False, f"invalid JSON: {exc}")


def verify_exit_code(code: int, what: str = "tests") -> Verdict:
    return Verdict(code == 0, "" if code == 0 else f"{what} failed (exit {code})")


def pick_model(models: list[PoolModel], profile: Profile, tier: str) -> tuple[PoolModel, FitResult] | None:
    """Best model in a tier: best fit class first, then measured speed (fastest), then smaller size.

    Unmeasured models (``tok_s is None``) are ranked after measured ones and never by speed.
    """
    pool = [(m, f) for m, f in fits_for(models, profile) if m.tier == tier and m.kind == "base"]
    if not pool:
        return None
    pool.sort(key=lambda mf: (
        FIT_RANK[mf[1].fit_class], 0 if mf[0].speed_measured else 1, -(mf[0].tok_s or 0.0), mf[1].size_gib, mf[0].id,
    ))
    return pool[0]


def speed_ranking(models: list[PoolModel], profile: Profile, tier: str) -> dict:
    fitted = [(m, f) for m, f in fits_for(models, profile) if m.tier == tier and m.kind == "base"]
    measured = sorted((m for m, _ in fitted if m.speed_measured), key=lambda m: -m.tok_s)
    return {"ranked": [{"id": m.id, "tok_s": m.tok_s, "source": m.speed_source} for m in measured],
            "excluded_unmeasured": sorted(m.id for m, _ in fitted if not m.speed_measured)}


def estimate(model: PoolModel, out_tokens: int) -> dict:
    """Cost/latency ESTIMATE. Latency exists only from a measured tok/s; compute is 2*active_params*tokens FLOPs."""
    flops = None if model.active_params_b is None else 2.0 * model.active_params_b * 1e9 * out_tokens
    latency = None if model.tok_s is None else round(out_tokens / model.tok_s, 1)
    return {
        "label": "ESTIMATE",
        "out_tokens": out_tokens,
        "decode_gflop": None if flops is None else round(flops / 1e9, 1),
        "latency_s": latency,
        "latency_basis": (f"{model.tok_s} tok/s measured ({model.speed_source}): {model.speed_note}" if latency is not None
                          else "no measured speed for this model; latency not estimated"),
        "marginal_money_cost": "none (local); electricity not estimated",
    }


class TierController:
    """Carries escalation across tasks: a failure raises the tier offset, a run of passes lowers it again."""

    def __init__(self, deescalate_after: int = 3) -> None:
        self.deescalate_after = deescalate_after
        self.offset = 0
        self._streak = 0

    def tier_for(self, base_tier: str) -> str:
        return TIERS[min(len(TIERS) - 1, TIERS.index(base_tier) + self.offset)]

    def record(self, ok: bool) -> None:
        if not ok:
            self.offset, self._streak = min(len(TIERS) - 1, self.offset + 1), 0
            return
        self._streak += 1
        if self._streak >= self.deescalate_after and self.offset > 0:
            self.offset, self._streak = self.offset - 1, 0


def route(task: str, models: list[PoolModel], profile: Profile, *, out_tokens: int = 512,
          controller: TierController | None = None, tools: list | None = None) -> dict:
    decision = route_task([{"role": "user", "content": task}], tools, allow_chief_of_staff=False)
    base = ROUTE_TO_TIER[decision.route]
    tier = controller.tier_for(base) if controller else base
    warnings: list[str] = []
    chosen = None
    for candidate in TIERS[TIERS.index(tier):] + TIERS[:TIERS.index(tier)][::-1]:  # prefer going up, then down
        chosen = pick_model(models, profile, candidate)
        if chosen:
            if candidate != tier:
                warnings.append(f"no model in tier {tier} fits {profile.name}; used tier {candidate}")
            tier = candidate
            break
    result = {"task_route": decision.to_dict(), "base_tier": base, "tier": tier, "profile": profile.name,
              "speed_ranking": speed_ranking(models, profile, tier), "warnings": warnings, "disclaimer": DISCLAIMER}
    if not chosen:
        return {**result, "model": None, "warnings": [*warnings, "no model in the registry has a variant for this profile"]}
    model, fit = chosen
    if fit.fit_class == "ssd-paged":
        warnings.append("best fit is ssd-paged (memory-mapped from SSD, slowest class)"
                        + ("" if model.speed_measured else "; no measured speed"))
    return {**result, "model": {"id": model.id, "variant": fit.variant, "size_gib": fit.size_gib, "fit_class": fit.fit_class,
                                "fit_basis": fit.basis, "artifact": fit.artifact, "tok_s": model.tok_s},
            "estimate": estimate(model, out_tokens), "warnings": warnings}


def run_with_escalation(task: str, models: list[PoolModel], profile: Profile, run: Callable[[str, str, str], str],
                        verify: Callable[[str], Verdict], *, controller: TierController | None = None) -> dict:
    """Run on the routed tier; on verifier failure retry one tier up, until heavy. No cloud fallback.

    ``run(model_id, variant, task) -> output``. Returns every attempt so the caller can audit the ladder.
    """
    plan = route(task, models, profile, controller=controller)
    attempts: list[dict] = []
    if plan["model"] is None:
        return {"ok": False, "attempts": attempts, "plan": plan}
    tier = plan["tier"]
    while True:
        picked = pick_model(models, profile, tier)
        if picked:
            model, fit = picked
            verdict = verify(run(model.id, fit.variant, task))
            attempts.append({"tier": tier, "model": model.id, "ok": verdict.ok, "reason": verdict.reason})
            if controller:
                controller.record(verdict.ok)
            if verdict.ok:
                return {"ok": True, "attempts": attempts, "plan": plan}
        if tier == TIERS[-1]:
            return {"ok": False, "attempts": attempts, "plan": plan}
        tier = TIERS[TIERS.index(tier) + 1]
