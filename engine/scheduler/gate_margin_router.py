"""Portable prototype: confidence-gated resident routing for MoE experts.

This is the MipMoE-side prototype of the routing idea intended for Strata's
`STRATA_ROUTE_RESIDENT` hook. It does not modify Strata; see
`docs/STRATA_PORT_PLAN.md` for the exact C++ port points.

Rule:
  * Let g_cold be the gate of the best non-resident expert and g_res the gate of
    the best VRAM-resident expert. If (g_cold - g_res) < delta, the ranking is
    uncertain and we keep execution on the VRAM-resident expert (reroute).
  * If a low-rank ("tail") expert carries unusually high gate mass (entropy
    spike), keep it exact on CPU instead of approximating it on GPU.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple


@dataclass
class RoutingDecision:
    expert_id: int
    action: str  # "resident", "reroute_vram", "keep_exact_cpu", "cold_exact"
    gate_weight: float


class GateMarginRouter:
    def __init__(
        self,
        delta: float = 0.05,
        entropy_spike_factor: float = 1.35,
        tail_start_rank: int = 4,
    ) -> None:
        if delta < 0:
            raise ValueError("delta must be non-negative")
        self.delta = delta
        self.entropy_spike_factor = entropy_spike_factor
        self.tail_start_rank = tail_start_rank
        self.stats = {"reroutes": 0, "exact_keeps": 0, "tokens": 0}

    def reset(self) -> None:
        self.stats = {"reroutes": 0, "exact_keeps": 0, "tokens": 0}

    @staticmethod
    def normalized_entropy(gates: Iterable[float]) -> float:
        values = [max(0.0, float(g)) for g in gates]
        total = sum(values)
        if total <= 0:
            return 0.0
        entropy = -sum((g / total) * math.log(g / total) for g in values if g > 0)
        return entropy / math.log(len(values)) if len(values) > 1 else 0.0

    def decide(
        self,
        gates: Dict[int, float],
        resident_ids: Iterable[int],
        baseline_entropy: float | None = None,
    ) -> list[RoutingDecision]:
        ordered = sorted(gates.items(), key=lambda kv: kv[1], reverse=True)
        resident = set(resident_ids)
        total = sum(max(0.0, g) for _, g in ordered)
        if total <= 0:
            return [RoutingDecision(eid, "resident" if eid in resident else "cold_exact", g)
                    for eid, g in ordered]

        entropy = self.normalized_entropy(g for _, g in ordered)
        spike = baseline_entropy is not None and entropy > baseline_entropy * self.entropy_spike_factor

        best_resident = next(((eid, g) for eid, g in ordered if eid in resident), None)
        best_cold = next(((eid, g) for eid, g in ordered if eid not in resident), None)

        out: list[RoutingDecision] = []
        for rank, (eid, gate) in enumerate(ordered):
            if eid in resident:
                action = "resident"
            elif best_resident is not None and (
                best_cold is None or (gate - best_resident[1]) < self.delta
            ):
                action = "reroute_vram"
                self.stats["reroutes"] += 1
            elif spike and rank >= self.tail_start_rank and gate > 0.5 * total / len(ordered):
                action = "keep_exact_cpu"
                self.stats["exact_keeps"] += 1
            else:
                action = "cold_exact"
            out.append(RoutingDecision(eid, action, gate))
        self.stats["tokens"] += 1
        return out

    def summary(self) -> dict:
        return {
            **self.stats,
            "delta": self.delta,
            "entropy_spike_factor": self.entropy_spike_factor,
            "tail_start_rank": self.tail_start_rank,
        }
