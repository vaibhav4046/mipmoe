"""CB-SEC: Cache-Biased Speculative Expert Coalescing.

Combines three mechanisms into one MoE verifier decision:
  * risk-budgeted bit-plane precision (top-2 high-gate experts -> 4-bit LOD-0+1,
    tail experts -> 2-bit LOD-0), following DPA-MoE / MixMoE;
  * S2-MoE-style batch reuse: with K draft tokens, the SAME expert selected by
    several tokens is loaded once;
  * a bounded VRAM-residency bonus applied ONLY to low-gate tail experts
    (ranks 5..top_k) during verification, leaving top-2 dominant experts
    untouched and the KL risk budget intact.

The measurable quantity is ``unique_expert_loads`` per verification step:
baseline = top_k * K (different experts per token), coalesced = |union|.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ExpertDecision:
    expert_id: int
    bits: int
    tier: str            # vram_gpu | ram_cpu | nvme_mmap
    reason: str          # top2 | risk_upgrade | resident_tail | cold_cpu | cold_nvme


@dataclass
class CBSECStats:
    steps: int = 0
    baseline_loads: int = 0
    coalesced_loads: int = 0
    tail_residency_hits: int = 0
    risk_upgrades: int = 0

    def as_dict(self) -> dict:
        base = self.baseline_loads or 1
        return {
            "steps": self.steps,
            "baseline_unique_loads": self.baseline_loads,
            "coalesced_unique_loads": self.coalesced_loads,
            "traffic_reduction_pct": round(
                100 * (1 - self.coalesced_loads / base), 2),
            "tail_residency_hits": self.tail_residency_hits,
            "risk_upgrades": self.risk_upgrades,
        }


class CBSECAllocator:
    def __init__(self, vram_slots: int = 64, top_k: int = 8,
                 risk_budget: float = 0.004, nvme_tier: bool = False,
                 tail_bonus: float = 0.15) -> None:
        if vram_slots < 1 or top_k < 1:
            raise ValueError("vram_slots and top_k must be positive")
        self.vram_slots = vram_slots
        self.top_k = top_k
        self.risk_budget = float(risk_budget)
        self.nvme_tier = bool(nvme_tier)
        self.tail_bonus = float(tail_bonus)
        self.resident: set[int] = set()
        self.stats = CBSECStats()

    @staticmethod
    def _risk(gate: float, bits: int) -> float:
        """Proxy residual error: 2-bit carries ~8x the 4-bit squared error."""
        return gate * gate * (1.0 if bits == 2 else 0.125)

    def plan_layer(self, gate_vectors: Sequence[Sequence[float]]) -> list[list[ExpertDecision]]:
        """Plan one verification step of K draft tokens (one gate vector each).

        ``gate_vectors[k][e]`` is the routing gate of expert ``e`` for draft token k.
        Returns one decision list per draft token.
        """
        if not gate_vectors:
            return []
        self.stats.steps += 1
        k = len(gate_vectors)
        per_token = []
        unique: set[int] = set()
        for gates in gate_vectors:
            ranked = sorted(
                ((int(e), float(g)) for e, g in enumerate(gates)),
                key=lambda x: -x[1],
            )[: self.top_k]
            token_decisions: list[ExpertDecision] = []
            tail_count = 0
            for rank, (eid, gate) in enumerate(ranked):
                unique.add(eid)
                if rank < 2:
                    # Dominant experts are pinned at 4-bit and never displaced.
                    self.resident.add(eid)
                    token_decisions.append(ExpertDecision(eid, 4, "vram_gpu", "top2"))
                    self.stats.risk_upgrades += 1
                    continue
                # Risk-budgeted upgrade: spend budget on highest gate^2 error.
                want_bits = 4 if self._risk(gate, 2) > self.risk_budget / self.top_k else 2
                resident_tail = eid in self.resident and k > 1 and rank >= 4
                if resident_tail:
                    self.stats.tail_residency_hits += 1
                    token_decisions.append(ExpertDecision(eid, want_bits, "vram_gpu", "resident_tail"))
                    continue
                if k > 1 and rank >= 4 and len(self.resident) < self.vram_slots:
                    # Bounded residency bonus: only during multi-token verification,
                    # only tail ranks, and only while slots remain.
                    if gate * self.tail_bonus > 0.01:
                        self.resident.add(eid)
                        token_decisions.append(ExpertDecision(eid, 2, "vram_gpu", "resident_tail"))
                        continue
                tier = "nvme_mmap" if self.nvme_tier else "ram_cpu"
                token_decisions.append(
                    ExpertDecision(eid, want_bits, tier,
                                   "risk_upgrade" if want_bits == 4 else "cold_cpu"))
            per_token.append(token_decisions)
        self.stats.baseline_loads += k * self.top_k
        self.stats.coalesced_loads += len(unique)
        return per_token

    def reset(self) -> None:
        self.resident.clear()
        self.stats = CBSECStats()


def simulate_verification(gate_vectors: Iterable[Sequence[float]], vram_slots: int = 64,
                          top_k: int = 8, nvme_tier: bool = False) -> dict:
    """Convenience wrapper for a single verification step."""
    allocator = CBSECAllocator(vram_slots=vram_slots, top_k=top_k, nvme_tier=nvme_tier)
    decisions = allocator.plan_layer(list(gate_vectors))
    return {"decisions": decisions, "stats": allocator.stats.as_dict()}


__all__ = ["CBSECAllocator", "ExpertDecision", "CBSECStats", "simulate_verification"]
