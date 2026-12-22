"""Router-guided dynamic LOD allocator with byte-budgeted hybrid cache policies.

Precision and residency are now decoupled: a hot 2-bit expert can occupy VRAM
(0.5 slot-equivalent) while a 4-bit expert costs 1.0 slot-equivalent, matching
the actual bit-plane footprint. Policies: mrs (default), lru, tinylfu_sketch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

VALID_POLICIES = ("mrs", "lru", "tinylfu_sketch")


@dataclass
class ExpertDecision:
    expert_id: int
    gate_weight: float
    bits: int  # 2 = LOD-0 only, 4 = LOD-0 + LOD-1
    execution_tier: str  # "vram_gpu" | "ram_cpu"
    bytes_read: int


class DynamicLODAllocator:
    def __init__(
        self,
        expert_params: int = 12_000_000,
        risk_budget: float = 0.0025,
        vram_cache_slots: int = 64,
        decay: float = 0.92,
        policy: str = "mrs",
    ) -> None:
        if expert_params <= 0:
            raise ValueError("expert_params must be positive")
        if risk_budget < 0:
            raise ValueError("risk_budget must be non-negative")
        if policy not in VALID_POLICIES:
            raise ValueError(f"policy must be one of {VALID_POLICIES}")
        self.expert_params = expert_params
        self.risk_budget = risk_budget
        self.vram_cache_slots = vram_cache_slots
        self.decay = decay
        self.policy = policy

        self.vram_resident: Dict[int, float] = {}   # expert_id -> policy score
        self.entry_bits: Dict[int, int] = {}         # expert_id -> resident precision
        self.frequency: Dict[int, float] = {}        # TinyLFU sketch approximation
        self.slots_used = 0.0
        self.clock = 0
        self.stats: Dict[str, float | int] = {
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "admissions_rejected": 0,
            "prefetched": 0,
        }

    def reset(self) -> None:
        self.vram_resident.clear()
        self.entry_bits.clear()
        self.frequency.clear()
        self.slots_used = 0.0
        self.clock = 0
        self.stats = {
            "hits": 0, "misses": 0,
            "evictions": 0, "admissions_rejected": 0,
            "prefetched": 0,
        }

    def cache_stats(self) -> dict:
        hits = int(self.stats["hits"])
        misses = int(self.stats["misses"])
        total = hits + misses
        return {
            "policy": self.policy,
            "hits": hits,
            "misses": misses,
            "hit_rate": round(hits / total, 6) if total else 0.0,
            "evictions": int(self.stats["evictions"]),
            "admissions_rejected": int(self.stats["admissions_rejected"]),
            "prefetched": int(self.stats["prefetched"]),
            "resident_count": len(self.vram_resident),
            "capacity": self.vram_cache_slots,
            "slots_used": round(self.slots_used, 3),
            "avg_resident_bits": round(
                sum(self.entry_bits.values()) / len(self.entry_bits), 3
            ) if self.entry_bits else 0.0,
        }

    @staticmethod
    def _cost(bits: int) -> float:
        return 0.5 if bits == 2 else 1.0

    def _bytes_for_bits(self, bits: int) -> int:
        return int(self.expert_params * bits / 8)

    def _eviction_score(self, eid: int) -> float:
        if self.policy in ("mrs", "lru"):
            return self.vram_resident[eid]
        return self.frequency.get(eid, 0.0) + 0.5 * self.vram_resident[eid]

    def _touch_resident(self, eid: int, gate: float, bits: int) -> None:
        bonus = 0.5 if bits == 4 else 0.1
        if self.policy == "mrs":
            self.vram_resident[eid] = self.vram_resident.get(eid, 0.0) + gate + bonus
        elif self.policy == "lru":
            self.clock += 1
            self.vram_resident[eid] = float(self.clock)
        else:  # tinylfu_sketch: decaying recency + decaying frequency sketch
            self.clock += 1
            # Never store a monotonic clock as the score: it grows unbounded and
            # makes every candidate lose the admission comparison.
            self.vram_resident[eid] = (
                self.vram_resident.get(eid, 0.0) * 0.9 + gate + bonus
            )
            self.frequency[eid] = self.frequency.get(eid, 0.0) + gate + bonus
            if self.clock % 64 == 0:
                for key in list(self.frequency):
                    self.frequency[key] *= 0.5

    def _admit(self, eid: int, gate: float, bits: int) -> bool:
        """Admit an expert of either precision up to the slot-equivalent budget."""
        cost = self._cost(bits)
        capacity = float(self.vram_cache_slots)
        if capacity <= 0 or cost > capacity:
            return False

        if self.policy == "tinylfu_sketch" and self.vram_resident:
            victim = min(self.vram_resident, key=self._eviction_score)
            candidate = self.frequency.get(eid, 0.0) + gate + (0.5 if bits == 4 else 0.1)
            if candidate <= self._eviction_score(victim):
                self.stats["admissions_rejected"] += 1
                return False

        while self.slots_used + cost > capacity + 1e-9 and self.vram_resident:
            victim = min(self.vram_resident, key=self._eviction_score)
            self.slots_used -= self._cost(self.entry_bits[victim])
            del self.vram_resident[victim]
            del self.entry_bits[victim]
            self.frequency.pop(victim, None)
            self.stats["evictions"] += 1

        self._touch_resident(eid, gate, bits)
        self.entry_bits[eid] = bits
        self.slots_used += cost
        return True

    def prefetch(self, predicted: Sequence[Tuple[int, float]]) -> int:
        """Ported Magnitude-style lookahead: admit likely next-layer experts early.

        Callers pass (expert_id, predicted_gate) for layer L+1 while layer L is
        still computing. Admission uses the same byte-budgeted policy as normal
        routing, so an incorrect prediction only wastes a cache slot, never
        changes output.
        """
        count = 0
        for eid, gate in predicted:
            eid = int(eid)
            gate = max(0.0, float(gate))
            if eid in self.vram_resident or gate <= 0:
                continue
            bits = 4 if gate >= 0.15 else 2
            if self._admit(eid, gate, bits):
                self.stats["prefetched"] += 1
                count += 1
        return count

    def allocate_layer(
        self,
        routed_experts: Sequence[Tuple[int, float]],
        residual_lut: Dict[int, Tuple[float, float]],
    ) -> List[ExpertDecision]:
        """Allocate precision + execution tier for one layer's routed experts."""
        if not routed_experts:
            return []

        total_gate = sum(max(0.0, float(g)) for _, g in routed_experts)
        if total_gate <= 0:
            total_gate = 1.0
        experts = [
            (int(eid), max(0.0, float(g)) / total_gate) for eid, g in routed_experts
        ]

        assigned = {eid: 2 for eid, _ in experts}

        def risk() -> float:
            total = 0.0
            for eid, g in experts:
                e2, e4 = residual_lut.get(eid, (0.02, 0.001))
                err = e2 if assigned[eid] == 2 else e4
                total += (g ** 2) * err
            return total

        while risk() > self.risk_budget:
            best_eid, best_gain = None, 0.0
            for eid, g in experts:
                if assigned[eid] != 2:
                    continue
                e2, e4 = residual_lut.get(eid, (0.02, 0.001))
                gain = (g ** 2) * max(0.0, e2 - e4)
                if gain > best_gain:
                    best_eid, best_gain = eid, gain
            if best_eid is None:
                break
            assigned[best_eid] = 4

        if self.policy == "mrs":
            for eid in list(self.vram_resident):
                self.vram_resident[eid] *= self.decay

        decisions: List[ExpertDecision] = []
        for eid, gate in experts:
            bits = assigned[eid]
            if eid in self.vram_resident:
                self.stats["hits"] += 1
                self._touch_resident(eid, gate, bits)
                self.entry_bits[eid] = bits
                tier = "vram_gpu"
            else:
                self.stats["misses"] += 1
                tier = "vram_gpu" if self._admit(eid, gate, bits) else "ram_cpu"

            decisions.append(
                ExpertDecision(
                    expert_id=eid,
                    gate_weight=round(gate, 6),
                    bits=bits,
                    execution_tier=tier,
                    bytes_read=self._bytes_for_bits(bits),
                )
            )
        return decisions
