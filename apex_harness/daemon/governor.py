"""The daemon loop: sample, decide with policy.py, act through injected actuators."""
from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass

from apex_harness.daemon import policy as rules
from apex_harness.daemon.probes import Sample, read_ram, read_sample
from apex_harness.daemon.supervisor import READY, BackendSupervisor

DEFAULT_SETTLE_S = 30.0   # time an action gets to take effect before the next one


@dataclass(frozen=True)
class Decision:
    ts: float
    action: str
    reason: str
    findings: tuple[rules.Finding, ...]
    sample: Sample
    backend_state: str | None = None

    def to_dict(self) -> dict:
        return {"ts": round(self.ts, 3), "action": self.action, "reason": self.reason,
                "backend_state": self.backend_state,
                "findings": [asdict(f) for f in self.findings], "sample": asdict(self.sample)}


class Governor:
    """Applies the policy to one backend. Every OS touchpoint is an injected callable."""

    def __init__(self, *, probe: Callable[[], Sample] | None = None,
                 ram_probe: Callable[[], Sample] | None = None,
                 policy: rules.Policy | None = None, supervisor: BackendSupervisor | None = None,
                 shrink: Callable[[], int | None] | None = None, slots: int = 1, min_slots: int = 1,
                 clock: Callable[[], float] = time.monotonic, settle_s: float = DEFAULT_SETTLE_S,
                 history: int = 64) -> None:
        self.supervisor = supervisor
        self._probe = probe or (lambda: read_sample(self._own_pids()))
        # admission needs RAM and pagefile only: psutil answers in milliseconds
        self._ram_probe = ram_probe or probe or (lambda: Sample(ram=read_ram()))
        self._policy = policy
        self._shrink = shrink
        self._clock = clock
        self.full_slots, self.min_slots, self.settle_s = max(1, slots), max(1, min_slots), settle_s
        self.ladder = rules.LadderState(slots=self.full_slots)
        self.baseline: Sample | None = None
        self.last_sample: Sample | None = None
        self.decisions: deque[Decision] = deque(maxlen=max(1, history))
        self._last_action_at: float | None = None

    def _own_pids(self) -> frozenset[int]:
        pid = self.supervisor.pid if self.supervisor is not None else None
        return frozenset() if pid is None else frozenset({pid})

    @property
    def policy(self) -> rules.Policy:
        if self._policy is None:
            ram = self.last_sample.ram if self.last_sample else None
            self._policy = rules.Policy.for_host(ram.total_mib if ram else None)
        return self._policy

    @property
    def slot_limit(self) -> int:
        """Slots a scheduler may use right now."""
        return self.ladder.slots

    def start(self) -> None:
        """Take the baseline spill and pagefile growth are measured from, then start the backend."""
        self.baseline = self._probe()
        if self.supervisor is not None:
            self.supervisor.start()

    def admit(self) -> tuple[bool, str]:
        """The admission guard a scheduler consults before each dispatch."""
        if self.ladder.paused:
            return False, "admission paused by the daemon"
        if self.supervisor is not None and self.supervisor.state != READY:
            return False, f"backend is {self.supervisor.state}"
        return rules.admission(self._ram_probe(), self.baseline, self.policy)

    def _apply(self, action: str, reason: str) -> str:
        if action == rules.SHRINK:
            erased = self._shrink() if self._shrink is not None else None
            return f"{reason}; " + ("backend has no cache-erase API" if erased is None
                                    else f"erased {erased} idle slot caches")
        if action == rules.RESTART and self.supervisor is not None:
            self.supervisor.restart(reason)
            self.baseline = None   # taken again on the next tick, before the engine reloads
        return reason

    def tick(self) -> Decision:
        """Sample once, take at most one action, record the decision."""
        now = self._clock()
        backend_state = self.supervisor.poll() if self.supervisor is not None else None
        sample = self.last_sample = self._probe()
        if self.baseline is None:
            self.baseline = sample
        findings = rules.evaluate(sample, self.baseline, self.policy)
        reason = "; ".join(f.message for f in findings) or "within limits"
        settling = self._last_action_at is not None and now - self._last_action_at < self.settle_s
        action, ladder = rules.next_action(
            findings, self.ladder, can_shrink=self._shrink is not None,
            full_slots=self.full_slots, min_slots=self.min_slots,
            can_restart=self.supervisor is not None)
        if action in (rules.OK, rules.WARN):
            pass
        elif settling and action != rules.RESUME:
            action, reason = rules.WARN, reason + " (waiting for the last action to settle)"
        else:
            self.ladder, self._last_action_at = ladder, now
            reason = self._apply(action, reason)
        decision = Decision(now, action, reason, findings, sample, backend_state)
        self.decisions.append(decision)
        return decision
