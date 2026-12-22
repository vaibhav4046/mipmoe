"""Atomic, crash-safe JSON disk ledger for serialized autonomous runs.

A single ``task_ledger.json`` is the source of truth. Every mutation writes to
a temp file in the same directory and ``os.replace``s it, so a process crash
mid-write can never leave a truncated or half-applied ledger. On restart,
``TaskLedger.load`` resumes from the last committed state.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any


def default_ledger(goal: str, max_hours: float = 24.0) -> dict[str, Any]:
    return {
        "goal": goal,
        "status": "initialized",
        "iteration": 0,
        "max_hours": max_hours,
        "elapsed_sec": 0.0,
        "started_at": time.time(),
        "tried_hypotheses": [],
        "failures": [],
        "artifacts": [],
        "best_score": 0.0,
        "active_skill_version": "gen-0",
    }


class TaskLedger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.data: dict[str, Any] = {}

    @classmethod
    def load_or_create(cls, path: str | Path, goal: str = "",
                       max_hours: float = 24.0) -> "TaskLedger":
        ledger = cls(path)
        if ledger.path.exists():
            try:
                ledger.data = json.loads(ledger.path.read_text(encoding="utf-8"))
                if goal and not ledger.data.get("goal"):
                    ledger.data["goal"] = goal
                return ledger
            except (OSError, ValueError):
                pass  # corrupt ledger -> start fresh, never crash the loop
        ledger.data = default_ledger(goal, max_hours)
        ledger.save()
        return ledger

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".ledger-", suffix=".json", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.data, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def begin_iteration(self) -> int:
        self.data["iteration"] = int(self.data.get("iteration", 0)) + 1
        self.data["status"] = "running"
        self.data["elapsed_sec"] = round(time.time() - float(self.data.get("started_at", time.time())), 2)
        self.save()
        return self.data["iteration"]

    def record_hypothesis(self, hypothesis: str) -> None:
        tried = self.data.setdefault("tried_hypotheses", [])
        if hypothesis not in tried:
            tried.append(hypothesis)
        self.save()

    def record_failure(self, failure: dict[str, Any]) -> None:
        self.data.setdefault("failures", []).append(failure)
        self.data["status"] = "failed"
        self.save()

    def record_artifact(self, artifact: str) -> None:
        items = self.data.setdefault("artifacts", [])
        if artifact not in items:
            items.append(artifact)
        self.save()

    def record_score(self, score: float) -> None:
        if score > float(self.data.get("best_score", 0.0)):
            self.data["best_score"] = round(float(score), 3)
        self.save()

    def finish(self, status: str = "completed") -> None:
        self.data["status"] = status
        self.data["elapsed_sec"] = round(time.time() - float(self.data.get("started_at", time.time())), 2)
        self.save()

    def summary(self) -> dict[str, Any]:
        return {
            "goal": self.data.get("goal"),
            "status": self.data.get("status"),
            "iteration": self.data.get("iteration"),
            "best_score": self.data.get("best_score"),
            "failures": len(self.data.get("failures", [])),
            "artifacts": len(self.data.get("artifacts", [])),
            "elapsed_sec": self.data.get("elapsed_sec"),
        }


__all__ = ["TaskLedger", "default_ledger"]
