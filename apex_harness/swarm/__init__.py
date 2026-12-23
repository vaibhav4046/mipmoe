"""Local swarm: a continuous-batched scheduler, plus the original one-call fan-out."""
from __future__ import annotations

import asyncio
import os
import time

import httpx

from apex_harness.swarm.roles import ROLES, Role
from apex_harness.swarm.scheduler import (
    BLOCKED,
    CANCELLED,
    FAILED,
    OK,
    ContinuousScheduler,
    SwarmReport,
    Task,
    TaskResult,
)

__all__ = [
    "BLOCKED",
    "CANCELLED",
    "DEFAULT_BACKEND_URL",
    "DEFAULT_SLOT_LIMIT",
    "FAILED",
    "OK",
    "ROLES",
    "ContinuousScheduler",
    "Role",
    "SwarmError",
    "SwarmReport",
    "SwarmScheduler",
    "Task",
    "TaskResult",
]

DEFAULT_BACKEND_URL = "http://127.0.0.1:8088"
DEFAULT_SLOT_LIMIT = 4


class SwarmError(RuntimeError):
    """Raised when no swarm member completes."""


class SwarmScheduler:
    """Runs prompts against one OpenAI-compatible backend with a slot limit."""

    def __init__(
        self,
        backend_url: str | None = None,
        max_tokens: int | None = None,
        slot_limit: int = DEFAULT_SLOT_LIMIT,
        transport: httpx.BaseTransport | None = None,
        guard=None,
    ) -> None:
        self.backend_url = (
            backend_url or os.environ.get("APEX_BACKEND_URL", DEFAULT_BACKEND_URL)
        ).rstrip("/")
        self.max_tokens = max_tokens
        self.slot_limit = max(1, int(slot_limit))
        self.transport = transport
        self.guard = guard

    async def _run(self, prompts: list[str], slot_limit: int) -> SwarmReport:
        async with ContinuousScheduler(
            self.backend_url, slot_limit, transport=self.transport, guard=self.guard
        ) as scheduler:
            return await scheduler.run([Task(p, max_tokens=self.max_tokens) for p in prompts])

    def run(self, prompts: list[str], slot_limit: int | None = None) -> dict:
        """Run every prompt, then report per-prompt results and real aggregate tok/s."""
        if not isinstance(prompts, list) or not prompts or not all(
            isinstance(p, str) for p in prompts
        ):
            raise ValueError("prompts must be a non-empty list of strings")
        limit = max(1, int(slot_limit if slot_limit is not None else self.slot_limit))

        started = time.monotonic()
        report = asyncio.run(self._run(prompts, limit))
        wall_s = time.monotonic() - started

        results = []
        total_tokens = 0
        failures = 0
        for item in report.results:
            if not item.ok:
                failures += 1
                results.append({"index": item.index, "error": item.error})
            else:
                tokens = item.completion_tokens or 0
                total_tokens += tokens
                results.append({"index": item.index, "text": item.text, "completion_tokens": tokens})

        if failures == len(prompts):
            raise SwarmError(f"no backend reachable at {self.backend_url}: {results[0]['error']}")

        aggregate = {
            "n": len(prompts) - failures,
            "wall_s": round(wall_s, 4),
            "aggregate_tok_s": round(total_tokens / wall_s, 2) if wall_s > 0 else 0.0,
        }
        if failures:
            aggregate["failed"] = failures
        return {"results": results, "aggregate": aggregate}
