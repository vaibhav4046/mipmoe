"""Middleware counters, served as JSON at GET /metrics/middleware.

Prefix-cache reuse is only ever what the upstream reported. Sources, per the
llama-server README: the OpenAI-compatible ``usage.prompt_tokens_details.
cached_tokens`` next to ``usage.prompt_tokens``, or the ``timings`` object
(``cache_n`` reused, ``prompt_n`` evaluated; the prompt is their sum). Both
stay ``null`` until an upstream response carried one of them.
"""
from __future__ import annotations

import threading

_COUNT_KEYS = (
    "requests_seen",
    "canonicalisations_applied",
    "tool_calls_seen",
    "tool_calls_repaired",
    "tool_calls_rejected",
    "tool_calls_schema_invalid",
)


def upstream_cache_report(payload: dict) -> tuple[int, int] | None:
    """(cached prompt tokens, total prompt tokens) if the upstream stated them."""
    usage = payload.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    timings = payload.get("timings") or {}
    try:
        if "cached_tokens" in details and "prompt_tokens" in usage:
            return int(details["cached_tokens"]), int(usage["prompt_tokens"])
        if "cache_n" in timings and "prompt_n" in timings:
            return int(timings["cache_n"]), int(timings["cache_n"]) + int(timings["prompt_n"])
    except (TypeError, ValueError):
        return None
    return None


class Counters:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._counts = dict.fromkeys(_COUNT_KEYS, 0)
            self._cached: int | None = None
            self._total: int | None = None
            self._reports = 0

    def bump(self, key: str, amount: int = 1) -> None:
        with self._lock:
            self._counts[key] += amount

    def record_upstream(self, payload: dict) -> None:
        report = upstream_cache_report(payload) if isinstance(payload, dict) else None
        if report is None:
            return
        with self._lock:
            self._cached = (self._cached or 0) + report[0]
            self._total = (self._total or 0) + report[1]
            self._reports += 1

    def snapshot(self) -> dict:
        with self._lock:
            counts = dict(self._counts)
            return {
                "requests_seen": counts["requests_seen"],
                "canonicalisations_applied": counts["canonicalisations_applied"],
                "tool_calls": {
                    "seen": counts["tool_calls_seen"],
                    "repaired": counts["tool_calls_repaired"],
                    "rejected": counts["tool_calls_rejected"],
                    "schema_invalid": counts["tool_calls_schema_invalid"],
                },
                "prefix_cache": {
                    "source": "upstream-reported",
                    "upstream_reports": self._reports,
                    "cached_prompt_tokens": self._cached,
                    "total_prompt_tokens": self._total,
                },
            }


COUNTERS = Counters()
