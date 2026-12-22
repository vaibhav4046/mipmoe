"""In-process request tracker: decode tok/s, TTFT, single vs swarm aggregate.

Honesty rules (CLAUDE.md): single-stream and swarm-aggregate are kept apart.
A request is *single* only if no other request overlapped it; otherwise its
tokens count toward the swarm aggregate over the window they span. Rates come
from usage fields the backend reported, never from a guess.
"""
from __future__ import annotations

import statistics
import threading
import time
from dataclasses import dataclass

WINDOW = 200  # completed requests kept


@dataclass(frozen=True)
class Sample:
    start: float
    end: float
    ttft_s: float | None
    completion_tokens: int | None
    overlapped: bool


def usage_tokens(payload: dict) -> tuple[int | None, int | None]:
    """(prompt, completion) tokens from OpenAI, Anthropic or Ollama usage."""
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    pairs = (
        (usage.get("prompt_tokens"), usage.get("completion_tokens")),
        (usage.get("input_tokens"), usage.get("output_tokens")),
        (payload.get("prompt_eval_count"), payload.get("eval_count")),
    )
    for prompt, completion in pairs:
        if isinstance(completion, int) and not isinstance(completion, bool):
            return (prompt if isinstance(prompt, int) else None), completion
    return None, None


class Tracker:
    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._samples: list[Sample] = []
        self._inflight: dict[int, bool] = {}
        self._starts: dict[int, float] = {}
        self._prompt_total = 0
        self._completion_total = 0
        self._next = 0

    def begin(self) -> int:
        with self._lock:
            self._next += 1
            token = self._next
            overlap = bool(self._inflight)
            for other in self._inflight:
                self._inflight[other] = True
            self._inflight[token] = overlap
            self._starts[token] = self._clock()
            return token

    def end(self, token: int, ttft_s: float | None, completion_tokens: int | None,
            prompt_tokens: int | None = None) -> None:
        with self._lock:
            self._prompt_total += prompt_tokens or 0
            self._completion_total += completion_tokens or 0
            overlapped = self._inflight.pop(token, False)
            start = self._starts.pop(token, self._clock())
            self._samples.append(Sample(start, self._clock(), ttft_s, completion_tokens, overlapped))
            del self._samples[:-WINDOW]

    def token_totals(self) -> tuple[int, int]:
        """(prompt, completion) tokens the backend reported since start."""
        with self._lock:
            return self._prompt_total, self._completion_total

    def snapshot(self) -> dict:
        with self._lock:
            samples = list(self._samples)
        single = [s for s in samples if not s.overlapped and s.completion_tokens]
        rates = [
            s.completion_tokens / (s.end - s.start) for s in single if s.end > s.start
        ]
        swarm = [s for s in samples if s.overlapped and s.completion_tokens]
        span = (max(s.end for s in swarm) - min(s.start for s in swarm)) if swarm else 0.0
        ttfts = [s.ttft_s for s in samples if s.ttft_s is not None]
        return {
            "requests_seen": len(samples),
            "single_stream_tok_s": {
                "median": round(statistics.median(rates), 2) if rates else None,
                "runs": len(rates),
                "basis": "completion_tokens / end-to-end seconds, requests with no overlap; "
                         "includes prompt processing, so it understates decode rate",
            },
            "swarm_aggregate_tok_s": {
                "value": round(sum(s.completion_tokens for s in swarm) / span, 2) if swarm and span > 0 else None,
                "requests": len(swarm),
                "basis": "sum of completion_tokens of overlapping requests / wall span of the group",
            },
            "ttft_s": {
                "median": round(statistics.median(ttfts), 3) if ttfts else None,
                "runs": len(ttfts),
                "basis": "gateway-observed time to first response body bytes (streaming requests only)",
            },
        }


TRACKER = Tracker()
