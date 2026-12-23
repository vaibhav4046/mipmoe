"""DeepConf-style streaming confidence monitoring, early stopping, and logprobs integrity checks.

Zero third-party dependencies. Handles OpenAI-compatible SSE chunks
(``choices[0].logprobs.content``) and llama.cpp native ``completion_probabilities``.
Fails open when a backend omits logprobs.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class DeepConfConfig:
    enabled: bool = False
    window_tokens: int = 128
    top_k_logprobs: int = 20
    warmup_rollouts: int = 2
    keep_percentile: float = 0.5
    min_tokens_before_stop: int = 128
    fallback_no_logprobs: bool = True


def token_confidence(top_logprobs: Sequence[float]) -> float:
    """Monotonic confidence score in [0.0, 1.0].

    Peaked distributions approach 1.0; uniform or flat-tail distributions approach 0.0.
    """
    if not top_logprobs:
        return 0.0
    probs = [math.exp(min(0.0, float(lp))) for lp in top_logprobs]
    if len(probs) == 1:
        return max(0.0, min(1.0, probs[0]))
    total = sum(probs)
    if total <= 0.0:
        return 0.0
    mass = min(1.0, total)
    entropy = -sum((p / total) * math.log(p / total) for p in probs if p > 0.0)
    norm_entropy = entropy / math.log(len(probs))
    return max(0.0, min(1.0, mass * (1.0 - norm_entropy)))


class SlidingConfidenceTracker:
    """O(1) ring-buffer tracker for sliding group confidence and lowest group confidence."""

    def __init__(self, window_tokens: int = 128, min_tokens_before_stop: int = 128) -> None:
        if window_tokens < 1:
            raise ValueError("window_tokens must be >= 1")
        self.window_tokens = window_tokens
        self.min_tokens_before_stop = max(0, min_tokens_before_stop)
        self._buf: deque[float] = deque(maxlen=window_tokens)
        self._sum = 0.0
        self._count = 0
        self._lowest: float | None = None

    @property
    def token_count(self) -> int:
        return self._count

    @property
    def group_confidence(self) -> float | None:
        if not self._buf:
            return None
        return self._sum / len(self._buf)

    @property
    def tail_confidence(self) -> float | None:
        return self.group_confidence

    @property
    def lowest_group_confidence(self) -> float | None:
        if self._lowest is not None:
            return self._lowest
        return self.group_confidence

    def update(self, top_logprobs: Sequence[float]) -> float:
        score = token_confidence(top_logprobs)
        if len(self._buf) == self.window_tokens:
            self._sum -= self._buf[0]
        self._buf.append(score)
        self._sum += score
        self._count += 1
        if len(self._buf) == self.window_tokens:
            gc = self._sum / self.window_tokens
            if self._lowest is None or gc < self._lowest:
                self._lowest = gc
        return score

    def update_batch(self, token_logprobs_batch: Sequence[Sequence[float]]) -> float:
        """Update tracker across a speculative multi-token accepted chunk."""
        last = 0.0
        for item in token_logprobs_batch:
            last = self.update(item)
        return last

    def should_stop(self, threshold: float | None) -> bool:
        if threshold is None:
            return False
        if self._count < max(self.min_tokens_before_stop, self.window_tokens):
            return False
        gc = self.group_confidence
        return gc is not None and gc < threshold


def calibrate_threshold(warmup_lowest_scores: Sequence[float], keep_percentile: float = 0.5) -> float | None:
    """Set confidence cutoff from warmup lowest-group scores.

    ``keep_percentile=0.5`` keeps the top 50% of traces; ``0.25`` keeps the top 25% (stricter).
    """
    scores = sorted(float(s) for s in warmup_lowest_scores)
    if not scores:
        return None
    keep = max(0.0, min(1.0, float(keep_percentile)))
    cutoff = 1.0 - keep
    idx = min(len(scores) - 1, max(0, int(round(cutoff * (len(scores) - 1)))))
    return scores[idx]


def weighted_majority_vote(traces: Sequence[tuple[str, float]]) -> tuple[str | None, dict[str, float]]:
    """Aggregate non-empty answers weighted by non-negative trace confidence."""
    totals: dict[str, float] = {}
    for answer, weight in traces:
        norm = str(answer).strip()
        if not norm:
            continue
        w = max(0.0, float(weight))
        totals[norm] = totals.get(norm, 0.0) + w
    if not totals:
        return None, {}
    best = max(totals.items(), key=lambda item: (item[1], item[0]))[0]
    return best, totals


def _extract_top_logprobs(event: dict) -> list[list[float]] | None:
    """Extract per-token top-k logprob lists from OpenAI or llama.cpp SSE chunk dicts."""
    choices = event.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0] or {}
        logprobs = choice.get("logprobs")
        if isinstance(logprobs, dict):
            content = logprobs.get("content")
            if isinstance(content, list):
                out: list[list[float]] = []
                for entry in content:
                    if not isinstance(entry, dict):
                        continue
                    tops = entry.get("top_logprobs")
                    if isinstance(tops, list) and tops:
                        vals = [float(t["logprob"]) for t in tops if isinstance(t, dict) and "logprob" in t]
                        if not vals and "logprob" in entry:
                            vals = [float(entry["logprob"])]
                        out.append(vals)
                    elif "logprob" in entry:
                        out.append([float(entry["logprob"])])
                return out
    probs = event.get("completion_probabilities")
    if isinstance(probs, list):
        out = []
        for entry in probs:
            if not isinstance(entry, dict):
                continue
            tops = entry.get("probs") or entry.get("top_logprobs")
            if isinstance(tops, list) and tops:
                vals: list[float] = []
                for t in tops:
                    if not isinstance(t, dict):
                        continue
                    if "logprob" in t:
                        vals.append(float(t["logprob"]))
                    elif "tok_str" in t and "prob" in t:
                        p = max(1e-12, float(t["prob"]))
                        vals.append(math.log(p))
                if vals:
                    out.append(vals)
        return out
    return None


def _chunk_token_count(event: dict, lp_count: int | None) -> int:
    if isinstance(event.get("token_count"), int) and event["token_count"] >= 0:
        return event["token_count"]
    tokens = event.get("tokens")
    if isinstance(tokens, list):
        return len(tokens)
    choices = event.get("choices")
    if isinstance(choices, list) and choices:
        delta = (choices[0] or {}).get("delta") or {}
        has_text = bool(delta.get("content") or delta.get("reasoning_content"))
        if has_text:
            return lp_count if lp_count and lp_count > 1 else 1
    if event.get("content"):
        return lp_count if lp_count and lp_count > 1 else 1
    return 0


@dataclass(frozen=True)
class LogprobsIntegrityResult:
    ok: bool
    token_count: int
    logprobs_count: int
    missing_chunks: int
    reason: str = ""


def verify_logprobs_stream(events: Iterable[dict]) -> LogprobsIntegrityResult:
    """PR #31244-style integrity check: every streamed token has a matching logprob entry."""
    token_count = 0
    logprobs_count = 0
    missing_chunks = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        batch = _extract_top_logprobs(event)
        lp_n = len(batch) if batch is not None else None
        tok_n = _chunk_token_count(event, lp_n)
        if tok_n == 0 and (lp_n is None or lp_n == 0):
            continue
        token_count += tok_n
        if batch is None or lp_n == 0:
            missing_chunks += 1
        else:
            logprobs_count += lp_n
    if missing_chunks > 0:
        return LogprobsIntegrityResult(False, token_count, logprobs_count, missing_chunks, "chunk emitted tokens without logprobs")
    if token_count != logprobs_count:
        return LogprobsIntegrityResult(False, token_count, logprobs_count, 0, f"token_count ({token_count}) != logprobs_count ({logprobs_count})")
    return LogprobsIntegrityResult(True, token_count, logprobs_count, 0, "")


class DeepConfStreamGuard:
    """Inspects streamed SSE chunks and signals early stop when group confidence collapses."""

    def __init__(self, config: DeepConfConfig | None = None, threshold: float | None = None) -> None:
        self.config = config or DeepConfConfig()
        self.threshold = threshold
        self.tracker = SlidingConfidenceTracker(self.config.window_tokens, self.config.min_tokens_before_stop)
        self.stopped = False
        self.saw_missing_logprobs = False

    def wrap(self, events: Iterable[dict]) -> Iterable[dict]:
        """Yield events until stream ends or confidence drops below threshold."""
        for event in events:
            yield event
            if not self.config.enabled or self.stopped:
                continue
            batch = _extract_top_logprobs(event)
            if batch is None or not batch:
                if _chunk_token_count(event, None) > 0:
                    self.saw_missing_logprobs = True
                    if not self.config.fallback_no_logprobs:
                        raise RuntimeError("DeepConf requires logprobs, but backend omitted them")
                continue
            self.tracker.update_batch(batch)
            if self.tracker.should_stop(self.threshold):
                self.stopped = True
                return
