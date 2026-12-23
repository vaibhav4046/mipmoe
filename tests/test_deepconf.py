"""Tests for DeepConf confidence math, early stopping, voting, and PR #31244 logprobs integrity."""
import math

import pytest

from apex_harness.daemon.deepconf import (
    DeepConfConfig,
    DeepConfStreamGuard,
    SlidingConfidenceTracker,
    calibrate_threshold,
    token_confidence,
    verify_logprobs_stream,
    weighted_majority_vote,
)


def _oai_chunk(text: str, logprob_lists: list[list[float]] | None, token_count: int | None = None) -> dict:
    choice: dict = {"delta": {"content": text}}
    if logprob_lists is not None:
        choice["logprobs"] = {
            "content": [
                {"token": f"t{i}", "logprob": vals[0], "top_logprobs": [{"token": f"c{j}", "logprob": v} for j, v in enumerate(vals)]}
                for i, vals in enumerate(logprob_lists)
            ]
        }
    event: dict = {"choices": [choice]}
    if token_count is not None:
        event["token_count"] = token_count
    return event


def test_token_confidence_monotonic_polarity():
    peaked = token_confidence([math.log(0.99), math.log(0.005), math.log(0.005)])
    moderate = token_confidence([math.log(0.6), math.log(0.25), math.log(0.15)])
    uniform = token_confidence([math.log(1 / 3)] * 3)
    flat_tail = token_confidence([-10.0, -10.0, -10.0])

    assert 0.0 <= flat_tail < 1e-3
    assert uniform == pytest.approx(0.0, abs=1e-9)
    assert peaked > moderate > uniform
    assert peaked > 0.9
    assert token_confidence([]) == 0.0
    assert token_confidence([math.log(0.99)]) > token_confidence([math.log(0.33)])


def test_sliding_window_and_lowest_group_confidence():
    tracker = SlidingConfidenceTracker(window_tokens=4, min_tokens_before_stop=4)
    high = [math.log(0.98), math.log(0.01), math.log(0.01)]
    low = [math.log(1 / 3)] * 3

    for _ in range(4):
        tracker.update(high)
    first_gc = tracker.group_confidence
    assert first_gc is not None and first_gc > 0.8

    for _ in range(4):
        tracker.update(low)
    assert tracker.lowest_group_confidence == pytest.approx(0.0, abs=1e-9)

    for _ in range(4):
        tracker.update(high)
    assert tracker.group_confidence is not None and tracker.group_confidence > 0.8
    assert tracker.lowest_group_confidence == pytest.approx(0.0, abs=1e-9)
    assert tracker.token_count == 12


def test_calibrate_threshold():
    assert calibrate_threshold([]) is None
    scores = [0.1, 0.3, 0.5, 0.7, 0.9]
    assert calibrate_threshold(scores, keep_percentile=0.5) == pytest.approx(0.5)
    assert calibrate_threshold(scores, keep_percentile=0.25) >= calibrate_threshold(scores, keep_percentile=0.5)
    assert calibrate_threshold(scores, keep_percentile=0.75) <= calibrate_threshold(scores, keep_percentile=0.5)


def test_online_early_stop_single_and_speculative():
    high = [math.log(0.99), math.log(0.005), math.log(0.005)]
    low = [math.log(1 / 3)] * 3
    cfg = DeepConfConfig(enabled=True, window_tokens=4, min_tokens_before_stop=4)

    stream = [_oai_chunk("x", [high]) for _ in range(4)] + [_oai_chunk("y", [low]) for _ in range(6)]
    guard = DeepConfStreamGuard(cfg, threshold=0.5)
    seen = list(guard.wrap(stream))
    assert guard.stopped is True
    assert len(seen) < len(stream)

    spec_stream = [_oai_chunk("abcd", [high] * 4, token_count=4), _oai_chunk("efgh", [low] * 4, token_count=4), _oai_chunk("ijkl", [high] * 4, token_count=4)]
    spec_guard = DeepConfStreamGuard(cfg, threshold=0.5)
    spec_seen = list(spec_guard.wrap(spec_stream))
    assert spec_guard.stopped is True
    assert len(spec_seen) == 2


def test_weighted_majority_vote_prefers_high_confidence():
    best, totals = weighted_majority_vote([("B", 0.1), ("B", 0.1), ("B", 0.1), ("A", 0.9), ("A", 0.8)])
    assert best == "A"
    assert totals["A"] > totals["B"]
    assert weighted_majority_vote([("", 1.0)]) == (None, {})


def test_logprobs_streaming_integrity_pr_31244():
    high = [math.log(0.9), math.log(0.05), math.log(0.05)]
    events = [_oai_chunk("a", [high]) for _ in range(200)]
    res = verify_logprobs_stream(events)
    assert res.ok and res.token_count == 200 and res.logprobs_count == 200

    spec_events = [_oai_chunk("aaaa", [high] * 4, token_count=4) for _ in range(55)]
    spec_res = verify_logprobs_stream(spec_events)
    assert spec_res.ok and spec_res.token_count == 220 and spec_res.logprobs_count == 220

    dropped = [_oai_chunk("a", [high]) for _ in range(10)] + [_oai_chunk("b", None)]
    drop_res = verify_logprobs_stream(dropped)
    assert not drop_res.ok and drop_res.missing_chunks == 1

    desynced = [_oai_chunk("abcd", [high] * 2, token_count=4)]
    desync_res = verify_logprobs_stream(desynced)
    assert not desync_res.ok and desync_res.token_count == 4 and desync_res.logprobs_count == 2


def test_graceful_fallback_without_logprobs():
    stream = [_oai_chunk("hello", None), _oai_chunk(" world", None)]
    guard = DeepConfStreamGuard(DeepConfConfig(enabled=True, window_tokens=1, min_tokens_before_stop=1, fallback_no_logprobs=True), threshold=0.9)
    seen = list(guard.wrap(stream))
    assert len(seen) == 2
    assert guard.stopped is False
    assert guard.saw_missing_logprobs is True
