"""Swarm scheduler tests against an in-process mock OpenAI backend."""
import asyncio
import json

import httpx
import pytest

from apex_harness.swarm import SwarmError, SwarmScheduler


class MockBackend:
    """httpx.MockTransport handler that records concurrency and usage."""

    def __init__(self, tokens=10, delay=0.02, fail_prompts=()):
        self.tokens = tokens
        self.delay = delay
        self.fail_prompts = set(fail_prompts)
        self.active = 0
        self.max_active = 0
        self.bodies = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        prompt = body["messages"][0]["content"]
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.delay)
            if prompt in self.fail_prompts:
                raise httpx.ConnectError("mock backend down", request=request)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": f"echo:{prompt}"}}],
                    "usage": {"completion_tokens": self.tokens},
                },
            )
        finally:
            self.active -= 1


def _scheduler(backend: MockBackend, **kwargs) -> SwarmScheduler:
    return SwarmScheduler(
        backend_url="http://mock", transport=httpx.MockTransport(backend), **kwargs
    )


def test_aggregate_uses_real_time_and_usage():
    backend = MockBackend(tokens=10, delay=0.01)

    report = _scheduler(backend, max_tokens=7).run(["a", "b", "c"], slot_limit=2)
    aggregate = report["aggregate"]

    assert aggregate["n"] == 3
    assert aggregate["wall_s"] > 0
    assert set(aggregate) == {"n", "wall_s", "aggregate_tok_s"}
    # 3 prompts x 10 completion tokens over the measured wall time
    assert aggregate["aggregate_tok_s"] == pytest.approx(
        30 / aggregate["wall_s"], rel=0.05
    )
    assert aggregate["aggregate_tok_s"] > 0
    assert [item["index"] for item in report["results"]] == [0, 1, 2]
    assert [item["text"] for item in report["results"]] == ["echo:a", "echo:b", "echo:c"]
    assert all(body["max_tokens"] == 7 for body in backend.bodies)


def test_slot_limit_is_never_exceeded():
    backend = MockBackend(delay=0.02)

    _scheduler(backend).run([f"p{i}" for i in range(6)], slot_limit=2)

    assert backend.max_active <= 2
    assert backend.max_active == 2  # the slots really were used in parallel


def test_all_failures_raise_swarm_error():
    backend = MockBackend(fail_prompts={"a", "b"})

    with pytest.raises(SwarmError, match="no backend reachable at http://mock"):
        _scheduler(backend).run(["a", "b"])


def test_partial_failure_is_reported():
    backend = MockBackend(fail_prompts={"b"})

    report = _scheduler(backend).run(["a", "b", "c"])
    aggregate = report["aggregate"]

    assert aggregate["n"] == 2
    assert aggregate["failed"] == 1
    assert "error" in report["results"][1]
    assert report["results"][0]["text"] == "echo:a"


def test_invalid_prompts_are_rejected():
    with pytest.raises(ValueError):
        SwarmScheduler(backend_url="http://mock").run([])
