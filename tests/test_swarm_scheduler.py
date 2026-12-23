"""Continuous-batched scheduler tests against a fake upstream with controllable latency."""
import asyncio
import json

import httpx
import pytest

from apex_harness.daemon.policy import Policy, admission
from apex_harness.daemon.probes import RamSample, Sample
from apex_harness.swarm import (
    BLOCKED,
    CANCELLED,
    FAILED,
    OK,
    ROLES,
    ContinuousScheduler,
    SwarmScheduler,
    Task,
)


class FakeUpstream:
    """An OpenAI-style chat endpoint: per-prompt latency, usage, and an event log."""

    def __init__(self, latency=None, default_latency=0.02, tokens=None, fail=(), no_usage=()):
        self.latency = latency or {}
        self.default_latency = default_latency
        self.tokens = tokens or {}
        self.fail = set(fail)
        self.no_usage = set(no_usage)
        self.active = 0
        self.max_active = 0
        self.events = []      # ("start" | "end", prompt) in the order the upstream saw them
        self.bodies = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompt = body["messages"][-1]["content"]
        self.bodies.append(body)
        self.events.append(("start", prompt))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.latency.get(prompt, self.default_latency))
            if prompt in self.fail:
                return httpx.Response(500, json={"error": "upstream exploded"})
            payload = {"choices": [{"message": {"content": f"echo:{prompt}"}}]}
            if prompt not in self.no_usage:
                payload["usage"] = {"prompt_tokens": 3, "completion_tokens": self.tokens.get(prompt, 10)}
            return httpx.Response(200, json=payload)
        finally:
            self.active -= 1
            self.events.append(("end", prompt))

    def started_before_end_of(self, prompt):
        cut = self.events.index(("end", prompt))
        return [name for kind, name in self.events[:cut] if kind == "start"]


def scheduler(upstream, slots=2, **kwargs):
    return ContinuousScheduler("http://fake", slots, transport=httpx.MockTransport(upstream),
                               guard_poll_s=0.01, **kwargs)


def run(coro):
    return asyncio.run(coro)


def test_a_freed_slot_takes_the_next_task_without_waiting_for_the_batch():
    # one slow task and four quick ones on two slots: in waves of two, only the first
    # quick task could start before the slow one ends; continuously, all four do
    upstream = FakeUpstream(latency={"slow": 0.4}, default_latency=0.02)

    async def go():
        async with scheduler(upstream, slots=2) as s:
            return await s.run(["slow", "q1", "q2", "q3", "q4"])

    report = run(go())

    assert upstream.started_before_end_of("slow") == ["slow", "q1", "q2", "q3", "q4"]
    assert upstream.max_active == 2
    by_id = {r.id: r for r in report.results}
    assert all(r.status == OK for r in report.results)
    # the quick tasks shared the second slot one after another while slot 0 stayed busy
    assert {by_id[f"t{i}"].slot for i in range(1, 5)} == {1}
    assert by_id["t0"].slot == 0
    assert by_id["t4"].finished_s < by_id["t0"].finished_s


def test_slots_are_never_exceeded_and_fifo_order_is_kept():
    upstream = FakeUpstream(default_latency=0.02)

    async def go():
        async with scheduler(upstream, slots=3) as s:
            return await s.run([f"p{i}" for i in range(9)])

    report = run(go())

    assert upstream.max_active == 3
    assert [name for kind, name in upstream.events if kind == "start"] == [f"p{i}" for i in range(9)]
    assert [r.index for r in report.results] == list(range(9))


def test_work_submitted_while_running_is_admitted_when_a_slot_frees():
    upstream = FakeUpstream(latency={"first": 0.1}, default_latency=0.01)

    async def go():
        async with scheduler(upstream, slots=1) as s:
            first = s.submit("first")
            await asyncio.sleep(0.03)             # "first" is in flight now
            late = s.submit("late")
            assert not late.done()
            return await first, await late, s.report()

    first, late, report = run(go())

    assert first.status == late.status == OK
    assert late.queued_s > 0
    assert upstream.events == [("start", "first"), ("end", "first"), ("start", "late"), ("end", "late")]
    assert report.aggregate()["n"] == 2


def test_guard_blocks_admission_until_it_opens():
    upstream = FakeUpstream()
    state = {"open": False, "calls": 0}

    def guard():
        state["calls"] += 1
        return state["open"], "RAM under the floor"

    async def go():
        async with scheduler(upstream, slots=2, guard=guard) as s:
            for p in ("a", "b", "c"):
                s.submit(p)
            await asyncio.sleep(0.08)
            seen_while_blocked = len(upstream.events)
            waiting = s.guard_reason
            state["open"] = True
            return seen_while_blocked, waiting, await s.join()

    seen_while_blocked, waiting, report = run(go())

    assert seen_while_blocked == 0          # nothing reached the upstream while blocked
    assert waiting == "RAM under the floor"
    assert state["calls"] > 1               # it kept asking
    assert [r.status for r in report.results] == [OK, OK, OK]


def test_guard_timeout_gives_blocked_results_instead_of_hanging():
    upstream = FakeUpstream()

    async def go():
        async with scheduler(upstream, guard=lambda: (False, "pagefile grew"),
                             guard_timeout_s=0.03) as s:
            return await s.run(["a", "b"])

    report = run(go())

    assert [r.status for r in report.results] == [BLOCKED, BLOCKED]
    assert "pagefile grew" in report.results[0].error
    assert upstream.events == []
    assert report.aggregate()["blocked"] == 2


def test_guard_can_be_the_daemon_ram_policy():
    low = Sample(ram=RamSample(total_mib=16092, available_mib=900, pagefile_used_mib=0,
                               pagefile_total_mib=16092))
    upstream = FakeUpstream()

    async def go():
        async with scheduler(upstream, guard=lambda: admission(low, None, Policy()),
                             guard_timeout_s=0.02) as s:
            return await s.run(["a"])

    result = run(go()).results[0]

    assert result.status == BLOCKED
    assert "900 MiB of RAM available" in result.error
    assert upstream.events == []


def test_async_guard_and_dynamic_slot_limit():
    upstream = FakeUpstream(default_latency=0.02)

    async def guard():
        return True

    async def go():
        async with scheduler(upstream, slots=4, guard=guard, slot_limit=lambda: 1) as s:
            return await s.run(["a", "b", "c"])

    report = run(go())

    assert upstream.max_active == 1         # the daemon lowered the usable slots to one
    assert all(r.ok for r in report.results)


def test_accounting_sums_upstream_usage_over_measured_wall_time():
    upstream = FakeUpstream(tokens={"a": 7, "b": 11, "c": 13}, default_latency=0.03)

    async def go():
        async with scheduler(upstream, slots=2) as s:
            return await s.run(["a", "b", "c"])

    report = run(go())
    aggregate = report.aggregate()

    assert [r.completion_tokens for r in report.results] == [7, 11, 13]
    assert aggregate["completion_tokens"] == 31
    assert aggregate["prompt_tokens"] == 9
    assert aggregate["usage_missing"] == 0
    assert aggregate["n"] == aggregate["ok"] == 3
    assert aggregate["wall_s"] == round(report.wall_s, 4)
    assert aggregate["aggregate_tok_s"] == round(31 / report.wall_s, 2)
    assert all(r.wall_s >= 0.02 for r in report.results)      # each waited on the upstream
    assert aggregate["busy_s"] == pytest.approx(sum(r.wall_s for r in report.results), abs=1e-3)
    assert 0 < aggregate["slot_utilisation"] <= 1.0
    assert report.wall_s >= max(r.finished_s for r in report.results) - 1e-6


def test_missing_usage_is_reported_as_unmeasured_not_estimated():
    upstream = FakeUpstream(tokens={"a": 5}, no_usage={"b"})

    async def go():
        async with scheduler(upstream) as s:
            return await s.run(["a", "b"])

    report = run(go())

    assert report.results[1].ok and report.results[1].text == "echo:b"
    assert report.results[1].completion_tokens is None
    assert report.aggregate()["completion_tokens"] == 5
    assert report.aggregate()["usage_missing"] == 1


def test_a_failed_task_is_a_clean_result_and_the_swarm_goes_on():
    upstream = FakeUpstream(fail={"bad"})

    async def boom(request):
        if json.loads(request.content)["messages"][-1]["content"] == "down":
            raise httpx.ConnectError("refused", request=request)
        return await upstream(request)

    async def go():
        async with ContinuousScheduler("http://fake", 2, transport=httpx.MockTransport(boom)) as s:
            return await s.run(["ok1", "bad", "down", "ok2"])

    report = run(go())

    assert [r.status for r in report.results] == [OK, FAILED, FAILED, OK]
    assert "HTTPStatusError" in report.results[1].error and "500" in report.results[1].error
    assert report.results[2].error.startswith("ConnectError")
    assert report.results[1].completion_tokens is None
    aggregate = report.aggregate()
    assert (aggregate["ok"], aggregate["failed"]) == (2, 2)
    assert aggregate["completion_tokens"] == 20         # only the two that succeeded


def test_cancel_a_queued_task_and_a_running_task():
    upstream = FakeUpstream(latency={"running": 0.3, "blocker": 0.3}, default_latency=0.01)

    async def go():
        async with scheduler(upstream, slots=2) as s:
            for p in ("running", "blocker", "queued", "after"):
                s.submit(Task(p, id=p))
            await asyncio.sleep(0.05)
            assert s.cancel("queued") is True       # still in the queue
            assert s.cancel("running") is True      # in flight
            assert s.cancel("nope") is False
            report = await s.join()
            assert s.cancel("after") is False       # already finished
            return report

    report = run(go())
    by_id = {r.id: r for r in report.results}

    assert by_id["running"].status == CANCELLED and "running" in by_id["running"].error
    assert by_id["queued"].status == CANCELLED and "queued" in by_id["queued"].error
    assert by_id["blocker"].status == OK and by_id["after"].status == OK
    assert ("start", "queued") not in upstream.events        # never reached the upstream
    assert report.aggregate()["cancelled"] == 2


def test_cancel_all_and_closing_with_work_queued():
    upstream = FakeUpstream(default_latency=0.3)

    async def go():
        async with scheduler(upstream, slots=1) as s:
            for p in ("a", "b", "c"):
                s.submit(p)
            await asyncio.sleep(0.03)
            assert s.cancel_all() == 3
            return await s.join()

    report = run(go())

    assert [r.status for r in report.results] == [CANCELLED] * 3
    assert [name for kind, name in upstream.events if kind == "start"] == ["a"]


def test_roles_carry_their_prompt_and_token_limit():
    upstream = FakeUpstream()

    async def go():
        async with scheduler(upstream, slots=1) as s:
            return await s.run([Task("fix it", role="coder"), Task("check it", role="reviewer", max_tokens=64),
                                Task("plain")])

    report = run(go())
    coder, reviewer, plain = upstream.bodies

    assert set(ROLES) == {"coder", "researcher", "reviewer", "tester"}
    assert coder["messages"][0] == {"role": "system", "content": ROLES["coder"].system_prompt}
    assert coder["messages"][1] == {"role": "user", "content": "fix it"}
    assert coder["max_tokens"] == ROLES["coder"].max_tokens
    assert reviewer["max_tokens"] == 64
    assert plain["messages"] == [{"role": "user", "content": "plain"}] and "max_tokens" not in plain
    assert [r.role for r in report.results] == ["coder", "reviewer", None]


def test_unknown_role_duplicate_id_and_use_outside_context_are_rejected():
    async def go():
        with pytest.raises(RuntimeError):
            ContinuousScheduler("http://fake").submit("x")
        async with scheduler(FakeUpstream()) as s:
            with pytest.raises(ValueError, match="unknown role"):
                s.submit(Task("x", role="poet"))
            s.submit(Task("x", id="same"))
            with pytest.raises(ValueError, match="duplicate"):
                s.submit(Task("y", id="same"))
            await s.join()

    run(go())


def test_legacy_scheduler_runs_on_the_continuous_one():
    upstream = FakeUpstream(latency={"slow": 0.2}, default_latency=0.01)
    legacy = SwarmScheduler(backend_url="http://fake", transport=httpx.MockTransport(upstream))

    report = legacy.run(["slow", "a", "b", "c"], slot_limit=2)

    assert [item["text"] for item in report["results"]] == ["echo:slow", "echo:a", "echo:b", "echo:c"]
    assert upstream.started_before_end_of("slow") == ["slow", "a", "b", "c"]
    assert report["aggregate"]["n"] == 4
