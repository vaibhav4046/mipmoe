"""Continuous-batched swarm scheduler.

One dispatcher feeds up to N slots from a FIFO queue against an OpenAI-compatible
chat endpoint: the moment a request returns, its slot is given the next queued task -
no waiting for the rest of a batch. Tokens come from the upstream's `usage`; a response without it counts as
unmeasured, never as an estimate.
"""
from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import httpx

from apex_harness import auth
from apex_harness.swarm.roles import ROLES, Role

DEFAULT_SLOTS = 4
DEFAULT_GUARD_POLL_S = 0.5
OK, FAILED, CANCELLED, BLOCKED = "ok", "failed", "cancelled", "blocked"


@dataclass(frozen=True)
class Task:
    prompt: str
    role: str | None = None          # a name in ROLES; None sends the prompt alone
    max_tokens: int | None = None    # overrides the role's limit
    id: str | None = None


@dataclass(frozen=True)
class TaskResult:
    id: str
    index: int
    status: str
    role: str | None = None
    text: str = ""
    error: str | None = None
    prompt_tokens: int | None = None       # upstream usage; None when it reported none
    completion_tokens: int | None = None
    wall_s: float = 0.0                    # request time on its slot
    queued_s: float = 0.0                  # submit to dispatch
    slot: int | None = None
    started_s: float | None = None         # offsets from the scheduler's start
    finished_s: float | None = None

    @property
    def ok(self) -> bool:
        return self.status == OK

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SwarmReport:
    results: tuple[TaskResult, ...]
    wall_s: float
    slots: int

    def aggregate(self) -> dict:
        """Sums over the results. Tokens per second = reported tokens / measured wall time."""
        done = [r for r in self.results if r.ok]
        measured = [r for r in done if r.completion_tokens is not None]
        completion = sum(r.completion_tokens for r in measured)
        busy = sum(r.wall_s for r in self.results)
        counts = {status: sum(r.status == status for r in self.results)
                  for status in (OK, FAILED, CANCELLED, BLOCKED)}
        return {
            "n": len(self.results), **counts,
            "prompt_tokens": sum(r.prompt_tokens or 0 for r in done),
            "completion_tokens": completion,
            "usage_missing": len(done) - len(measured),
            "wall_s": round(self.wall_s, 4),
            "busy_s": round(busy, 4),
            "aggregate_tok_s": round(completion / self.wall_s, 2) if self.wall_s > 0 else 0.0,
            "slot_utilisation": round(busy / (self.wall_s * self.slots), 3) if self.wall_s > 0 else 0.0,
        }


@dataclass
class _Entry:
    task: Task
    index: int
    id: str
    future: asyncio.Future
    submitted: float
    cancelled: bool = False
    running: asyncio.Task | None = None


class ContinuousScheduler:
    """Keeps `slots` requests in flight from a queue. Use as an async context manager."""

    def __init__(self, backend_url: str, slots: int = DEFAULT_SLOTS, *,
                 transport: httpx.AsyncBaseTransport | None = None, model: str = "apex",
                 guard: Callable[[], object] | None = None,
                 slot_limit: Callable[[], int] | None = None,
                 guard_poll_s: float = DEFAULT_GUARD_POLL_S,
                 guard_timeout_s: float | None = None,
                 request_timeout_s: float | None = None,
                 roles: dict[str, Role] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.backend_url = backend_url.rstrip("/")
        self.slots = max(1, int(slots))
        self.model = model
        self.roles = ROLES if roles is None else roles
        self._transport, self._timeout = transport, request_timeout_s
        self._guard, self._slot_limit = guard, slot_limit
        self._guard_poll_s, self._guard_timeout_s = guard_poll_s, guard_timeout_s
        self._clock = clock
        self._entries: dict[str, _Entry] = {}
        self._results: list[TaskResult] = []
        self._queue: asyncio.Queue | None = None
        self._dispatcher_task: asyncio.Task | None = None
        self._active: set[asyncio.Task] = set()
        self._free_slots: list[int] = []
        self._wake: asyncio.Event | None = None
        self._client: httpx.AsyncClient | None = None
        self._t0 = 0.0
        self._last_finish = 0.0
        self.guard_reason = ""

    async def __aenter__(self) -> ContinuousScheduler:
        self._queue = asyncio.Queue()
        limits = httpx.Limits(max_connections=self.slots, max_keepalive_connections=self.slots)
        self._client = httpx.AsyncClient(timeout=self._timeout, limits=limits, transport=self._transport,
                                         **auth.client_options(self.backend_url))
        self._t0 = self._last_finish = self._clock()
        self._free_slots = list(range(self.slots))
        self._wake = asyncio.Event()
        self._dispatcher_task = asyncio.create_task(self._dispatcher())
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        pending = [self._dispatcher_task, *self._active]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for entry in self._entries.values():   # anything still queued when we leave
            if not entry.future.done():
                entry.future.set_result(self._result(entry, CANCELLED, error="scheduler closed"))
        await self._client.aclose()

    # -- submitting and cancelling -------------------------------------------------

    def submit(self, task: Task | str) -> asyncio.Future:
        """Queue one task; the future resolves to its TaskResult (it never raises)."""
        if self._queue is None:
            raise RuntimeError("use `async with ContinuousScheduler(...)` before submit()")
        task = Task(task) if isinstance(task, str) else task
        if task.role is not None and task.role not in self.roles:
            raise ValueError(f"unknown role {task.role!r}; roles: {', '.join(self.roles)}")
        index = len(self._entries)
        task_id = task.id or f"t{index}"
        if task_id in self._entries:
            raise ValueError(f"duplicate task id {task_id!r}")
        entry = _Entry(task, index, task_id, asyncio.get_running_loop().create_future(), self._clock())
        self._entries[task_id] = entry
        self._queue.put_nowait(entry)
        return entry.future

    def cancel(self, task_id: str) -> bool:
        """Cancel a queued or running task. False when it is unknown or already finished."""
        entry = self._entries.get(task_id)
        if entry is None or entry.future.done():
            return False
        entry.cancelled = True
        if entry.running is not None:
            entry.running.cancel()
        self._wake.set()
        return True

    def cancel_all(self) -> int:
        return sum(self.cancel(task_id) for task_id in list(self._entries))

    async def join(self) -> SwarmReport:
        """Wait for everything submitted so far, then report."""
        await asyncio.gather(*(entry.future for entry in self._entries.values()))
        return self.report()

    async def run(self, tasks: list[Task | str]) -> SwarmReport:
        for task in tasks:
            self.submit(task)
        return await self.join()

    def report(self) -> SwarmReport:
        results = tuple(sorted(self._results, key=lambda r: r.index))
        return SwarmReport(results, self._last_finish - self._t0, self.slots)

    # -- dispatching --------------------------------------------------------------

    def _limit(self) -> int:
        """Slots usable right now: the configured count, lowered by slot_limit() if given."""
        if self._slot_limit is None:
            return self.slots
        return max(1, min(self.slots, int(self._slot_limit())))

    async def _guard_verdict(self) -> str:
        """Empty when the guard admits work, else its reason."""
        if self._guard is None:
            return ""
        verdict = self._guard()
        if inspect.isawaitable(verdict):
            verdict = await verdict
        allowed, why = verdict if isinstance(verdict, tuple) else (bool(verdict), "")
        return "" if allowed else (why or "admission guard")

    async def _wait_for_slot(self, entry: _Entry) -> str:
        """Hold the head of the queue until a slot is free and the guard admits it.

        Returns "" when it may run, or the guard's reason once guard_timeout_s has passed.
        """
        blocked_since: float | None = None
        while not entry.cancelled:
            if len(self._active) < self._limit():
                reason = await self._guard_verdict()
                if not reason:
                    return ""
                self.guard_reason = reason
                blocked_since = self._clock() if blocked_since is None else blocked_since
                if (self._guard_timeout_s is not None
                        and self._clock() - blocked_since >= self._guard_timeout_s):
                    return reason
            self._wake.clear()
            try:   # woken by a finished request or a cancel; the poll catches guard changes
                await asyncio.wait_for(self._wake.wait(), timeout=self._guard_poll_s)
            except asyncio.TimeoutError:
                pass
        return ""

    async def _dispatcher(self) -> None:
        while True:
            entry: _Entry = await self._queue.get()
            reason = await self._wait_for_slot(entry)
            if entry.cancelled:
                self._finish(entry, self._result(entry, CANCELLED, error="cancelled while queued"))
            elif reason:
                self._finish(entry, self._result(entry, BLOCKED, error=f"admission blocked: {reason}"))
            else:
                slot = self._free_slots.pop(0)
                running = asyncio.create_task(self._dispatch(entry, slot))
                self._active.add(running)
                running.add_done_callback(lambda done, slot=slot: self._release(done, slot))

    def _release(self, done: asyncio.Task, slot: int) -> None:
        self._active.discard(done)
        self._free_slots.append(slot)
        self._free_slots.sort()
        self._wake.set()

    async def _dispatch(self, entry: _Entry, slot: int) -> None:
        started = self._clock()
        if entry.cancelled:   # cancelled between leaving the queue and reaching its slot
            self._finish(entry, self._result(entry, CANCELLED, error="cancelled while queued"))
            return
        entry.running = asyncio.create_task(self._request(entry.task))
        fields: dict = {}
        try:
            fields = await entry.running
            status = OK
        except asyncio.CancelledError:
            if not entry.cancelled:   # the worker itself is being shut down
                raise
            status, fields = CANCELLED, {"error": "cancelled while running"}
        except Exception as exc:      # one bad task must not take the swarm down
            status, fields = FAILED, {"error": f"{type(exc).__name__}: {exc}"}
        finished = self._clock()
        self._finish(entry, self._result(
            entry, status, slot=slot, wall_s=finished - started, queued_s=started - entry.submitted,
            started_s=started - self._t0, finished_s=finished - self._t0, **fields))

    def _result(self, entry: _Entry, status: str, **fields: object) -> TaskResult:
        fields.setdefault("queued_s", self._clock() - entry.submitted)
        return TaskResult(id=entry.id, index=entry.index, status=status, role=entry.task.role, **fields)

    def _finish(self, entry: _Entry, result: TaskResult) -> None:
        self._last_finish = self._clock()
        self._results.append(result)
        if not entry.future.done():
            entry.future.set_result(result)

    def _payload(self, task: Task) -> dict:
        role = self.roles[task.role] if task.role is not None else None
        messages = [{"role": "user", "content": task.prompt}]
        if role is not None:
            messages.insert(0, {"role": "system", "content": role.system_prompt})
        payload: dict = {"model": self.model, "messages": messages, "stream": False}
        max_tokens = task.max_tokens if task.max_tokens is not None else (role.max_tokens if role else None)
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        return payload

    async def _request(self, task: Task) -> dict:
        response = await self._client.post(
            f"{self.backend_url}/v1/chat/completions", json=self._payload(task))
        response.raise_for_status()
        data = response.json()
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        return {
            "text": str((choice.get("message") or {}).get("content") or ""),
            "prompt_tokens": _count(usage.get("prompt_tokens")),
            "completion_tokens": _count(usage.get("completion_tokens")),
        }


def _count(value: object) -> int | None:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
