"""Checkpointed long-horizon agent loop.

A JSON checkpoint is written (atomically) after every agent turn, so a crash
costs at most the turn in flight. ``run(..., resume=True)`` reloads the last
checkpoint and continues without re-running finished turns. Past a token
threshold the middle of the transcript is compacted; the system message and
first user message always stay first so the cached prefix stays valid.
Tool calls from the model go through the repair shield before the loop acts.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .. import router as base
from . import shield

SAFE_RUN_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
TurnFn = Callable[[list[dict]], dict]
Summarizer = Callable[[list[dict]], str]


@dataclass
class LoopState:
    run_id: str
    step: int = 0
    messages: list[dict] = field(default_factory=list)
    done: bool = False
    compactions: int = 0
    notes: list[str] = field(default_factory=list)


class Checkpointer:
    def __init__(self, root: str | Path, run_id: str) -> None:
        if not SAFE_RUN_ID.fullmatch(run_id):
            raise ValueError(f"invalid run_id: {run_id!r}")
        self.path = Path(root) / f"{run_id}.checkpoint.json"
        self.run_id = run_id

    def save(self, state: LoopState) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(self.path.name + ".tmp")
        temp.write_text(json.dumps(state.__dict__, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, self.path)

    def load(self) -> LoopState | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # a torn or missing checkpoint means start over, never half-resume
        return LoopState(**{k: data[k] for k in LoopState.__dataclass_fields__ if k in data})


def default_summary(dropped: list[dict]) -> str:
    """Deterministic fallback summary; swap in a model call via ``summarize``."""
    tools = sorted({c.get("function", {}).get("name", "") for m in dropped for c in m.get("tool_calls") or []})
    names = ", ".join(t for t in tools if t) or "none"
    return f"[compacted {len(dropped)} earlier messages; tools used: {names}]"


def compact(messages: list[dict], keep_tail: int = 6, summarize: Summarizer = default_summary) -> list[dict]:
    """Keep system + first user, summarise the middle, keep the last ``keep_tail`` messages."""
    head = [m for m in messages[:2] if m.get("role") in ("system", "user")]
    tail_start = max(len(head), len(messages) - keep_tail)
    while tail_start < len(messages) and messages[tail_start].get("role") == "tool":
        tail_start -= 1  # never orphan a tool result from its assistant call
        if tail_start <= len(head):
            return messages
    middle = messages[len(head):tail_start]
    if not middle:
        return messages
    return [*head, {"role": "user", "content": summarize(middle)}, *messages[tail_start:]]


class AgentLoop:
    def __init__(
        self, checkpointer: Checkpointer, turn: TurnFn, *, tools: list | None = None,
        compact_tokens: int = 24000, keep_tail: int = 6, summarize: Summarizer = default_summary,
        strict_schema: bool = False,
    ) -> None:
        self.cp, self.turn, self.tools = checkpointer, turn, tools or []
        self.compact_tokens, self.keep_tail = compact_tokens, keep_tail
        self.summarize, self.strict = summarize, strict_schema

    def run(self, messages: list[dict], max_steps: int = 50, resume: bool = True) -> LoopState:
        state = (resume and self.cp.load()) or LoopState(self.cp.run_id, messages=list(messages))
        while not state.done and state.step < max_steps:
            reply = self.turn(list(state.messages))  # may raise: the last checkpoint is the resume point
            state.messages.append(shield.shield_message(reply["message"], self.tools, self.strict, state.notes))
            state.messages.extend(reply.get("tool_messages") or [])
            state.step += 1
            state.done = bool(reply.get("done"))
            if base.estimate_tokens(state.messages) > self.compact_tokens:
                shorter = compact(state.messages, self.keep_tail, self.summarize)
                if len(shorter) < len(state.messages):
                    state.messages, state.compactions = shorter, state.compactions + 1
            self.cp.save(state)
        return state
