"""Trace grading via verifiers, and export of passing trajectories to clean JSONL.

A verifier is ``Callable[[Trace], Grade]`` over *recorded outcomes* (exit codes,
test results), never over the model's own claim of success. Only traces every
verifier passes are exported; failures stay out of the training/skill data.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{16,}|Bearer\s+[A-Za-z0-9._-]{16,}|ghp_[A-Za-z0-9]{20,})")
_KEEP = ("role", "content", "tool_calls", "tool_call_id", "name")


@dataclass(frozen=True)
class Trace:
    id: str
    task: str
    messages: list[dict]
    outcome: dict = field(default_factory=dict)  # recorded facts: exit_code, tests_passed, notes, steps


@dataclass(frozen=True)
class Grade:
    verifier: str
    passed: bool
    reason: str = ""


Verifier = Callable[[Trace], Grade]


def exit_code_zero(trace: Trace) -> Grade:
    code = trace.outcome.get("exit_code")
    return Grade("exit_code_zero", code == 0, f"exit_code={code!r}")


def tests_passed(trace: Trace) -> Grade:
    ok = trace.outcome.get("tests_passed") is True
    return Grade("tests_passed", ok, f"tests_passed={trace.outcome.get('tests_passed')!r}")


def no_tool_errors(trace: Trace) -> Grade:
    notes = trace.outcome.get("notes") or []
    return Grade("no_tool_errors", not notes, f"{len(notes)} unrepaired tool-call errors")


def has_final_answer(trace: Trace) -> Grade:
    last = next((m for m in reversed(trace.messages) if m.get("role") == "assistant"), None)
    text = (last or {}).get("content") or ""
    ok = bool(last) and bool(str(text).strip()) and not last.get("tool_calls")
    return Grade("has_final_answer", ok, "last assistant turn carries text and no pending tool call")


DEFAULT_VERIFIERS: tuple[Verifier, ...] = (exit_code_zero, no_tool_errors, has_final_answer)


def grade_trace(trace: Trace, verifiers: Iterable[Verifier] = DEFAULT_VERIFIERS) -> dict:
    grades = [v(trace) for v in verifiers]
    passed = sum(g.passed for g in grades)
    return {
        "trace": trace.id,
        "passed": bool(grades) and passed == len(grades),
        "score": round(passed / len(grades), 4) if grades else 0.0,
        "grades": [g.__dict__ for g in grades],
    }


def clean_message(message: dict) -> dict:
    out = {k: message[k] for k in _KEEP if message.get(k) not in (None, "", [])}
    if isinstance(out.get("content"), str):
        out["content"] = _SECRET.sub("[REDACTED]", _THINK.sub("", out["content"])).strip()
    return out


def export_passing(
    traces: Iterable[Trace], path: str | Path, verifiers: Iterable[Verifier] = DEFAULT_VERIFIERS,
) -> dict:
    """Write one JSON object per passing, de-duplicated trajectory. Returns counts."""
    verifiers = tuple(verifiers)
    seen: set[str] = set()
    counts = {"seen": 0, "exported": 0, "failed": 0, "duplicate": 0}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as out:
        for trace in traces:
            counts["seen"] += 1
            verdict = grade_trace(trace, verifiers)
            if not verdict["passed"]:
                counts["failed"] += 1
                continue
            messages = [clean_message(m) for m in trace.messages]
            digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode("utf-8")).hexdigest()
            if digest in seen:
                counts["duplicate"] += 1
                continue
            seen.add(digest)
            out.write(json.dumps({"id": trace.id, "task": trace.task, "messages": messages,
                                  "score": verdict["score"], "sha256": digest}, ensure_ascii=False) + "\n")
            counts["exported"] += 1
    return counts


def tool_sequence(trace: Trace) -> list[str]:
    return [c["function"]["name"] for m in trace.messages for c in m.get("tool_calls") or []
            if isinstance(c.get("function"), dict) and c["function"].get("name")]
