"""Hook registry: callbacks around tool calls, prompts, compaction and stop.

Events: ``PreToolUse``, ``PostToolUse``, ``UserPromptSubmit``, ``PreCompact``,
``Stop``. A hook may deny a call, ask for approval, rewrite the arguments or
add context. A hook's "allow" only stands in for a user approval of an
ordinary call: it never overrides a deny rule, plan mode, governance or the
destructive-action approval (see ``permissions.PermissionEngine``). A hook that
raises or exits with a code other than 0 or 2 is a non-blocking error and is
recorded in ``HookRegistry.errors``; enforcement belongs in deny rules and
governance, not in hooks.

Command hooks follow the documented shape: JSON on stdin, exit code 2 blocks
with stderr as the reason, exit 0 may print JSON ``hookSpecificOutput``.
"""
from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field

EVENTS = ("PreToolUse", "PostToolUse", "UserPromptSubmit", "PreCompact", "Stop")
_PLAIN = re.compile(r"^[\w ,|-]*$")
DECISIONS = ("allow", "ask", "deny")


@dataclass(frozen=True)
class HookResult:
    decision: str | None = None
    reason: str = ""
    updated_input: dict | None = None
    context: str = ""


HookFn = Callable[[dict], "HookResult | None"]


@dataclass
class PreOutcome:
    decision: str | None = None
    reason: str = ""
    updated_input: dict | None = None
    context: str = ""


def _matches(matcher: str, name: str) -> bool:
    if matcher in ("", "*"):
        return True
    if _PLAIN.match(matcher):
        return name in {part.strip() for part in re.split(r"[|,]", matcher)}
    return re.search(matcher, name) is not None


@dataclass
class HookRegistry:
    hooks: dict[str, list[tuple[str, HookFn]]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def add(self, event: str, fn: HookFn, matcher: str = "*") -> None:
        if event not in EVENTS:
            raise ValueError(f"unknown hook event {event!r} (choose from {', '.join(EVENTS)})")
        self.hooks.setdefault(event, []).append((matcher, fn))

    def run(self, event: str, payload: dict, name: str = "") -> list[HookResult]:
        results = []
        for matcher, fn in self.hooks.get(event, []):
            if not _matches(matcher, name):
                continue
            try:
                result = fn({"hook_event_name": event, **payload})
            except Exception as exc:  # noqa: BLE001 - a broken hook must not stop the agent
                self.errors.append(f"{event} hook {getattr(fn, '__name__', 'hook')}: {type(exc).__name__}: {exc}")
                continue
            if isinstance(result, HookResult):
                results.append(result)
        return results

    def pre_tool(self, tool: str, args: dict) -> PreOutcome:
        """Merge PreToolUse results: deny beats ask beats allow; later rewrites win."""
        out = PreOutcome()
        rank = {None: 0, "allow": 1, "ask": 2, "deny": 3}
        contexts = []
        for result in self.run("PreToolUse", {"tool_name": tool, "tool_input": args}, tool):
            if result.decision in DECISIONS and rank[result.decision] > rank[out.decision]:
                out.decision, out.reason = result.decision, result.reason
            if result.updated_input is not None:
                out.updated_input = result.updated_input
            if result.context:
                contexts.append(result.context)
        out.context = "\n".join(contexts)
        return out

    def context_for(self, event: str, payload: dict, name: str = "") -> str:
        return "\n".join(r.context for r in self.run(event, payload, name) if r.context)


def command_hook(argv: list[str], timeout: float = 10.0) -> HookFn:
    """Wrap an external program as a hook (no shell)."""

    def hook(payload: dict) -> HookResult | None:
        done = subprocess.run(
            argv, input=json.dumps(payload), capture_output=True, text=True,
            timeout=timeout, check=False,
        )
        if done.returncode == 2:
            return HookResult("deny", done.stderr.strip() or "blocked by hook")
        if done.returncode != 0:
            raise RuntimeError(f"exit {done.returncode}: {done.stderr.strip()[:200]}")
        if not done.stdout.strip():
            return None
        out = json.loads(done.stdout).get("hookSpecificOutput") or {}
        decision = out.get("permissionDecision")
        return HookResult(
            decision if decision in DECISIONS else None,
            str(out.get("permissionDecisionReason") or ""),
            out.get("updatedInput") if isinstance(out.get("updatedInput"), dict) else None,
            str(out.get("additionalContext") or ""),
        )

    return hook
