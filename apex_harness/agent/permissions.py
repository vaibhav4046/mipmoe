"""Permission engine: modes, deny > ask > allow rules, plan mode, destructive approval.

Order of evaluation for every tool call (first refusal wins):

1. Governance (``apex_harness.governance``): a policy denial is final. Nothing below
   can undo it: not a rule, not a hook, not a human approval.
2. ``deny`` rules, then a hook's deny.
3. Plan mode: only read-risk tools run until the plan is approved.
4. Destructive calls (write outside the repo, delete, shell with network,
   git push) need ``approval_required=True`` human approval. No mode, allow
   rule or hook approves them; with no approver they are refused.
5. ``ask`` rules / hook "ask", then ``allow`` rules / hook "allow", then the mode.

Modes: ``default`` (ask before write and exec), ``plan`` (read-only),
``acceptEdits`` (in-repo writes pass), ``dontAsk`` (anything that would ask is
refused; this is also what a headless run uses, because nobody can answer).
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass

from apex_harness.governance import PolicyDenied, enforce, guard_mcp_call

MODES = ("default", "plan", "acceptEdits", "dontAsk")
RESTRICTIVENESS = {"plan": 3, "dontAsk": 2, "default": 1, "acceptEdits": 0}
READ, WRITE, EXEC, DESTRUCTIVE = "read", "write", "exec", "destructive"
MCP_ACTION = "mcp"  # governance_action marker: route through guard_mcp_call
_SHELL_META = re.compile(r"[;&|<>`$\n]")
_RULE = re.compile(r"^(?P<tool>[\w*:-]+)(?:\((?P<pattern>.*)\))?$")


class ToolRefused(PermissionError):
    """A tool call was refused before it ran."""


class PermissionDenied(ToolRefused):
    """Refused by a rule, mode, hook, governance or a human."""


class ApprovalRequired(ToolRefused):
    """Needs a human approval and none is available."""


@dataclass(frozen=True)
class Risk:
    level: str
    reason: str = ""
    governance_action: str | None = None  # an action name from apex_harness.governance, or MCP_ACTION


@dataclass(frozen=True)
class ApprovalRequest:
    tool: str
    arguments: dict
    reason: str
    kind: str  # "destructive" | "ask" | "plan"
    approval_required: bool = True


Approver = Callable[[ApprovalRequest], bool]


def more_restrictive(a: str, b: str) -> str:
    return a if RESTRICTIVENESS[a] >= RESTRICTIVENESS[b] else b


def _rule_matches(rule: str, tool: str, primary: str) -> bool:
    found = _RULE.match(rule.strip())
    if not found:
        return False
    if found["tool"] not in ("*", tool):
        return False
    pattern = found["pattern"]
    if pattern is None:
        return True
    return fnmatch.fnmatchcase(primary.replace("\\", "/"), pattern)


class PermissionEngine:
    """Decides one call at a time. ``authorize`` returns, or raises ``ToolRefused``."""

    def __init__(
        self,
        mode: str = "default",
        *,
        allow: tuple[str, ...] = (),
        deny: tuple[str, ...] = (),
        ask: tuple[str, ...] = (),
        approver: Approver | None = None,
        agent_id: str | None = None,
        store=None,
    ) -> None:
        self.allow, self.deny, self.ask = tuple(allow), tuple(deny), tuple(ask)
        self.approver = approver
        self.agent_id = agent_id or os.environ.get("APEX_AGENT_ID")
        self.store = store
        self.denials: list[dict] = []
        self.mode = "default"
        self.set_mode(mode)

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown permission mode {mode!r} (choose from {', '.join(MODES)})")
        self.mode = mode

    def child(self, mode: str | None = None) -> PermissionEngine:
        """Engine for a subagent: same rules and governance, never less restrictive."""
        chosen = more_restrictive(self.mode, mode) if mode else self.mode
        clone = PermissionEngine(
            chosen, allow=self.allow, deny=self.deny, ask=self.ask,
            approver=self.approver, agent_id=self.agent_id, store=self.store,
        )
        clone.denials = self.denials  # one denial list per run
        return clone

    def _matches(self, rules: tuple[str, ...], tool: str, primary: str) -> bool:
        for rule in rules:
            if _rule_matches(rule, tool, primary):
                if rules is self.allow and tool == "bash" and _SHELL_META.search(primary):
                    continue  # "bash(git status*)" must not cover "git status; rm -rf ."
                return True
        return False

    def _refuse(self, exc: ToolRefused, tool: str) -> ToolRefused:
        self.denials.append({"tool": tool, "reason": str(exc)})
        return exc

    def _governance(self, tool: str, args: dict, risk: Risk) -> None:
        if not risk.governance_action:
            return
        try:
            if risk.governance_action == MCP_ACTION:
                guard_mcp_call(tool, args, agent_id=self.agent_id)
            else:
                enforce(self.agent_id, risk.governance_action, tool=tool,
                        body=json.dumps(args, sort_keys=True, default=str),
                        endpoint="agent", store=self.store)
        except PolicyDenied as exc:
            raise PermissionDenied(f"governance: {exc}") from exc

    def authorize(
        self, tool: str, args: dict, risk: Risk, primary: str = "",
        hook: tuple[str | None, str] = (None, ""),
    ) -> None:
        try:
            self._authorize(tool, args, risk, primary, hook)
        except ToolRefused as exc:
            raise self._refuse(exc, tool) from None

    def _authorize(self, tool, args, risk, primary, hook) -> None:
        self._governance(tool, args, risk)
        if self._matches(self.deny, tool, primary):
            raise PermissionDenied(f"{tool}: matches a deny rule")
        hook_decision, hook_reason = hook
        if hook_decision == "deny":
            raise PermissionDenied(f"{tool}: denied by hook: {hook_reason}")
        if self.mode == "plan" and risk.level != READ:
            raise PermissionDenied(
                f"{tool}: plan mode is read-only until the plan is approved (use exit_plan_mode)")
        if risk.level == DESTRUCTIVE:
            self._approve(tool, args, risk, "destructive")
            return
        asked = hook_decision == "ask" or self._matches(self.ask, tool, primary)
        if not asked:
            if risk.level == READ or hook_decision == "allow" or self._matches(self.allow, tool, primary):
                return
            if self.mode == "acceptEdits" and risk.level == WRITE:
                return
        self._approve(tool, args, risk, "ask")

    def require_human(self, tool: str, args: dict, reason: str) -> None:
        """A person must approve this one action; no mode, allow rule or hook can. Raises ``ToolRefused`` otherwise."""
        self.authorize(tool, args, Risk(DESTRUCTIVE, reason, "submit_external"))

    def _allowed_hint(self, tool: str) -> str:
        """What the model may run instead; without it a local model gives up on the tool after one refusal."""
        rules = [found["pattern"] for r in self.allow if (found := _RULE.match(r.strip())) and found["tool"] == tool and found["pattern"]]
        if not rules:
            return ""
        single = " (one command per call, no pipes, redirects or chaining)" if tool == "bash" else ""
        return f"; allowed without approval: {', '.join(rules)}{single}"

    def _approve(self, tool: str, args: dict, risk: Risk, kind: str) -> None:
        if self.mode == "dontAsk":
            raise PermissionDenied(f"{tool}: dontAsk mode refuses anything that would need approval ({risk.reason}){self._allowed_hint(tool)}")
        if self.approver is None:
            raise ApprovalRequired(
                f"{tool}: needs human approval ({risk.reason or risk.level}); no approver is available{self._allowed_hint(tool)}")
        if not self.approver(ApprovalRequest(tool, args, risk.reason or risk.level, kind)):
            raise PermissionDenied(f"{tool}: approval refused")

    def approve_plan(self, plan: str) -> str:
        """Leave plan mode when the human approves the plan; otherwise stay read-only."""
        if self.mode != "plan":
            return "not in plan mode"
        if self.mode == "dontAsk" or self.approver is None:
            raise self._refuse(ApprovalRequired("exit_plan_mode: plan not approved (no approver); still read-only"),
                               "exit_plan_mode")
        if not self.approver(ApprovalRequest("exit_plan_mode", {"plan": plan}, "approve plan", "plan")):
            raise self._refuse(PermissionDenied("exit_plan_mode: plan not approved; still read-only"),
                               "exit_plan_mode")
        self.set_mode("default")
        return "plan approved; permission mode is now default"
