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
refused; this is also what a headless run uses, because nobody can answer),
``auto`` (in-repo writes and well-known test, build and Git commands pass) and
``yolo`` (step 4 changes: everything on this computer passes, deletes too).
In every mode, these ask a person: known commands that push, publish or use the network,
web pages, submitting, spending, and file tools that write outside the folder. This is a
guardrail, not a sandbox: a program or a test that the agent wrote and runs can do all of
that by itself, and no rule here can see it. So YOLO is for a folder that you can restore.
"""
from __future__ import annotations

import fnmatch
import glob
import json
import os
import posixpath
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from apex_harness.governance import PolicyDenied, enforce, guard_mcp_call

from .paths import PROTECTED_DIRS

MODES = ("default", "plan", "acceptEdits", "auto", "yolo", "dontAsk")
RESTRICTIVENESS = {"plan": 3, "dontAsk": 2, "default": 1, "acceptEdits": 0, "auto": -1, "yolo": -2}
LEAVES = frozenset({"submit_external", "spend", "mcp", "web"})     # governance actions that no mode approves
# One known command, no chaining: tests, linters, type checks, builds and local Git
_KNOWN = re.compile(r"(?:python(?:3|\.exe)? -m (?:pytest|unittest|ruff|mypy|black|isort|compileall)|pytest|ruff|mypy|black|isort|npm (?:test|run (?:test|lint|build|typecheck))"
                    r"|cargo (?:test|check|clippy|fmt|build)|go (?:test|vet|build)|git (?:add|commit|status|diff|log|show|branch|switch))(?: [^;&|<>`$\n]*)?")
READ, WRITE, EXEC, DESTRUCTIVE = "read", "write", "exec", "destructive"
MCP_ACTION = "mcp"  # governance_action marker: route through guard_mcp_call
_SHELL_META = re.compile(r"[;&|<>`$\n]")


def chains(command: str, windows: bool = os.name == "nt") -> bool:
    """A sign that starts another command or moves the output, outside the quotes of the shell that runs it.

    So ``python -c "import a; print(1)"`` is one command. In doubt the answer is yes, and a person is asked.
    """
    if re.search(r"[`$\n]", command):      # these work inside double quotes too
        return True
    if windows:
        # cmd.exe: each " turns quoting on or off, nothing escapes it, ' does not quote, ^ and % can change the quotes
        parts = command.split('"')
        if len(parts) % 2 == 1 and not command.startswith('"') and not re.search(r"[\^%]", command):
            command = "".join(parts[::2])
    else:
        command = re.sub(r"""(\\.)|"(?:\\.|[^"\\])*"|'[^']*'""", lambda m: m[1] or "", command)
    return bool(_SHELL_META.search(command))
_RULE = re.compile(r"^(?P<tool>[\w*:-]+)(?:\((?P<pattern>.*)\))?$")


# also: mypy --install-types downloads packages, pytest --pastebin uploads the output, and -F../x joins an option and a path
_WRITES_ELSEWHERE = re.compile(r"-o(?!neline)|--?(?:out|exec|toolexec|junit|prefix|report|log-file|target-dir|manifest-path|config|basetemp|rootdir|ext-diff|textconv|git-dir|work-tree|cache-dir|html|cov-report|confcutdir"
                               r"|ins(?!pect|tafail)|pastebin|python-e|script-shell|vettool)"
                               r"|-[A-Za-z]+(?=[/~]|\.\.)|(?:.*[=:])?(?:[A-Za-z]:|[/\\~])|.*%|(?:.*[=/\\])?\.\.(?:[/\\]|$)", re.I)


def is_known(command: str) -> bool:
    """A test, build or local Git command with nothing in it that writes to, or runs from, another place."""
    if not _KNOWN.fullmatch(command.strip()) or "^" in command:      # cmd.exe removes ^, so it can hide a word or a path
        return False
    lexer = shlex.shlex(command.replace("\\", "/"), posix=True)
    lexer.whitespace_split, lexer.commenters = True, ""
    if os.name == "nt":
        lexer.quotes = '"'      # cmd.exe: ' does not quote, so it must not join words into one here
    try:
        words = list(lexer)
    except ValueError:
        return False
    if words[0] != "git" and any(word.startswith("@") for word in words[1:]):      # mypy reads more arguments from @file
        return False
    if words[:2] in (["git", "switch"], ["git", "branch"]) and any(re.match(r"-[A-Za-z]*[fCM]|--(?:for|dis)", w) for w in words[2:]):
        return False        # these throw away changes or move a branch
    return not any(_WRITES_ELSEWHERE.match(word) for word in words[1:])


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


_PATH_TOOLS = frozenset({"read_file", "write_file", "edit_file", "grep", "chart"})
_KEYS = re.compile(r"(?:^|/)\.apex/auth(?:/|$)", re.I)      # the sign-in token and the phone keys: no tool reads or writes them


def _path_form(path: str) -> str:
    """The name that the file system sees: no ./ or //, no trailing dots or spaces, no stream name."""
    parts = posixpath.normpath(path.replace("\\", "/")).split("/")
    return "/".join(p if p in (".", "..") or (not i and re.fullmatch(r"[A-Za-z]:", p)) else p.split(":")[0].rstrip(". ")
                    for i, p in enumerate(parts))


def _commands(line: str) -> list[str]:
    """The commands of a line: split at ; & | and new lines outside quotes. In doubt, split everywhere."""
    if re.search(r"\$\(|`|\^", line):      # a command inside quotes can still run
        return re.split(r"[;&|\n]", line)
    quoted = r'"[^"]*"' if os.name == "nt" else r'"(?:\\.|[^"\\])*"|\'[^\']*\''      # cmd.exe does not quote with '
    found = [""]
    for token in re.findall(rf"{quoted}|.", line, re.S):
        if token in (";", "&", "|", "\n"):
            found.append("")
        else:
            found[-1] += token
    return found


def _forms(tool: str, primary: str) -> list[str]:
    """The ways that a deny or ask rule sees a call. More forms only mean more refusals and more questions."""
    if tool == "bash":
        texts = (primary, *_commands(primary))
        return [primary, *(" ".join(form.split()) for text in texts for form in (text, re.sub(r"[\^\"'`]", "", text)))]
    if tool not in _PATH_TOOLS:
        return [primary, primary.rstrip(".")]       # a web host
    return [primary, _path_form(primary)]      # the tools also pass the path as seen from the folder


def _rule_matches(rule: str, tool: str, primary: str, wide: bool = False) -> bool:
    """``wide``: for deny and ask rules, which must also see other spellings. An allow rule stays exact."""
    found = _RULE.match(rule.strip())
    if not found:
        return False
    if not (fnmatch.fnmatchcase(tool, found["tool"]) if wide else found["tool"] in ("*", tool)):
        return False
    pattern = found["pattern"]
    if pattern is None:
        return True
    if not wide:
        return fnmatch.fnmatchcase(primary.replace("\\", "/"), pattern)
    fold = str.casefold if os.name == "nt" else str
    want = fold(pattern.replace("\\", "/"))
    return any(fnmatch.fnmatchcase(fold(form.replace("\\", "/")), want) for form in _forms(tool, primary))


# a whole drive, the root or the home folder: nobody wants this from a model that misread a path
_HOME = r"[\\/]".join(re.escape(part) for part in re.split(r"[\\/]", str(Path.home())))
# a root or a home folder, then nothing but separators and "everything in it"
_ALL = (rf"\s['\"]?(?:/|~|\\|\$HOME|\$\{{HOME\}}|\$env:USERPROFILE|%USERPROFILE%|[A-Za-z]:|{_HOME})"
        r"['\"]?[\\/]*(?:\*(?:\.\*)?)?['\"]?(?=[\s;&|)]|$)")
_WIPE = re.compile(      # not "--rm": a flag is not the command. For cmd.exe ";" only separates the names that del takes
    rf"(?<![\w-])rm\b[^\n&|;]*{_ALL}"
    rf"|(?<![\w-])(?:rmdir|rd|del|erase)\b[^\n&|]*{_ALL}"
    rf"|\bRemove-Item\b[^\n;|]*{_ALL}"
    r"|\b(?:format(?:\.com)?\s+[A-Za-z]:|mkfs(?:\.\w+)?\b|dd\b[^\n]*\bof=/dev/(?:sd|nvme|hd)|diskpart\b|cipher\s+/w)", re.I)


def wipes_everything(command: str) -> bool:
    command = command.replace("\\\n", " ")      # a line that goes on in the next one
    return any(_WIPE.search(form) for form in (command, re.sub(r"[\^`]", "", command)))      # r^d is rd for cmd.exe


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
        self.parent: PermissionEngine | None = None
        self._mode = "default"
        self.set_mode(mode)

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown permission mode {mode!r} (choose from {', '.join(MODES)})")
        self._mode = mode

    @property
    def mode(self) -> str:
        """A subagent follows its parent at once when the person makes the mode stricter."""
        return more_restrictive(self.parent.mode, self._mode) if self.parent else self._mode

    def child(self, mode: str | None = None) -> PermissionEngine:
        """Engine for a subagent: same rules and governance, never less restrictive."""
        chosen = more_restrictive(self.mode, mode) if mode else self.mode
        clone = PermissionEngine(
            chosen, allow=self.allow, deny=self.deny, ask=self.ask,
            approver=self.approver, agent_id=self.agent_id, store=self.store,
        )
        clone.parent = self
        clone.denials = self.denials  # one denial list per run
        return clone

    def hidden(self, path: str) -> bool:
        """A rule forbids reading this file, so no search may show a line of it."""
        return bool(_KEYS.search(_path_form(path))) or self._matches(self.deny, "read_file", path)

    def _matches(self, rules: tuple[str, ...], tool: str, primary: str) -> bool:
        for rule in rules:
            if _rule_matches(rule, tool, primary, wide=rules is not self.allow):
                if (rules is self.allow and tool == "bash" and chains(primary)      # a rule that is this very command may hold them
                        and rule != f"bash({glob.escape(primary.replace(chr(92), '/'))})"):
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
        if tool in ("write_file", "edit_file") and risk.level == WRITE and PROTECTED_DIRS & set(_path_form(primary).casefold().split("/")):
            risk = Risk(DESTRUCTIVE, "writes inside a protected directory", "submit_external")     # also sub/.git/hooks
        self._governance(tool, args, risk)
        if self._matches(self.deny, tool, primary):
            raise PermissionDenied(f"{tool}: matches a deny rule")
        if tool in ("read_file", "write_file", "edit_file") and _KEYS.search(_path_form(primary)):
            raise PermissionDenied(f"{tool}: this file holds the sign-in keys of Apex")
        # "cat .env" must not get what read_file may not
        if tool == "bash" and risk.level == READ and any(self.hidden(word) for word in re.split(r"[\s=:]+", primary)[1:]):
            raise PermissionDenied("bash: the command reads a file that a deny rule hides")
        hook_decision, hook_reason = hook
        if hook_decision == "deny":
            raise PermissionDenied(f"{tool}: denied by hook: {hook_reason}")
        if self.mode == "plan" and (risk.level != READ or tool in ("browser_type", "browser_click")):     # an approved site is still not for Plan
            raise PermissionDenied(
                f"{tool}: plan mode is read-only until the plan is approved (use exit_plan_mode)")
        local = risk.governance_action not in LEAVES
        if risk.level == DESTRUCTIVE and not (self.mode == "yolo" and local and not (tool == "bash" and wipes_everything(primary))):
            self._approve(tool, args, risk, "destructive")
            return
        asked = hook_decision == "ask" or self._matches(self.ask, tool, primary)
        if not asked:
            if risk.level == READ or hook_decision == "allow" or self._matches(self.allow, tool, primary):
                return
            if self.mode in ("acceptEdits", "auto") and risk.level == WRITE:
                return
            if self.mode == "yolo" and local or self.mode == "auto" and tool == "bash" and is_known(primary):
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
        shown = ", ".join(re.sub(r"\[([*?\[])\]", r"\1", rule) for rule in rules)      # as the model must type it
        return f"; allowed without approval: {shown}{single}"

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
