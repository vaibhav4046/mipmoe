"""Built-in tools and the registry every call goes through.

``ToolRegistry.call`` is the only way a tool runs: allowlist check, PreToolUse
hooks (which may rewrite the arguments), risk classification of the *final*
arguments, permission engine, the tool, PostToolUse hooks. Tools raise
``ToolError`` for ordinary failures (bad path, anchor not unique); permission
refusals raise ``ToolRefused``. File edits are snapshotted so ``rewind`` can
undo them (shell side effects are not tracked, like any editor-level undo).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .. import offline
from ..vault.text import DOCUMENT_SUFFIXES, MARKS, NO_PAGE_TEXT, UNREADABLE, DocumentError, document_text
from .editing import loose_match, nearest, syntax_note
from .folder_index import FolderIndex
from .hooks import HookRegistry
from .jobs import run_tree
from .paths import PathEscape, resolve_inside
from .permissions import (
    DESTRUCTIVE, EXEC, MCP_ACTION, READ, WRITE, PermissionEngine, Risk, ToolRefused,
)
from .shellenv import git_runs_programs
from .skills import SkillError, SkillStore

OUTPUT_CHARS = 20_000
BASH_TIMEOUT_S = 120.0
MAX_MATCHES = 200
_READ_COMMANDS = frozenset({"ls", "dir", "pwd", "cat", "type", "head", "tail", "wc", "echo"})
_GIT_READS = frozenset({"status", "diff", "log", "show", "rev-parse", "ls-files"})
_GIT_FLAGS = frozenset({  # git accepts any unique prefix of an option (--out writes a file), so only whole known names pass
    "--stat", "--shortstat", "--numstat", "--oneline", "--short", "--porcelain", "--name-only", "--name-status", "--cached",
    "--staged", "--graph", "--all", "--no-color", "--abbrev-ref", "--show-toplevel", "--branch"})
_SHORT_FLAG = re.compile(r"-[A-Za-z0-9]+", re.ASCII)
_PLAIN_PATH = re.compile(r"[\w@][\w./@~+-]*|\.[\w/][\w./@~+-]*|\.", re.ASCII)
_EXE = r"(?:\.(?:exe|cmd|bat|ps1))?"
_GIT = rf"\bgit{_EXE}[\"']?(?:\s+-[^\s;&|]+(?:\s+[^\s;&|-][^\s;&|]*)??)*\s+"      # git -C folder push, git.exe push
_PUSH = re.compile(
    rf"{_GIT}(?:push|send-email|send-pack)\b|\bgh{_EXE}\s+(?!(?:auth\s+status|--version|help)\b)\w+|\b(?:docker|podman){_EXE}\s+(?:push|login)\b"
    rf"|\b(?:npm|pnpm|yarn|bun|cargo|poetry|uv|flit|hatch|gem|dotnet|nuget){_EXE}\s+(?:nuget\s+)?(?:publish|push|upload|unpublish)\b|\btwine\b"
    rf"|\b(?:vercel|netlify|wrangler|firebase|flyctl|fly|heroku|surge|convex){_EXE}\b", re.I)
_DELETE = re.compile(
    r"\b(rm|rmdir|del|erase|rd|remove-item|shred|mkfs|format-volume|dd|truncate)\b"
    # the disk command: `format` where a command starts, or before a drive letter; not `ruff format` or `--format=`
    r"|(?:^|[;&|(\n\"'`]|/[ck]\s)\s*(?:[^\s;&|\"']*[\\/])?format(?:\.com|\.exe)?(?=[\s\"')]|$)"
    r"|(?<![\w-])format(?:\.com|\.exe)?\s+(?:/\S+\s+)*[\"']?[a-z]:(?=$|[\s\"'&|;)]|/[a-z])"
    r"|\bgit\s+(clean|reset\s+--hard|branch\s+-D)\b|--basetemp\b", re.I)  # pytest empties its --basetemp folder
_NETWORK = re.compile(
    r"\b(curl|wget|invoke-webrequest|iwr|invoke-restmethod|irm|nc|ncat|ssh|scp|sftp|ftp|telnet|rsync|rclone|certutil|bitsadmin|start-bitstransfer"
    r"|mshta|winget|choco|scoop|npx|bunx|uvx|pipx|nslookup|dig|net\s+use|webclient|httpclient|tcpclient|socket|urllib|urlopen|http\.server|smtplib|requests)\b"
    rf"|\b(?:pip3?|npm|pnpm|yarn|bun|cargo|go|uv|poetry|gem|dotnet|conda|mamba){_EXE}\s+(?:install|i|ci|add|get|update|upgrade|download|sync|restore|pip|exec|dlx)\b"
    rf"|{_GIT}(?:clone|fetch|pull|remote|ls-remote|submodule|archive\s+--remote)\b", re.I)


class ToolError(ValueError):
    """The call was allowed but could not be carried out."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[[dict], str]
    classify: Callable[[dict], Risk]
    primary: Callable[[dict], str] = lambda args: ""

    def spec(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


def _clip(text: str, limit: int = OUTPUT_CHARS, ends: bool = False) -> str:
    """``ends``: keep the start and the end, for command output, where the failure is the last thing."""
    if len(text) <= limit:
        return text
    if ends:
        head = limit // 3
        return f"{text[:head]}\n[{len(text) - limit} chars left out here; run a narrower command to see them]\n{text[head - limit:]}"
    return text[:limit] + f"\n[truncated {len(text) - limit} chars; read_file takes offset and limit]"


def _is_plain_read(command: str) -> bool:
    """A known read command whose every argument is a known flag or a plain relative path.

    Quotes, wildcards, variables and escapes are never free: each shell expands them in its own way, and a filter that
    looks for bad characters misses some. The glob, grep and read_file tools cover those cases without a shell.
    ponytail: a symlink that already exists in the workspace is followed; resolve the paths if that matters.
    """
    name, *args = command.strip().split(" ")
    is_git = name == "git" and bool(args) and args[0] in _GIT_READS
    if is_git:
        args = args[1:]
    elif name not in _READ_COMMANDS:
        return False
    return all(_is_plain_argument(arg, name, is_git) for arg in args if arg)


def _is_plain_argument(arg: str, name: str, is_git: bool) -> bool:
    if arg.startswith("-"):
        return arg in _GIT_FLAGS if arg.startswith("--") else bool(_SHORT_FLAG.fullmatch(arg)) and not (is_git and arg[1] == "O")
    if os.name == "nt":
        if name == "dir" and re.fullmatch(r"/[A-Za-z]", arg, re.ASCII):
            return True
        arg = arg.replace("\\", "/")
    if is_git:
        arg = arg.replace(":", "/", 1) if not re.match(r"[A-Za-z]:|:", arg) else arg    # HEAD:src/a.py
    parts = arg.split("/")
    return bool(_PLAIN_PATH.fullmatch(arg)) and not any(len(p) > 1 and not p.strip(".") for p in parts)


MAX_COMMAND = 8191      # the limit of cmd.exe; it also bounds the time of the patterns


def classify_bash(command: str) -> Risk:
    if len(command) > MAX_COMMAND:
        return Risk(DESTRUCTIVE, "is too long to check", "submit_external")
    forms = (command, re.sub(r"[\^\"'`]", "", command))      # the shell removes these signs, so a word can hide behind them

    def found(pattern: re.Pattern) -> bool:
        return any(pattern.search(form) for form in forms)

    if found(_PUSH):
        return Risk(DESTRUCTIVE, "pushes or publishes outside the machine", "submit_external")
    if found(_DELETE):
        return Risk(DESTRUCTIVE, "deletes or overwrites data", "delete_weights")
    if found(_NETWORK):
        return Risk(DESTRUCTIVE, "uses the network", "submit_external")
    if _is_plain_read(command):
        return Risk(READ, "read-only command", "read")
    return Risk(EXEC, "runs a shell command", "bench")


def offline_refusal(command: str) -> str:
    """Why private mode does not run this command, or "". It knows the usual network programs, not every program."""
    if offline.on() and (_NETWORK.search(command) or _PUSH.search(command)):
        return "private mode is on (APEX_OFFLINE or setup.json): this command uses the network, so Apex does not run it."
    return ""


def _text_only(target: Path) -> None:
    if target.suffix.lower() in DOCUMENT_SUFFIXES or target.suffix.lower() in UNREADABLE:
        raise ToolError(f"Apex cannot write {target.suffix} files. Write a new .md, .txt or .csv file instead.")


def _schema(**props: dict) -> dict:
    return {"type": "object", "properties": props, "required": [k for k, v in props.items() if not v.pop("optional", False)]}


def _s(desc: str, **extra) -> dict:
    return {"type": "string", "description": desc, **extra}


class ToolRegistry:
    def __init__(
        self,
        workspace: str | Path,
        engine: PermissionEngine,
        hooks: HookRegistry | None = None,
        *,
        skills: SkillStore | None = None,
        allowed: frozenset[str] | None = None,
        disallowed: frozenset[str] = frozenset(),
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.engine, self.hooks, self.skills = engine, hooks or HookRegistry(), skills
        self.allowed, self.disallowed = allowed, disallowed
        self.tools: dict[str, Tool] = {}
        self.snapshots: list[tuple[Path, str | None]] = []
        self.todos: list[dict] = []
        self.background: Callable[[str, float], str] | None = None      # set by the agent that owns this registry
        self.front: set | None = None
        self.index = FolderIndex(self.workspace, self._lines_of, marks=MARKS)      # reads nothing until the first search
        self.output_chars = OUTPUT_CHARS
        self._register_builtins()

    # -- registry -----------------------------------------------------------
    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def names(self) -> list[str]:
        return [n for n in self.tools
                if (self.allowed is None or n in self.allowed) and n not in self.disallowed]

    def specs(self) -> list[dict]:
        return [self.tools[n].spec() for n in sorted(self.names())]

    def child(self, engine: PermissionEngine, allowed: frozenset[str] | None, disallowed: frozenset[str]) -> ToolRegistry:
        """Registry for a subagent: same tools, its own engine, allowlist only narrows."""
        clone = ToolRegistry.__new__(ToolRegistry)
        clone.workspace, clone.hooks, clone.skills = self.workspace, self.hooks, self.skills
        clone.engine, clone.output_chars = engine, self.output_chars
        clone.tools, clone.snapshots, clone.todos = dict(self.tools), self.snapshots, []
        clone.index = self.index
        parent = set(self.names())
        clone.allowed = frozenset(parent if allowed is None else parent & allowed)
        clone.disallowed = frozenset(self.disallowed | disallowed)
        return clone

    def call(self, name: str, args: dict) -> str:
        if name not in self.tools or name not in self.names():
            raise ToolRefused(f"tool {name!r} is not available here (available: {', '.join(sorted(self.names()))})")
        if not isinstance(args, dict):
            raise ToolError(f"{name}: arguments must be an object")
        tool = self.tools[name]
        pre = self.hooks.pre_tool(name, args)
        final = pre.updated_input if pre.updated_input is not None else args
        self.engine.authorize(name, final, tool.classify(final), tool.primary(final), (pre.decision, pre.reason))
        out = _clip(tool.run(final), self.output_chars, ends=name == "bash")
        extra = self.hooks.context_for("PostToolUse", {"tool_name": name, "tool_input": final, "tool_response": out}, name)
        return f"{out}\n[hook] {extra}" if extra else out

    # -- paths --------------------------------------------------------------
    def _inside(self, path: str, *, protect: bool) -> Path:
        try:
            return resolve_inside(self.workspace, path, protect=protect)
        except PathEscape as exc:
            raise ToolError(str(exc)) from exc

    def _locate(self, path: str) -> tuple[Path, bool]:
        """(resolved path, inside the workspace). Absolute paths may point outside."""
        candidate = Path(path).expanduser()
        if candidate.is_absolute():
            target = candidate.resolve()
            return target, target == self.workspace or self.workspace in target.parents
        return self._inside(path, protect=False), True

    def _write_risk(self, args: dict) -> Risk:
        try:
            target, inside = self._locate(str(args.get("path", "")))
        except ToolError as exc:
            return Risk(WRITE, str(exc), "draft")  # run() raises the real error
        if not inside:
            return Risk(DESTRUCTIVE, "writes outside the repository", "submit_external")
        parts = target.relative_to(self.workspace).parts
        if parts and parts[0].lower() in (".git", ".hg", ".svn", ".apex"):
            return Risk(DESTRUCTIVE, "writes inside a protected directory", "submit_external")
        return Risk(WRITE, "edits a file in the repository", "draft")

    def _snapshot(self, target: Path) -> None:
        old = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else None
        self.snapshots.append((target, old))

    def rewind(self, count: int = 1) -> list[str]:
        """Undo the last ``count`` tracked edits; returns the paths restored."""
        restored = []
        for _ in range(max(0, min(count, len(self.snapshots)))):
            target, old = self.snapshots.pop()
            if old is None:
                target.unlink(missing_ok=True)
            else:
                target.write_text(old, encoding="utf-8", newline="")
            restored.append(str(target))
        return restored

    # -- built-in tools -----------------------------------------------------
    def _read_file(self, args: dict) -> str:
        target = self._inside(str(args.get("path", "")), protect=False)
        if not target.is_file():
            raise ToolError(f"not a file: {args.get('path')}")
        lines = self._lines_of(target)
        start = max(0, int(args.get("offset") or 0))
        stop = start + int(args["limit"]) if args.get("limit") else len(lines)
        shown = [f"{i + 1}\t{line}" for i, line in enumerate(lines[start:stop], start)]
        mark = MARKS.get(target.suffix.lower())
        if mark and shown and not mark.fullmatch(lines[start]):
            if before := next((m[1] for line in reversed(lines[:start]) if (m := mark.fullmatch(line))), None):
                shown.insert(0, f"(this part starts on {before})")
        return "\n".join(shown)

    def _lines_of(self, target: Path) -> list[str]:
        suffix = target.suffix.lower()
        if suffix in UNREADABLE:
            raise ToolError(f"{target.name} cannot be read: it is {UNREADABLE[suffix]}.")
        if suffix not in DOCUMENT_SUFFIXES:
            return target.read_text(encoding="utf-8", errors="replace").splitlines()
        try:
            return document_text(target).splitlines()
        except DocumentError as exc:
            raise ToolError(f"{target.name} cannot be read: {exc}.") from exc

    def _write_file(self, args: dict) -> str:
        target, inside = self._locate(str(args.get("path", "")))
        content = args.get("content")
        if not isinstance(content, str):
            raise ToolError("write_file needs a string 'content'")
        _text_only(target)
        self._snapshot(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="")
        return f"wrote {len(content)} chars to {args['path']}" + syntax_note(target.suffix, content)

    def _edit_file(self, args: dict) -> str:
        target, _ = self._locate(str(args.get("path", "")))
        old, new = args.get("old"), args.get("new")
        if not isinstance(old, str) or not isinstance(new, str) or not old:
            raise ToolError("edit_file needs non-empty string 'old' and string 'new'")
        if not target.is_file():
            raise ToolError(f"not a file: {args.get('path')}")
        _text_only(target)
        with target.open(encoding="utf-8", errors="replace", newline="") as handle:
            text = handle.read()
        crlf = "\r\n" in text      # work with plain line ends, and write the file back as it was
        text, old, new = text.replace("\r\n", "\n"), old.replace("\r\n", "\n"), new.replace("\r\n", "\n")
        count = text.count(old)
        if count == 0:
            if (found := loose_match(text, old, new)) is None:
                raise ToolError("'old' text not found; copy it exactly from the file." + nearest(text, old))
            old, new = found
            count = text.count(old)
        if count > 1 and not args.get("replace_all"):
            raise ToolError(f"'old' text occurs {count} times; make it longer or set replace_all")
        self._snapshot(target)
        changed = text.replace(old, new)
        target.write_text(changed.replace("\n", "\r\n") if crlf else changed, encoding="utf-8", newline="")
        return f"edited {args['path']} ({count} replacement{'s' if count != 1 else ''})" + syntax_note(target.suffix, changed)

    def _glob(self, args: dict) -> str:
        pattern = self._relative_pattern(args.get("pattern"))
        hits = sorted(p.relative_to(self.workspace).as_posix() for p in self.workspace.glob(pattern)
                      if ".git" not in p.relative_to(self.workspace).parts)
        return "\n".join(hits[:MAX_MATCHES]) or "no matches"

    def _relative_pattern(self, value: object) -> str:
        pattern = str(value or "")
        if not pattern or pattern.startswith(("/", "\\")) or ".." in pattern or ":" in pattern:
            raise ToolError("pattern must be relative, without '..'")
        return pattern

    def _grep(self, args: dict) -> str:
        try:
            rx = re.compile(str(args.get("pattern", "")))
        except re.error as exc:
            raise ToolError(f"bad regex: {exc}") from exc
        root = self._inside(str(args.get("path") or "."), protect=False)
        pattern = self._relative_pattern(args.get("glob") or "**/*")
        files = [root] if root.is_file() else sorted(root.glob(pattern))
        out, unread = [], []        # unread: "no matches" must not be read as "not in the documents"
        for path in files:
            if not path.is_file() or ".git" in path.relative_to(self.workspace).parts or not path.resolve().is_relative_to(self.workspace):
                continue        # a link that leads out of the folder is not followed
            name, suffix, page = path.relative_to(self.workspace).as_posix(), path.suffix.lower(), ""
            if self.engine.hidden(name):
                continue
            try:
                if suffix in DOCUMENT_SUFFIXES or suffix in UNREADABLE:
                    lines = self._lines_of(path)
                    if scanned := lines.count(NO_PAGE_TEXT):
                        unread.append(f"{name}: {scanned} scanned or empty page(s)")
                else:
                    lines = path.read_text(encoding="utf-8").splitlines()
            except ToolError as exc:
                unread.append(str(exc))
                continue
            except (OSError, UnicodeDecodeError):
                continue
            for number, line in enumerate(lines, 1):
                if suffix in MARKS and (mark := MARKS[suffix].fullmatch(line)):
                    page = f"[{mark[1]}] "
                elif rx.search(line):
                    out.append(f"{name}:{number}:{page}{line[:300]}")
            if len(out) >= MAX_MATCHES:
                break
        found = "\n".join(out[:MAX_MATCHES]) or "no matches"
        return found + ("\n(not searched: " + "; ".join(unread[:20]) + ")" if unread else "")

    def _search_files(self, args: dict) -> str:
        query = str(args.get("query", "")).strip()
        if not query:
            raise ToolError("search_files needs a query")
        return self.index.search(query, self.engine.hidden)

    def _bash_risk(self, args: dict) -> Risk:
        command = str(args.get("command", ""))
        risk = classify_bash(command)
        if risk.level == READ and command.strip().startswith("git ") and git_runs_programs(self.workspace):
            return Risk(EXEC, "runs Git, and the settings of this repository start other programs", "bench")
        return risk

    def _bash(self, args: dict) -> str:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ToolError("bash needs a non-empty 'command'")
        if why := offline_refusal(command):
            raise ToolError(why)
        if args.get("background") is True and self.background:
            return self.background(command, float(args.get("timeout") or 3600))
        timeout = min(float(args.get("timeout") or BASH_TIMEOUT_S), BASH_TIMEOUT_S)
        try:
            done = run_tree(command, self.workspace, timeout, self.front)
        except subprocess.TimeoutExpired as exc:
            raise ToolError(f"command timed out after {timeout}s") from exc
        return f"exit {done.returncode}\n{done.stdout}{done.stderr}"

    def _todo_write(self, args: dict) -> str:
        todos = args.get("todos")
        if not isinstance(todos, list) or not all(isinstance(t, dict) and "content" in t for t in todos):
            raise ToolError("todos must be a list of {content, status}")
        self.todos = [{"content": str(t["content"]), "status": str(t.get("status", "pending"))} for t in todos]
        return json.dumps(self.todos)

    def _load_skill(self, args: dict) -> str:
        if self.skills is None:
            raise ToolError("no skill store")
        try:
            return self.skills.read(str(args.get("name", ""))).body
        except SkillError as exc:
            raise ToolError(str(exc)) from exc

    def _register_builtins(self) -> None:
        read = lambda _a: Risk(READ, "", "read")  # noqa: E731
        search = lambda _a: Risk(READ, "", "search")  # noqa: E731
        internal = lambda _a: Risk(READ)  # noqa: E731
        path_of = lambda a: str(a.get("path", ""))  # noqa: E731
        for tool in (
            Tool("read_file", "Read a file in the workspace with line numbers. PDF, Word (.docx), Excel (.xlsx) and PowerPoint (.pptx) files are read "
                 "as text, with [page N], [sheet NAME] or [slide N] lines: cite the file and that part. Scanned pages are not read.",
                 _schema(path=_s("relative path"), offset={"type": "integer", "optional": True, "description": "lines to skip: offset 100 starts at line 101"},
                         limit={"type": "integer", "optional": True}), self._read_file, read, path_of),
            Tool("write_file", "Create or overwrite a file with the given content.",
                 _schema(path=_s("path"), content=_s("full file content")), self._write_file, self._write_risk, path_of),
            Tool("edit_file", "Replace exact text in a file; 'old' must occur once unless replace_all.",
                 _schema(path=_s("path"), old=_s("exact text to replace"), new=_s("replacement"),
                         replace_all={"type": "boolean", "optional": True}), self._edit_file, self._write_risk, path_of),
            Tool("glob", "List workspace files matching a glob such as src/**/*.py.",
                 _schema(pattern=_s("glob pattern")), self._glob, search, lambda a: str(a.get("pattern", ""))),
            Tool("grep", "Search file contents with a regex, also inside PDF, .docx, .xlsx and .pptx files. A match shows its page, sheet or slide.",
                 _schema(pattern=_s("regex"), path=_s("file or directory", optional=True),
                         glob=_s("file glob", optional=True)), self._grep, search, path_of),
            Tool("search_files", "Find the parts of the files in the workspace that fit a question, best first, with their lines and pages. "
                 "In a large folder use this before you read files. grep is for an exact word or pattern.",
                 _schema(query=_s("words of the question")), self._search_files, search, lambda a: str(a.get("query", ""))),
            Tool("bash", f"Run one shell command in the workspace ({'cmd.exe' if os.name == 'nt' else 'sh'} syntax). It starts in the workspace folder and returns stdout and stderr, so do not use cd, &&, pipes or 2>&1. Set background to true for a long command: you get its result as a message when it ends.",
                 _schema(command=_s("command line"), timeout={"type": "number", "optional": True}, background={"type": "boolean", "optional": True}),
                 self._bash, self._bash_risk, lambda a: str(a.get("command", ""))),
            Tool("todo_write", "Replace the task list. Each item: {content, status}.",
                 _schema(todos={"type": "array", "items": {"type": "object"}}), self._todo_write, internal),
            Tool("load_skill", "Load the full instructions of a listed skill by name.",
                 _schema(name=_s("skill name")), self._load_skill, read),
            Tool("exit_plan_mode", "Present the plan for human approval and leave plan mode if approved.",
                 _schema(plan=_s("the plan")), lambda a: self.engine.approve_plan(str(a.get("plan", ""))), internal),
        ):
            self.register(tool)

    def register_mcp(
        self, name: str, description: str, parameters: dict, run: Callable[[dict], str],
        read_only: bool = False,
    ) -> None:
        """An external MCP tool, routed through guard_mcp_call.

        The server's own annotations are untrusted, so the tool asks for approval
        (and is refused in plan mode) unless the user's config lists it as
        ``read_only`` or an allow rule or hook approves it.
        """
        risk = Risk(READ if read_only else EXEC, "external MCP tool", MCP_ACTION)
        self.register(Tool(name, description, parameters, run, lambda _a: risk,
                           lambda a: json.dumps(a, sort_keys=True)))
