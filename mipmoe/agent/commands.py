"""Slash commands: markdown prompt templates plus a few built-ins.

A custom command is ``<workspace>/.mipmoe/commands/<name>.md`` (subfolders
become ``folder:name``) with optional frontmatter (``description``,
``argument-hint``). ``$ARGUMENTS`` is the whole argument string; ``$0``,
``$1`` and ``$ARGUMENTS[N]`` are shell-split words. A name with no
placeholder gets ``ARGUMENTS: <text>`` appended. A skill from the skill store
is also invocable as ``/skill-name``. Built-ins are returned as
``kind == "builtin"`` for the agent loop to act on.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from .skills import SkillError, SkillStore, parse_skill_md

BUILTINS = {
    "plan": "enter plan mode (read-only)",
    "compact": "summarise the middle of the conversation now",
    "rewind": "undo the agent's file edits, newest first (optional count)",
    "help": "list commands",
}
_PLACEHOLDER = re.compile(r"\$ARGUMENTS\[(\d+)\]|\$ARGUMENTS|\$(\d+)")


@dataclass(frozen=True)
class Expansion:
    kind: str  # "prompt" | "builtin"
    name: str
    text: str  # expanded prompt, or the argument string for a builtin


def _words(arguments: str) -> list[str]:
    try:
        return shlex.split(arguments)
    except ValueError:
        return arguments.split()


def substitute(template: str, arguments: str) -> str:
    words = _words(arguments)
    used = False

    def fill(match: re.Match) -> str:
        nonlocal used
        used = True
        index = match.group(1) or match.group(2)
        if index is None:
            return arguments
        return words[int(index)] if int(index) < len(words) else ""

    out = _PLACEHOLDER.sub(fill, template)
    return out if used or not arguments else f"{out}\n\nARGUMENTS: {arguments}"


class CommandRegistry:
    def __init__(self, workspace: str | Path, skills: SkillStore | None = None) -> None:
        self.dir = Path(workspace) / ".mipmoe" / "commands"
        self.skills = skills

    def custom(self) -> dict[str, tuple[str, str]]:
        """name -> (description, template body)."""
        found = {}
        for path in sorted(self.dir.rglob("*.md")) if self.dir.is_dir() else []:
            name = ":".join(path.relative_to(self.dir).with_suffix("").parts)
            text = path.read_text(encoding="utf-8", errors="replace")
            try:
                meta, body = parse_skill_md(text)
            except SkillError:
                meta, body = {}, text  # no frontmatter: the whole file is the template
            found[name] = (meta.get("description", ""), body)
        return found

    def listing(self) -> list[str]:
        rows = [f"/{n} - {d}" for n, d in BUILTINS.items()]
        rows += [f"/{n} - {d}" for n, (d, _) in self.custom().items()]
        return rows

    def expand(self, line: str) -> Expansion | None:
        """None when ``line`` is not a slash command or names nothing known."""
        if not line.startswith("/"):
            return None
        name, _, arguments = line[1:].partition(" ")
        arguments = arguments.strip()
        if name in BUILTINS:
            return Expansion("builtin", name, arguments)
        custom = self.custom()
        if name in custom:
            return Expansion("prompt", name, substitute(custom[name][1], arguments))
        if self.skills is not None:
            try:
                return Expansion("prompt", name, substitute(self.skills.read(name).body, arguments))
            except SkillError:
                return None
        return None
