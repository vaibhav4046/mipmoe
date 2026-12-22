"""Subagent definitions: ``<workspace>/.mipmoe/agents/<name>.md``.

Frontmatter: ``name``, ``description``, ``tools`` (comma list, an allowlist),
``disallowedTools``, ``maxTurns``, ``permissionMode``. The body is the
subagent's system prompt. A subagent starts with an empty conversation (only
its prompt), can use only the listed tools, and can never be less restricted
than its parent: the allowlist intersects the parent's tools and the
permission mode is the stricter of the two. Only its final text returns to the
parent, labelled as data.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .permissions import MODES
from .skills import SkillError, parse_skill_md

DEFAULT_MAX_TURNS = 12
NEVER_FOR_SUBAGENTS = frozenset({"exit_plan_mode"})


@dataclass(frozen=True)
class SubagentSpec:
    name: str
    description: str
    system: str
    tools: frozenset[str] | None = None  # None: inherit every parent tool
    disallowed: frozenset[str] = frozenset()
    max_turns: int = DEFAULT_MAX_TURNS
    mode: str | None = None


def _names(value: str) -> frozenset[str]:
    return frozenset(part.strip() for part in value.split(",") if part.strip())


def load_subagents(workspace: str | Path) -> dict[str, SubagentSpec]:
    found: dict[str, SubagentSpec] = {}
    folder = Path(workspace) / ".mipmoe" / "agents"
    for path in sorted(folder.glob("*.md")) if folder.is_dir() else []:
        try:
            meta, body = parse_skill_md(path.read_text(encoding="utf-8"))
        except (OSError, SkillError):
            continue
        name = meta.get("name") or path.stem
        mode = meta.get("permissionMode")
        try:
            turns = int(meta.get("maxTurns") or DEFAULT_MAX_TURNS)
        except ValueError:
            turns = DEFAULT_MAX_TURNS
        found[name] = SubagentSpec(
            name, meta.get("description", ""), body,
            _names(meta["tools"]) if meta.get("tools") else None,
            _names(meta.get("disallowedTools", "")), max(1, turns),
            mode if mode in MODES else None,
        )
    return found
