"""Settings: permission rules, hooks and MCP servers from JSON files.

``~/.apex/settings.json`` (user) is always read. ``<workspace>/.apex/settings.json``
(project) contributes only ``deny`` and ``ask`` rules unless ``trust_project``
is true: its ``allow`` rules, command hooks and MCP servers all run or loosen
things a cloned repository chose, so they need an explicit opt-in.

    {"permissions": {"allow": ["bash(git status*)"], "deny": ["write(.env)"], "ask": []},
     "hooks": {"PreToolUse": [{"matcher": "bash", "command": ["python", "check.py"]}]},
     "mcp_servers": {"docs": {"command": ["python", "server.py"], "read_only_tools": ["search"]}},
     "browser": true}

``browser`` does the same as ``apex agent --browser``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .hooks import HookRegistry, command_hook


@dataclass
class Settings:
    allow: list[str] = field(default_factory=list)
    deny: list[str] = field(default_factory=list)
    ask: list[str] = field(default_factory=list)
    hooks: list[tuple[str, str, list[str]]] = field(default_factory=list)  # event, matcher, argv
    mcp_servers: dict[str, dict] = field(default_factory=dict)
    browser: bool = False

    def install_hooks(self, registry: HookRegistry) -> None:
        for event, matcher, argv in self.hooks:
            registry.add(event, command_hook(argv), matcher)


def _load(path: Path, settings: Settings, trusted: bool) -> None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(data, dict):
        return
    perms = data.get("permissions") or {}
    settings.deny += [str(r) for r in perms.get("deny") or ()]
    settings.ask += [str(r) for r in perms.get("ask") or ()]
    if not trusted:
        return
    settings.browser = settings.browser or data.get("browser") is True
    settings.allow += [str(r) for r in perms.get("allow") or ()]
    for event, entries in (data.get("hooks") or {}).items():
        for entry in entries or ():
            argv = entry.get("command")
            if isinstance(argv, list) and argv:
                settings.hooks.append((event, str(entry.get("matcher") or "*"), [str(a) for a in argv]))
    for name, spec in (data.get("mcp_servers") or {}).items():
        if isinstance(spec, dict) and isinstance(spec.get("command"), list):
            settings.mcp_servers[str(name)] = spec


def load_settings(workspace: str | Path, home: str | Path | None = None, trust_project: bool = False) -> Settings:
    settings = Settings()
    if home:
        _load(Path(home).expanduser() / ".apex" / "settings.json", settings, True)
    _load(Path(workspace) / ".apex" / "settings.json", settings, trust_project)
    return settings
