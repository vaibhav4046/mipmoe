"""Task-scoped agent policy manifests: allow/deny sets, deny wins, default-deny.

A manifest binds an ``agent_id`` acting for a ``delegating_user_id`` to the
actions one task may perform. Evaluation order:

  1. action in ``deny``            -> denied (deny always wins)
  2. action in ``allow``           -> allowed
  3. anything else, known or not   -> denied (default-deny)

Actions that touch the outside world (``HIGH_RISK``) can never be placed on an
allow list: they need a human approval record (see ``apex_harness.vault``), not a
policy line.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

SAFE_ACTIONS = ("read", "search", "bench", "draft")
HIGH_RISK = ("delete_weights", "submit_external", "spend")
KNOWN_ACTIONS = SAFE_ACTIONS + HIGH_RISK
ANONYMOUS = "anonymous"

# Tool-name hints, only used to classify tools a request *declares*.
_TOOL_HINTS = (
    (re.compile(r"submit|send|email|post|push|publish|apply_job", re.IGNORECASE), "submit_external"),
    (re.compile(r"buy|pay|purchase|spend|checkout", re.IGNORECASE), "spend"),
    (re.compile(r"delete|remove|unlink|rmdir|drop", re.IGNORECASE), "delete_weights"),
)


class ManifestError(ValueError):
    """A manifest is malformed or tries to allow a high-risk action."""


@dataclass(frozen=True)
class Decision:
    allowed: bool
    action: str
    reason: str
    agent_id: str = ANONYMOUS
    delegating_user_id: str = ""


@dataclass(frozen=True)
class Manifest:
    agent_id: str
    delegating_user_id: str
    task: str = ""
    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    tool_actions: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_dict(cls, data: dict) -> Manifest:
        if not isinstance(data, dict):
            raise ManifestError("manifest must be a JSON object")
        agent_id = str(data.get("agent_id") or "").strip()
        user_id = str(data.get("delegating_user_id") or "").strip()
        if not agent_id or not user_id:
            raise ManifestError("manifest needs agent_id and delegating_user_id")
        allow = frozenset(str(item) for item in data.get("allow") or ())
        deny = frozenset(str(item) for item in data.get("deny") or ())
        risky = sorted(allow & set(HIGH_RISK))
        if risky:
            raise ManifestError(f"high-risk actions cannot be allowed by policy: {', '.join(risky)}")
        tools = data.get("tool_actions") or {}
        if not isinstance(tools, dict):
            raise ManifestError("tool_actions must be an object")
        return cls(
            agent_id, user_id, str(data.get("task") or ""), allow, deny,
            tuple(sorted((str(k).lower(), str(v)) for k, v in tools.items())),
        )

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "delegating_user_id": self.delegating_user_id,
            "task": self.task,
            "allow": sorted(self.allow),
            "deny": sorted(self.deny),
            "tool_actions": dict(self.tool_actions),
        }

    def decide(self, action: str) -> Decision:
        ident = (self.agent_id, self.delegating_user_id)
        if action in self.deny:
            return Decision(False, action, "explicitly denied (deny wins)", *ident)
        if action in self.allow:
            return Decision(True, action, "allowed by manifest", *ident)
        why = "default-deny: unknown action" if action not in KNOWN_ACTIONS else "default-deny: not allowed"
        return Decision(False, action, why, *ident)

    def classify_tool(self, name: str) -> str | None:
        """Action a declared tool implies: manifest override, then name hints."""
        lowered = name.lower()
        explicit = dict(self.tool_actions)
        if lowered in explicit:
            return explicit[lowered]
        for pattern, action in _TOOL_HINTS:
            if pattern.search(name):
                return action
        return None


def default_dir() -> Path:
    override = os.environ.get("APEX_GOVERNANCE_DIR")
    if override:
        return Path(override)
    return Path(os.environ.get("APEX_WORK_DIR", ".apex_work")) / "governance"


class PolicyStore:
    """Manifests as ``<dir>/manifests/<agent_id>.json``; missing agent -> None."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root else default_dir()

    def _file(self, agent_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", agent_id):
            raise ManifestError(f"invalid agent_id: {agent_id!r}")
        return self.root / "manifests" / f"{agent_id}.json"

    def save(self, manifest: Manifest) -> Path:
        path = self._file(manifest.agent_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    def load(self, agent_id: str) -> Manifest | None:
        try:
            path = self._file(agent_id)
        except ManifestError:
            return None
        if not path.is_file():
            return None
        return Manifest.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def has_any(self) -> bool:
        folder = self.root / "manifests"
        return folder.is_dir() and any(folder.glob("*.json"))
