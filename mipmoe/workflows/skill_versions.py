"""Versioned SKILL.md updates guarded by a forgetting-regression check.

Layout next to the existing ``SkillStore`` file::

    <root>/.mipmoe/skills/<name>/SKILL.md          current version
    <root>/.mipmoe/skills/<name>/versions/vN.md    every superseded version
    <root>/.mipmoe/skills/<name>/regression.json   cases earlier versions satisfied
    <root>/.mipmoe/skills/<name>/version.json      {"version": N, "sha256": ...}

An update is refused if the new text fails any stored regression case, i.e. it
*forgot* something an earlier version taught. New cases only join the set when
the update that introduced them was accepted.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from ..agent.skills import SkillError, SkillStore, validate_name
from .grading import Trace, tool_sequence


@dataclass(frozen=True)
class Case:
    id: str
    must_contain: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()

    def check(self, text: str) -> bool:
        lowered = text.lower()
        return (all(s.lower() in lowered for s in self.must_contain)
                and not any(s.lower() in lowered for s in self.must_not_contain))

    def to_dict(self) -> dict:
        return {"id": self.id, "must_contain": list(self.must_contain),
                "must_not_contain": list(self.must_not_contain)}


class RegressionError(SkillError):
    """The new skill text forgot something a stored case requires."""

    def __init__(self, failed: list[str]) -> None:
        super().__init__(f"forgetting regression: update fails cases {failed}")
        self.failed = failed


def _atomic_write(path: Path, text: str) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


class VersionedSkills:
    def __init__(self, root: str | Path) -> None:
        self.store = SkillStore(root)

    def _dir(self, name: str) -> Path:
        return self.store.dir / validate_name(name)

    def version(self, name: str) -> int:
        try:
            return int(json.loads((self._dir(name) / "version.json").read_text(encoding="utf-8"))["version"])
        except (OSError, ValueError, KeyError):
            return 0

    def cases(self, name: str) -> list[Case]:
        try:
            raw = json.loads((self._dir(name) / "regression.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return [Case(c["id"], tuple(c.get("must_contain", ())), tuple(c.get("must_not_contain", ())))
                for c in raw]

    def update(self, name: str, description: str, body: str, new_cases: list[Case] | None = None) -> dict:
        """Write version N+1 after the regression suite passes; returns the new version info."""
        new_cases = new_cases or []
        suite = [*self.cases(name), *(c for c in new_cases if c.id not in {x.id for x in self.cases(name)})]
        failed = [c.id for c in suite if not c.check(body)]
        if failed:
            raise RegressionError(failed)
        folder = self._dir(name)
        exists = self.store.exists(name)
        current = max(self.version(name), 1) if exists else 0  # an unversioned skill counts as v1
        if exists:
            (folder / "versions").mkdir(parents=True, exist_ok=True)
            (folder / "versions" / f"v{current}.md").write_text(
                (folder / "SKILL.md").read_text(encoding="utf-8"), encoding="utf-8")
        skill = self.store.write(name, description, body, verified=True)
        text = (folder / "SKILL.md").read_text(encoding="utf-8")
        info = {"version": current + 1, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
        _atomic_write(folder / "version.json", json.dumps(info) + "\n")
        _atomic_write(folder / "regression.json", json.dumps([c.to_dict() for c in suite], indent=1) + "\n")
        return {**info, "name": skill.name, "cases": len(suite)}


def lesson_from_trace(trace: Trace) -> str:
    """One verified line for a SKILL.md 'learned' section; from the recorded tool sequence."""
    seq = " -> ".join(tool_sequence(trace)) or "no tools"
    return f"- {trace.task.strip()[:120]}: worked with {seq}"


def append_lessons(skills: VersionedSkills, name: str, traces: list[Trace]) -> dict:
    """Add verified-trajectory lessons to an existing skill as a new version."""
    skill = skills.store.read(name)
    lessons = "\n".join(lesson_from_trace(t) for t in traces)
    body = f"{skill.body}\n\n## Learned from passing trajectories\n\n{lessons}"
    return skills.update(name, skill.description, body)
