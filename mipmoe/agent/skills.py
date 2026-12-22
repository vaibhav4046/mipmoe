"""Skill store in the agentskills.io layout, plus the distillation step.

Each skill is a directory ``<repo>/.mipmoe/skills/<name>/`` holding a
``SKILL.md``: YAML frontmatter with ``name`` and ``description``, then the
instructions. Names follow the Agent Skills rules (1-64 chars of ``a-z``,
``0-9`` and single hyphens, equal to the directory name), which is also what
keeps a model-chosen name from leaving the skills directory.

A skill is written only with ``verified=True``: the caller passes the real
outcome of the task's check, and anything else is refused.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .client import ChatClient, ask, extract_json

SKILLS_DIR = ".mipmoe/skills"
SKILL_FILE = "SKILL.md"
MAX_NAME_CHARS = 64
MAX_DESCRIPTION_CHARS = 1024
MAX_BODY_CHARS = 20000
_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = frozenset(
    ["and", "are", "for", "from", "how", "not", "that", "the", "this", "use", "used", "using", "what", "when", "where", "which", "with"]
)

DISTIL_SYSTEM = (
    "You turn a finished, verified task into a reusable skill. Reply with one JSON "
    'object and nothing else: {"name": "lowercase-hyphenated-name", "description": '
    '"what the skill does and when to use it, under 200 characters", "instructions": '
    '"step-by-step markdown instructions"}. Describe only what the evidence shows.'
)


class SkillError(ValueError):
    """A skill name, description or file is invalid, or the write was not verified."""


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str

    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description, "body": self.body}


def validate_name(name: object) -> str:
    if (
        not isinstance(name, str)
        or len(name) > MAX_NAME_CHARS
        or not _NAME_RE.match(name)
    ):
        raise SkillError(
            f"invalid skill name {name!r}: use 1-{MAX_NAME_CHARS} characters of a-z, 0-9 "
            "and single hyphens"
        )
    return name


def normalize_name(text: object) -> str:
    """Lowercase and hyphenate spaces/underscores, then validate.

    Anything else (slashes, dots, other punctuation) is rejected rather than
    stripped, so a path-like name is refused instead of being laundered.
    """
    if not isinstance(text, str):
        raise SkillError("skill name must be a string")
    return validate_name(re.sub(r"[\s_]+", "-", text.strip().lower()))


def _scalar(value: str) -> str:
    if value in (">", "|", ">-", "|-", ">+", "|+"):
        return ""
    if value.startswith('"'):
        try:
            return str(json.loads(value))
        except ValueError:
            return value.strip('"')
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1].replace("''", "'")
    return value


def parse_skill_md(text: str) -> tuple[dict[str, str], str]:
    """Frontmatter (top-level scalar keys) and body of a SKILL.md.

    ponytail: a line-based reader, not a YAML parser. Nested maps such as
    ``metadata`` are folded into one string; swap in a YAML library if a field
    other than name/description ever has to be read structurally.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise SkillError("SKILL.md must start with YAML frontmatter")
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        raise SkillError("SKILL.md frontmatter is not closed")
    meta: dict[str, str] = {}
    key: str | None = None
    for line in lines[1:end]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line[0] not in " \t" and ":" in line:
            key, _, value = line.partition(":")
            key = key.strip()
            meta[key] = _scalar(value.strip())
        elif key is not None:
            meta[key] = f"{meta[key]} {line.strip()}".strip()
    return meta, "\n".join(lines[end + 1:]).strip("\n")


def _words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower())) - _STOPWORDS


class SkillStore:
    """Reads and writes skills under ``<root>/.mipmoe/skills``."""

    def __init__(self, root: str | Path) -> None:
        self.dir = Path(root) / SKILLS_DIR

    def _file(self, name: str) -> Path:
        path = self.dir / validate_name(name) / SKILL_FILE
        base = self.dir.resolve()
        if base not in path.resolve().parents:  # a symlinked skill dir could point away
            raise SkillError(f"skill path leaves the skills directory: {name!r}")
        return path

    def exists(self, name: str) -> bool:
        return self._file(name).is_file()

    def read(self, name: str) -> Skill:
        path = self._file(name)
        try:
            meta, body = parse_skill_md(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise SkillError(f"skill not found: {name}") from exc
        if meta.get("name") != name:
            raise SkillError(f"{name}: frontmatter name does not match the directory")
        return Skill(name, meta.get("description", ""), body)

    def list(self) -> list[Skill]:
        skills = []
        for entry in sorted(self.dir.iterdir()) if self.dir.is_dir() else []:
            try:
                skills.append(self.read(entry.name))
            except SkillError:
                continue  # not a valid skill directory
        return skills

    def write(self, name: str, description: str, body: str, *, verified: bool) -> Skill:
        """Create or replace a skill. Refused unless verification passed."""
        if verified is not True:
            raise SkillError("skill not written: verification did not pass")
        description = " ".join(str(description).split())
        if not 1 <= len(description) <= MAX_DESCRIPTION_CHARS:
            raise SkillError(f"description must be 1-{MAX_DESCRIPTION_CHARS} characters")
        body = str(body).strip()
        if not body or len(body) > MAX_BODY_CHARS:
            raise SkillError(f"instructions must be 1-{MAX_BODY_CHARS} characters")
        path = self._file(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"---\nname: {name}\ndescription: {json.dumps(description, ensure_ascii=False)}\n"
            f"---\n\n{body}\n",
            encoding="utf-8",
        )
        return Skill(name, description, body)

    def append(self, name: str, heading: str, text: str, *, verified: bool) -> Skill:
        """Add a dated section to an existing skill (same verification rule)."""
        skill = self.read(name)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        body = f"{skill.body}\n\n## {heading} ({stamp})\n\n{text.strip()}"
        return self.write(name, skill.description, body, verified=verified)

    def search(self, query: str, limit: int = 3) -> list[Skill]:
        """Skills sharing words with the query: name 3, description 2, body 1.

        Each field's overlap is divided by its word count, so a long field
        cannot outrank a precise short one just by being verbose.
        """
        terms = _words(query)

        def overlap(text: str) -> float:
            words = _words(text)
            return len(terms & words) / len(words) if words else 0.0

        scored = []
        for skill in self.list():
            score = (
                3 * overlap(skill.name)
                + 2 * overlap(skill.description)
                + overlap(skill.body)
            )
            if score:
                scored.append((-score, skill.name, skill))
        return [skill for _, _, skill in sorted(scored)[: max(0, limit)]]


def render_skills(skills: list[Skill], max_chars: int = 6000) -> str:
    """Context block for retrieved skills, cut at max_chars."""
    if not skills:
        return ""
    blocks = [f"### Skill: {s.name}\n{s.description}\n\n{s.body}" for s in skills]
    return ("## Relevant skills\n\n" + "\n\n".join(blocks))[:max_chars]


def failure_section(failure: str, fix_diff: str) -> str:
    """Record of a real failure and the edit that fixed it (run artifacts, verbatim)."""
    return (
        "Check output before the fix:\n\n```text\n"
        f"{failure.strip()}\n```\n\nEdit that made the check pass:\n\n```diff\n"
        f"{fix_diff.strip()}\n```"
    )


async def distil_skill(
    client: ChatClient,
    store: SkillStore,
    *,
    task: str,
    evidence: str,
    verified: bool,
    failure: str = "",
    fix_diff: str = "",
) -> dict:
    """Ask the model to distil a verified task into a skill and store it.

    Nothing is asked and nothing is written unless ``verified`` is True. The
    model supplies name, description and instructions; a recorded failure and
    its fixing diff are appended verbatim from the run. An existing skill of
    the same name gains a dated section instead of being overwritten.
    """
    if verified is not True:
        return {"written": False, "reason": "verification did not pass"}
    reply = await ask(
        client,
        [
            {"role": "system", "content": DISTIL_SYSTEM},
            {"role": "user", "content": f"Task:\n{task}\n\nWhat worked (evidence):\n{evidence}"},
        ],
    )
    data = extract_json(reply)
    if not isinstance(data, dict):
        return {"written": False, "reason": "model reply was not a JSON object"}
    try:
        name = normalize_name(data.get("name"))
        instructions = str(data.get("instructions") or "").strip()
        if not instructions:
            raise SkillError("model reply had no instructions")
        if failure and fix_diff:
            instructions += "\n\n## Failure that was fixed\n\n" + failure_section(failure, fix_diff)
        if store.exists(name):
            store.append(name, "Update", instructions, verified=True)
        else:
            store.write(name, data.get("description") or "", instructions, verified=True)
    except SkillError as exc:
        return {"written": False, "reason": str(exc)}
    return {
        "written": True,
        "name": name,
        "path": f"{SKILLS_DIR}/{name}/{SKILL_FILE}",
        "fix_recorded": bool(failure and fix_diff),
    }
