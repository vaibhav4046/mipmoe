"""Skill store in the agentskills.io layout, plus the distillation step.

Each skill is a directory ``<repo>/.apex/skills/<name>/`` holding a
``SKILL.md``: YAML frontmatter with ``name`` and ``description``, then the
instructions. Names follow the Agent Skills rules (1-64 chars of ``a-z``,
``0-9`` and single hyphens, equal to the directory name), which is also what
keeps a model-chosen name from leaving the skills directory.

A skill is written only with ``verified=True``: the caller passes the real
outcome of the task's check, and anything else is refused.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .client import ChatClient, ask, extract_json

SKILLS_DIR = ".apex/skills"
DEFAULT_EXTRA_SKILL_DIRS = (".claude/skills", "skills")
EXTRA_SKILL_ENV = "APEX_EXTRA_SKILL_DIRS"
SKILL_FILE = "SKILL.md"
MAX_NAME_CHARS = 64
MAX_DESCRIPTION_CHARS = 1024
MAX_BODY_CHARS = 20000
MAX_SKILL_TOKENS = 2500
CHARS_PER_TOKEN = 4


def extra_skill_dirs_from_env() -> tuple[Path, ...]:
    """Read optional extra skill directories from ``APEX_EXTRA_SKILL_DIRS`` (os.pathsep-separated)."""
    raw = os.environ.get(EXTRA_SKILL_ENV, "")
    dirs: list[Path] = []
    for part in raw.split(os.pathsep):
        cleaned = part.strip()
        if not cleaned:
            continue
        path = Path(cleaned).expanduser()
        if path.is_dir():
            dirs.append(path)
    return tuple(dirs)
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


@dataclass(frozen=True)
class _SkillMeta:
    name: str
    description: str
    path: Path
    name_terms: tuple[str, ...]
    desc_terms: tuple[str, ...]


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


def _word_list(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS]


def _bm25_score(query_terms: set[str], doc_terms: Sequence[str], df: dict[str, int], num_docs: int, avgdl: float, *, k1: float = 1.2, b: float = 0.75) -> float:
    if not doc_terms or not query_terms or num_docs <= 0:
        return 0.0
    dl = len(doc_terms)
    avg = max(1.0, avgdl)
    tf_map: dict[str, int] = {}
    for term in doc_terms:
        if term in query_terms:
            tf_map[term] = tf_map.get(term, 0) + 1
    total = 0.0
    for term, tf in tf_map.items():
        n_q = df.get(term, 0)
        idf = math.log(1.0 + (num_docs - n_q + 0.5) / (n_q + 0.5))
        denom = tf + k1 * (1.0 - b + b * dl / avg)
        total += idf * (tf * (k1 + 1.0)) / denom
    return total


class SkillStore:
    """Reads and writes skills under ``<root>/.apex/skills`` with optional multi-root read-only routing."""

    def __init__(
        self,
        root: str | Path,
        *,
        extra_roots: Sequence[str | Path] = (),
        include_default_roots: bool = False,
    ) -> None:
        self.root = Path(root)
        self.dir = self.root / SKILLS_DIR
        roots: list[Path] = [self.dir]
        if include_default_roots:
            roots.extend(self.root / rel for rel in DEFAULT_EXTRA_SKILL_DIRS)
        roots.extend(Path(r) for r in extra_roots)
        self.roots: tuple[Path, ...] = tuple(roots)
        self.hidden: dict[Path, frozenset[str]] = {}      # names that a root does not offer: skills that are switched off
        self._meta_cache: list[_SkillMeta] | None = None

    @classmethod
    def from_workspace(cls, root: str | Path, *, include_default_roots: bool = True) -> SkillStore:
        """Create a store including workspace defaults and ``APEX_EXTRA_SKILL_DIRS``."""
        return cls(root, extra_roots=extra_skill_dirs_from_env(), include_default_roots=include_default_roots)

    def _file(self, name: str) -> Path:
        path = self.dir / validate_name(name) / SKILL_FILE
        base = self.dir.resolve()
        if base not in path.resolve().parents:  # a symlinked skill dir could point away
            raise SkillError(f"skill path leaves the skills directory: {name!r}")
        return path

    def _read_from_dir(self, root_dir: Path, entry_dir: Path, *, header_only: bool = False) -> tuple[dict[str, str], str] | None:
        path = entry_dir / SKILL_FILE
        if not path.is_file():
            return None
        try:
            base = root_dir.resolve()
            if base not in path.resolve().parents:
                return None
            validate_name(entry_dir.name)
            text = path.read_text(encoding="utf-8")
            meta, body = parse_skill_md(text)
        except (OSError, SkillError):
            return None
        if meta.get("name") != entry_dir.name:
            return None
        return meta, ("" if header_only else body)

    def _build_index(self) -> list[_SkillMeta]:
        seen: set[str] = set()
        entries: list[_SkillMeta] = []
        for root_dir in self.roots:
            if not root_dir.is_dir():
                continue
            for entry in sorted(root_dir.iterdir()):
                if not entry.is_dir() or entry.name in seen or entry.name in self.hidden.get(root_dir, ()):
                    continue
                parsed = self._read_from_dir(root_dir, entry, header_only=True)
                if parsed is None:
                    continue
                meta, _ = parsed
                name = entry.name
                desc = meta.get("description", "")
                seen.add(name)
                entries.append(
                    _SkillMeta(
                        name=name,
                        description=desc,
                        path=entry / SKILL_FILE,
                        name_terms=tuple(_word_list(name.replace("-", " "))),
                        desc_terms=tuple(_word_list(desc)),
                    )
                )
        self._meta_cache = entries
        return entries

    def index(self) -> list[dict]:
        """Lightweight metadata index across all configured skill roots."""
        return [
            {"name": m.name, "description": m.description, "path": str(m.path)}
            for m in self._build_index()
        ]

    def exists(self, name: str) -> bool:
        return self._file(name).is_file()

    def read(self, name: str) -> Skill:
        validate_name(name)
        for root_dir in self.roots:
            entry_dir = root_dir / name
            path = entry_dir / SKILL_FILE
            if not path.is_file() or name in self.hidden.get(root_dir, ()):
                continue
            base = root_dir.resolve()
            if base not in path.resolve().parents:
                raise SkillError(f"skill path leaves the skills directory: {name!r}")
            try:
                meta, body = parse_skill_md(path.read_text(encoding="utf-8"))
            except OSError as exc:
                raise SkillError(f"skill not found: {name}") from exc
            if meta.get("name") != name:
                raise SkillError(f"{name}: frontmatter name does not match the directory")
            return Skill(name, meta.get("description", ""), body)
        raise SkillError(f"skill not found: {name}")

    def _read_meta(self, meta: _SkillMeta) -> Skill | None:
        try:
            parsed, body = parse_skill_md(meta.path.read_text(encoding="utf-8"))
        except (OSError, SkillError):
            return None
        if parsed.get("name") != meta.name:
            return None
        return Skill(meta.name, parsed.get("description", ""), body)

    def list(self) -> list[Skill]:
        """Every valid skill of every configured folder; the first folder wins for a name."""
        return [skill for meta in self._build_index() if (skill := self._read_meta(meta))]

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
        self._meta_cache = None
        return Skill(name, description, body)

    def append(self, name: str, heading: str, text: str, *, verified: bool) -> Skill:
        """Add a dated section to an existing skill (same verification rule)."""
        skill = self.read(name)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        body = f"{skill.body}\n\n## {heading} ({stamp})\n\n{text.strip()}"
        return self.write(name, skill.description, body, verified=verified)

    def search(self, query: str, limit: int = 3, *, max_tokens: int | None = None) -> list[Skill]:
        """Rank skills across configured roots using BM25 over name (3x) and description (2x), with body fallback."""
        terms = _words(query)
        if not terms or limit <= 0:
            return []
        metas = self._build_index()
        if not metas:
            return []
        df: dict[str, int] = {}
        total_len = 0
        for m in metas:
            doc_set = set(m.name_terms) | set(m.desc_terms)
            for t in doc_set:
                df[t] = df.get(t, 0) + 1
            total_len += len(m.name_terms) + len(m.desc_terms)
        avgdl = total_len / len(metas)
        scored: list[tuple[float, str, _SkillMeta]] = []
        for m in metas:
            name_score = _bm25_score(terms, m.name_terms, df, len(metas), max(1.0, avgdl / 2.0))
            desc_score = _bm25_score(terms, m.desc_terms, df, len(metas), max(1.0, avgdl))
            score = 3.0 * name_score + 2.0 * desc_score
            if score > 0.0:
                scored.append((-score, m.name, m))
        if len(scored) < limit:
            seen_names = {name for _, name, _ in scored}
            for m in metas:
                if m.name in seen_names:
                    continue
                skill = self._read_meta(m)
                if skill is None:
                    continue
                body_words = _words(skill.body)
                if body_words and (terms & body_words):
                    overlap = len(terms & body_words) / len(body_words)
                    scored.append((-overlap, m.name, m))
        chosen: list[Skill] = []
        char_budget = max_tokens * CHARS_PER_TOKEN if max_tokens is not None else None
        used = 0
        for _, _, m in sorted(scored):
            if len(chosen) >= limit:
                break
            skill = self._read_meta(m)
            if skill is None:
                continue
            cost = len(skill.name) + len(skill.description) + len(skill.body)
            if char_budget is not None and chosen and used + cost > char_budget:
                continue
            chosen.append(skill)
            used += cost
        return chosen

    def route(self, query: str, *, limit: int = 3, max_tokens: int = MAX_SKILL_TOKENS) -> tuple[list[Skill], str]:
        """Select top 1..limit skills for ``query`` and render them within ``max_tokens``."""
        selected = self.search(query, limit=min(3, max(1, limit)), max_tokens=max_tokens)
        return selected, render_skills(selected, max_chars=max_tokens * CHARS_PER_TOKEN, max_tokens=max_tokens)


def render_skills(skills: list[Skill], max_chars: int = 6000, *, max_tokens: int | None = None) -> str:
    """Context block for retrieved skills, cut at max_chars (and max_tokens when given)."""
    if not skills:
        return ""
    cap = min(max_chars, max_tokens * CHARS_PER_TOKEN) if max_tokens is not None else max_chars
    blocks = [f"### Skill: {s.name}\n{s.description}\n\n{s.body}" for s in skills]
    return ("## Relevant skills\n\n" + "\n\n".join(blocks))[:cap]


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
