"""Project memory: instruction files loaded into the system prompt.

Per directory the first of ``MIPMOE.md``, ``AGENTS.md``, ``CLAUDE.md`` is read
(so a repo that already has one of them works unchanged), then the same name
with ``.local`` before the extension (``MIPMOE.local.md``) for personal notes.
Directories are walked from the filesystem root's child down to the working
directory, so the file closest to the work is read last. A user-level
``~/.mipmoe/MIPMOE.md`` comes first, and ``.mipmoe/rules/*.md`` in the
workspace last. ``@relative/file.md`` lines import another file, confined to
the directory that holds the importing file, up to ``MAX_IMPORT_DEPTH`` deep.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .paths import PathEscape, resolve_inside

NAMES = ("MIPMOE.md", "AGENTS.md", "CLAUDE.md")
MAX_IMPORT_DEPTH = 4
MAX_TOTAL_CHARS = 40_000
_IMPORT = re.compile(r"(?m)(?:^|(?<=\s))@([\w./\\-]+\.(?:md|txt))")


@dataclass(frozen=True)
class Instructions:
    text: str
    files: tuple[str, ...]


def _read(path: Path, base: Path, seen: set[Path], depth: int, files: list[str]) -> str:
    resolved = path.resolve()
    if resolved in seen:
        return ""
    seen.add(resolved)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    files.append(str(path))
    if depth >= MAX_IMPORT_DEPTH:
        return text

    def expand(match: re.Match) -> str:
        try:
            target = resolve_inside(base, match.group(1))
        except PathEscape:
            return match.group(0)  # an import that leaves the directory stays literal text
        body = _read(target, base, seen, depth + 1, files) if target.is_file() else ""
        return body or match.group(0)

    return _IMPORT.sub(expand, text)


def _dir_files(directory: Path) -> list[Path]:
    for name in NAMES:
        if (directory / name).is_file():
            local = directory / f"{Path(name).stem}.local.md"
            return [directory / name, *([local] if local.is_file() else [])]
    return []


def load_instructions(workspace: str | Path, home: str | Path | None = None) -> Instructions:
    work = Path(workspace).resolve()
    seen: set[Path] = set()
    files: list[str] = []
    paths: list[Path] = []
    home_file = Path(home).expanduser() / ".mipmoe" / "MIPMOE.md" if home else None
    if home_file and home_file.is_file():
        paths.append(home_file)
    chain = [d for d in reversed([work, *work.parents]) if d.parent != d]  # skip the filesystem root
    for directory in chain:
        paths.extend(_dir_files(directory))
    rules = work / ".mipmoe" / "rules"
    if rules.is_dir():
        paths.extend(sorted(rules.rglob("*.md")))
    parts = []
    for path in paths:
        body = _read(path, path.parent, seen, 0, files).strip()
        if body:
            parts.append(f"# Instructions from {path.name}\n\n{body}")
    return Instructions("\n\n".join(parts)[:MAX_TOTAL_CHARS], tuple(files))
