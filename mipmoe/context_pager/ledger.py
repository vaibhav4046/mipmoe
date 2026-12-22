"""Markdown memory ledger with invariants, gotchas and decisions.

Entries are bullets of the form ``- [timestamp] text`` under a ``## Section``
header, so the ledger stays readable in a diff and round-trips through parse.
Appending is idempotent: an entry whose text already exists in the section
(ignoring case and whitespace) is returned as-is and nothing is written.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

LEDGER_DIR = ".mipmoe"
LEDGER_FILE = "memory_ledger.md"
SECTIONS = ("Invariants", "Gotchas", "Decisions")
_SECTION_LOOKUP = {name.lower(): name for name in SECTIONS}
LEDGER_TEMPLATE = "# Memory ledger\n\n" + "".join(f"## {name}\n\n" for name in SECTIONS)
_ENTRY_RE = re.compile(r"^- \[(?P<timestamp>[^\]]+)\]\s*(?P<text>.*)$")
_HEADER_RE = re.compile(r"^##\s+(?P<name>.+?)\s*$")


@dataclass(frozen=True)
class LedgerEntry:
    section: str
    timestamp: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _canonical_section(section: str) -> str:
    try:
        return _SECTION_LOOKUP[section.strip().lower()]
    except KeyError:
        raise ValueError(f"unknown ledger section: {section}") from None


def parse_ledger(text: str) -> list[LedgerEntry]:
    """Parse ledger markdown back into entries, keeping file order."""
    entries: list[list[str]] = []
    section: str | None = None
    pending: list[str] | None = None
    for line in text.splitlines():
        header = _HEADER_RE.match(line)
        if header:
            section = _SECTION_LOOKUP.get(header.group("name").lower())
            pending = None
            continue
        if section is None:
            continue
        if not line.strip():
            pending = None
            continue
        item = _ENTRY_RE.match(line)
        if item:
            pending = [section, item.group("timestamp"), item.group("text").strip()]
            entries.append(pending)
            continue
        if pending is not None:
            pending[2] = f"{pending[2]} {line.strip()}".strip()
    return [LedgerEntry(section, timestamp, entry_text) for section, timestamp, entry_text in entries]


def read_ledger(path: str | Path) -> list[LedgerEntry]:
    path = Path(path)
    if not path.is_file():
        return []
    return parse_ledger(path.read_text(encoding="utf-8"))


def default_ledger_path(root: str | Path = ".") -> Path:
    return Path(root) / LEDGER_DIR / LEDGER_FILE


def remember(root: str | Path, section: str, text: str) -> tuple[LedgerEntry, bool]:
    """Record an invariant/gotcha/decision for a repo; False when already known."""
    path = default_ledger_path(root)
    before = len(read_ledger(path))
    entry = append_entry(path, section, text)
    return entry, len(read_ledger(path)) > before


def append_entry(
    path: str | Path,
    section: str,
    text: str,
    timestamp: str | None = None,
) -> LedgerEntry:
    """Append one dated entry under its section; duplicates are not re-added."""
    section = _canonical_section(section)
    text = " ".join(text.split())
    if not text:
        raise ValueError("ledger entry text is empty")
    for existing in read_ledger(path):
        if existing.section == section and existing.text.casefold() == text.casefold():
            return existing
    timestamp = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    path = Path(path)
    if path.is_file():
        lines = path.read_text(encoding="utf-8").splitlines()
    else:
        lines = LEDGER_TEMPLATE.splitlines()
        path.parent.mkdir(parents=True, exist_ok=True)

    header_index = None
    for i, line in enumerate(lines):
        header = _HEADER_RE.match(line)
        if header and _SECTION_LOOKUP.get(header.group("name").lower()) == section:
            header_index = i
            break

    entry = f"- [{timestamp}] {text}"
    if header_index is None:
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend([f"## {section}", "", entry])
    else:
        block_end = len(lines)
        for i in range(header_index + 1, len(lines)):
            if _HEADER_RE.match(lines[i]):
                block_end = i
                break
        insert_at = block_end
        while insert_at > header_index + 1 and not lines[insert_at - 1].strip():
            insert_at -= 1
        lines.insert(insert_at, entry)
        if insert_at + 1 < len(lines) and lines[insert_at + 1].strip():
            lines.insert(insert_at + 1, "")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return LedgerEntry(section, timestamp, text)
