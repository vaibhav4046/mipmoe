"""Find the parts of a large folder that fit a question, so that the model does not read it file by file.

Code is cut where each function or class starts, documents at their pages, all other text in blocks of lines.
SQLite FTS5 ranks the parts (BM25). The index stays in memory, so no copy of the files goes to disk.
A file that changed is read again at the next search.
"""
from __future__ import annotations

import os
import re
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path

from ..context_pager.pager import SKIP_DIRS, STOPWORDS
from ..context_pager.symbols import extract_symbols, language_for

PART_LINES = 60
HITS = 8
HIT_CHARS = 1500
MAX_FILE_BYTES = 8 * 2**20
MAX_CHARS = 48 * 2**20      # ponytail: text held in memory; keep the index on disk, sealed, if larger folders matter
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_CAMEL_WORD = re.compile(r"\b\w*[a-z0-9][A-Z]\w*")      # only these are indexed a second time, split


def _parts(path: Path, lines: list[str], mark: re.Pattern | None) -> list[tuple[int, int, str]]:
    """(first line, last line, page) of each part; lines count from 1."""
    starts = {1}
    if language_for(path):
        starts.update(s.start_line for s in extract_symbols(path, "\n".join(lines)))
    pages = {n: m[1] for n, line in enumerate(lines, 1) if (m := mark.fullmatch(line))} if mark else {}
    starts.update(pages)
    out, page = [], ""
    edges = [*sorted(starts), len(lines) + 1]
    for first, after in zip(edges, edges[1:]):
        page = pages.get(first, page)
        for begin in range(first, after, PART_LINES):
            out.append((begin, min(begin + PART_LINES, after) - 1, page))
    return out


class FolderIndex:
    def __init__(self, folder: str | Path, lines_of: Callable[[Path], list[str]], *, marks: dict[str, object] | None = None,
                 max_chars: int = MAX_CHARS) -> None:
        self.folder, self.lines_of, self.max_chars = Path(folder).resolve(), lines_of, max_chars
        self.marks = {suffix: re.compile(mark) if isinstance(mark, str) else mark for suffix, mark in (marks or {}).items()}
        self.files: dict[str, tuple[tuple[int, int], int]] = {}      # name -> (stamp, characters indexed)
        self.skipped: list[str] = []
        self.lock = threading.Lock()
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.execute("CREATE VIRTUAL TABLE part USING fts5(name, body, words, file UNINDEXED, first UNINDEXED, "
                        "last UNINDEXED, page UNINDEXED, tokenize='porter unicode61')")

    def _walk(self):
        for directory, folders, names in os.walk(self.folder):      # does not follow links to folders
            # a Windows junction looks like a folder: walk only folders that really are where they appear
            folders[:] = sorted(f for f in folders if f not in SKIP_DIRS
                                and os.path.normcase(os.path.realpath(os.path.join(directory, f))) == os.path.normcase(os.path.join(directory, f)))
            for name in sorted(names):
                path = Path(directory) / name
                try:
                    if path.is_file() and path.resolve().is_relative_to(self.folder):
                        yield path, path.stat()
                except OSError:
                    continue

    def refresh(self) -> None:
        seen, total, self.skipped = set(), 0, []
        for path, stat in self._walk():
            name = path.relative_to(self.folder).as_posix()
            stamp = (stat.st_mtime_ns, stat.st_size)
            known = self.files.get(name)
            if known and known[0] == stamp and total < self.max_chars:
                seen.add(name)
                total += known[1]
                continue
            self.db.execute("DELETE FROM part WHERE file = ?", (name,))
            self.files.pop(name, None)
            if stat.st_size > MAX_FILE_BYTES or total >= self.max_chars:
                self.skipped.append(name)
                continue
            try:
                lines = self.lines_of(path)
            except (OSError, ValueError):      # a picture or a scanned file has no text
                lines = []
            if any("\0" in line for line in lines[:20]):
                lines = []
            lines = [line.encode("utf-8", "replace").decode("utf-8") for line in lines]      # half a character from a PDF
            size = sum(map(len, lines))
            for first, last, page in _parts(path, lines, self.marks.get(path.suffix.lower())) if lines else []:
                body = "\n".join(lines[first - 1:last])
                self.db.execute("INSERT INTO part VALUES(?, ?, ?, ?, ?, ?, ?)",
                                (name, body, _CAMEL.sub(" ", " ".join(_CAMEL_WORD.findall(body))), name, first, last, page))
            self.files[name] = (stamp, size)
            seen.add(name)
            total += size
        for name in set(self.files) - seen:
            self.db.execute("DELETE FROM part WHERE file = ?", (name,))
            del self.files[name]

    def search(self, query: str, hidden: Callable[[str], bool] = lambda _name: False) -> str:
        words = [w for w in dict.fromkeys(re.findall(r"\w+", _CAMEL.sub(" ", query).casefold())) if w not in STOPWORDS][:40]
        with self.lock:
            self.refresh()
            rows = self.db.execute("SELECT file, first, last, page, body FROM part WHERE part MATCH ? ORDER BY rank LIMIT ?",
                                   (" OR ".join(f'"{w}"' for w in words), HITS * 4)).fetchall() if words else []
            rows = [row for row in rows if not hidden(row[0])][:HITS]
        found = [f"{file}:{first}-{last}{f' [{page}]' if page else ''}\n{body[:HIT_CHARS]}" for file, first, last, page, body in rows]
        out = "\n\n".join(found) or "no matches"
        if self.skipped:
            out += f"\n\n({len(self.skipped)} files not searched, too large for the index, such as {', '.join(self.skipped[:5])}; use grep on them)"
        return out
