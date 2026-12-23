"""Tokenising, chunking, fact extraction and file readers. Pure local, no network."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ..context_pager.symbols import extract_symbols, language_for

TEXT_SUFFIXES = frozenset({".md", ".txt", ".tex", ".rst"})
PDF_SUFFIX = ".pdf"
MAX_FILE_BYTES = 8 * 1024 * 1024
CHUNK_CHARS = 900
_TOKEN = re.compile(r"[A-Za-z0-9_+#.]+")
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)]|\\item)\s+")
STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "will", "with", "you", "your", "we", "our", "their", "they", "i", "my", "me", "not", "but", "if", "so", "than", "then", "there", "these", "those", "can", "may", "also", "into", "about", "over", "per", "via", "using", "use", "used", "within", "across", "more", "most", "such", "other"]
)


def tokens(text: str) -> list[str]:
    return [t.strip(".").lower() for t in _TOKEN.findall(text) if t.strip(".")]


def content_words(text: str) -> set[str]:
    return {t for t in tokens(text) if t not in STOPWORDS and len(t) > 1}


def fact_id(text: str) -> str:
    """Stable id from normalised fact text: the same sentence always has the same id."""
    norm = " ".join(tokens(text))
    return "f-" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


def read_text(path: Path) -> tuple[str, str] | None:
    """(kind, text) for a supported file, or None. PDF needs ``pypdf`` already installed."""
    suffix = path.suffix.lower()
    if path.stat().st_size > MAX_FILE_BYTES:
        return None
    if suffix == PDF_SUFFIX:
        try:
            from pypdf import PdfReader
        except ImportError:
            return None  # no parser installed: skip rather than guess
        return "pdf", "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    if suffix in TEXT_SUFFIXES:
        return "doc", path.read_text(encoding="utf-8", errors="replace")
    if language_for(path):
        return "code", path.read_text(encoding="utf-8", errors="replace")
    return None


def doc_chunks(text: str) -> list[tuple[str, int, int]]:
    """(chunk text, start line, end line): paragraphs packed up to CHUNK_CHARS."""
    chunks: list[tuple[str, int, int]] = []
    buf: list[str] = []
    start = 1
    size = 0
    for number, line in enumerate(text.splitlines(), 1):
        paragraph_break = not line.strip() and size >= CHUNK_CHARS // 2
        if buf and (paragraph_break or size + len(line) > CHUNK_CHARS):
            chunks.append(("\n".join(buf).strip(), start, number - 1))
            buf, size, start = [], 0, number
        if line.strip() or buf:
            if not buf:
                start = number
            buf.append(line)
            size += len(line) + 1
    if buf and "".join(buf).strip():
        chunks.append(("\n".join(buf).strip(), start, start + len(buf) - 1))
    return [c for c in chunks if c[0]]


def code_chunks(path: str, text: str) -> tuple[list[tuple[str, int, int, str]], list]:
    """Symbol-aligned chunks (text, start, end, symbol name) plus the symbols."""
    lines = text.splitlines()
    symbols = extract_symbols(path, text)
    out = []
    for sym in symbols:
        body = "\n".join(lines[sym.start_line - 1 : sym.end_line])[: CHUNK_CHARS * 3]
        out.append((body, sym.start_line, sym.end_line, sym.name))
    if not out and text.strip():
        out = [(c, s, e, "") for c, s, e in doc_chunks(text)]
    return out, symbols


def extract_facts(text: str) -> list[tuple[str, int]]:
    """Atomic claims: bullet lines and standalone sentences of 4+ words, with line numbers."""
    facts: list[tuple[str, int]] = []
    for number, line in enumerate(text.splitlines(), 1):
        stripped = _BULLET.sub("", line).strip().lstrip("#").strip()
        if not stripped or stripped.startswith(("\\", "%")) and not _BULLET.match(line):
            continue
        parts = [stripped] if _BULLET.match(line) else re.split(r"(?<=[.!?])\s+", stripped)
        for part in parts:
            part = part.strip()
            if len(part.split()) >= 4:
                facts.append((part, number))
    return facts
