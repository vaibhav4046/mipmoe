"""Tokenising, chunking, fact extraction and file readers. Pure local, no network."""
from __future__ import annotations

import hashlib
import re
import zipfile
from functools import lru_cache
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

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


# --- PDF and Office files, for the agent ------------------------------------------------------------------------------

DOCUMENT_SUFFIXES = frozenset({PDF_SUFFIX, ".docx", ".xlsx", ".pptx"})
UNREADABLE = {".doc": "an old Word file. Open it and save it as .docx or PDF", ".xls": "an old Excel file. Open it and save it as .xlsx or CSV",
              ".ppt": "an old PowerPoint file. Open it and save it as .pptx or PDF"}
MAX_DOCUMENT_BYTES = 50 * 2**20
NO_PAGE_TEXT = "(no text on this page: it is probably a scanned image, and Apex does not read scanned pages)"
PAGE_MARK = re.compile(r"\[(page \d+)\]")
MARKS = {PDF_SUFFIX: PAGE_MARK, ".xlsx": re.compile(r"\[(sheet .*)\]"), ".pptx": re.compile(r"\[(slide \d+.*)\]")}     # the line that starts a part
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


class DocumentError(ValueError):
    """The file cannot be read as text. The text says why, and what to do."""


def pdf_text(path: Path) -> str:
    """Each page starts with a line ``[page N]``, so that an answer can cite it."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    if reader.is_encrypted and not reader.decrypt(""):
        raise DocumentError("it has a password. Save a copy without the password")
    pages = []
    for number, page in enumerate(reader.pages, 1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:  # noqa: BLE001 - one damaged page must not lose the rest
            text = "(this page could not be read)"
        text = re.sub(r"(?m)^\[page ", " [page ", text)      # text of the file must not pass for a page mark
        pages.append(f"[page {number}]\n{text or NO_PAGE_TEXT}")
    return "\n".join(pages)


def _paragraph(node) -> str:
    marks = {_W + "tab": "\t", _W + "br": "\n", _W + "cr": "\n"}
    return "".join(item.text or "" if item.tag == _W + "t" else marks.get(item.tag, "")
                   for run in node.iter(_W + "r") for item in run)


def _blocks(node):
    for child in node:
        if child.tag == _W + "p":
            yield _paragraph(child)
        elif child.tag == _W + "tr":
            yield " | ".join(" ".join(_blocks(cell)) for cell in child if cell.tag not in (_W + "trPr", _W + "tblPrEx"))
        else:
            yield from _blocks(child)


class _Office:
    """The XML parts of one Office file, with a limit on all the bytes that they unpack to (zip bombs)."""

    def __init__(self, bundle: zipfile.ZipFile, kind: str) -> None:
        self.bundle, self.kind, self.left = bundle, kind, MAX_DOCUMENT_BYTES

    def xml(self, name: str) -> ElementTree.Element:
        item = self.bundle.getinfo(name)
        self.left -= item.file_size      # zipfile never gives more bytes than this
        if self.left < 0:
            raise DocumentError("its text is too large")
        data = self.bundle.read(item)
        if b"<!DOCTYPE" in data or b"\0" in data:     # Office writes neither; an entity can grow without limit
            raise DocumentError(f"it is not a normal {self.kind} file")
        return ElementTree.fromstring(data)

    def targets(self, main: str) -> dict[str, str]:
        """Relationship id -> part name, for the sheets or slides of the main part."""
        folder, name = main.split("/")
        found = {}
        for item in self.xml(f"{folder}/_rels/{name}.rels"):
            target = item.get("Target", "")
            found[item.get("Id")] = target.lstrip("/") if target.startswith("/") else str(PurePosixPath(folder, target))
        return found


def docx_text(path: Path) -> str:
    """The body of a .docx: one line for each paragraph and table row."""
    with zipfile.ZipFile(path) as bundle:
        root = _Office(bundle, "Word").xml("word/document.xml")
    return "[Word file: body text only, no page numbers, automatic list numbers are not shown]\n" + "\n".join(_blocks(root))


def xlsx_text(path: Path) -> str:
    """Each sheet starts with ``[sheet NAME]``; each row is one line of ``CELL=value``."""
    with zipfile.ZipFile(path) as bundle:
        office = _Office(bundle, "Excel")
        strings = []
        if "xl/sharedStrings.xml" in bundle.namelist():
            for item in office.xml("xl/sharedStrings.xml"):      # not rPh: that is how to say the text, not the text
                strings.append("".join(t.text or "" for part in item if part.tag != _S + "rPh" for t in part.iter(_S + "t")))
        targets = office.targets("xl/workbook.xml")
        lines = ["[Excel file: saved values only. A formula shows its last result, a date shows as a number]"]
        size = 0
        for sheet in office.xml("xl/workbook.xml").iter(_S + "sheet"):
            lines.append(f"[sheet {' '.join(sheet.get('name', '').split())}]")
            for row in office.xml(targets[sheet.get(_R + "id")]).iter(_S + "row"):
                cells = []
                for cell in row.iter(_S + "c"):
                    kind, value = cell.get("t"), cell.findtext(_S + "v")
                    if kind == "inlineStr":
                        value = "".join(t.text or "" for t in cell.iter(_S + "t"))
                    elif kind == "s" and value is not None:
                        value = strings[int(value)]
                    elif kind == "b" and value is not None:
                        value = "TRUE" if value == "1" else "FALSE"
                    if value:
                        cells.append(f"{cell.get('r', '?')}={' '.join(value.split())}")
                        size += len(cells[-1])
                        if size > MAX_DOCUMENT_BYTES:       # one long string can be named by many cells
                            raise DocumentError("its text is too large")
                if cells:
                    lines.append(" | ".join(cells))
    return "\n".join(lines)


def _slide_blocks(node):
    for child in node:
        if child.tag == _A + "p":
            text = "".join(item.text or "" if item.tag == _A + "t" else " " if item.tag == _A + "br" else "" for item in child.iter())
            if text.strip():
                yield re.sub(r"^\[slide ", " [slide ", " ".join(text.split()))      # text must not pass for a slide mark
        elif child.tag == _A + "tr":
            yield " | ".join(" ".join(_slide_blocks(cell)) for cell in child if cell.tag == _A + "tc")
        elif not child.tag.endswith("}Fallback"):       # the same content again, for old programs
            yield from _slide_blocks(child)


def pptx_text(path: Path) -> str:
    """Each slide starts with ``[slide N]``, with its name when it has one, in the order of the show."""
    with zipfile.ZipFile(path) as bundle:
        office = _Office(bundle, "PowerPoint")
        targets = office.targets("ppt/presentation.xml")
        lines = ["[PowerPoint file: text of the slides only; no speaker notes, no text in pictures or charts]"]
        for number, slide in enumerate(office.xml("ppt/presentation.xml").iter(_P + "sldId"), 1):
            root = office.xml(targets[slide.get(_R + "id")])
            common = root.find(_P + "cSld")
            name = " ".join((common.get("name", "") if common is not None else "").split())
            lines.append(f"[slide {number}: {name}]" if name else f"[slide {number}]")
            lines.extend(_slide_blocks(root))
    return "\n".join(lines)


@lru_cache(maxsize=16)       # a search reads each document again and again
def _extract(path: str, _changed: int, _size: int) -> str:
    readers = {PDF_SUFFIX: pdf_text, ".docx": docx_text, ".xlsx": xlsx_text, ".pptx": pptx_text}
    return readers[Path(path).suffix.lower()](Path(path))


def document_text(path: Path) -> str:
    """Text of a PDF, .docx, .xlsx or .pptx file, or DocumentError."""
    stat = path.stat()
    if stat.st_size > MAX_DOCUMENT_BYTES:
        raise DocumentError(f"it is larger than {MAX_DOCUMENT_BYTES // 2**20} MB")
    try:
        return _extract(str(path), stat.st_mtime_ns, stat.st_size)
    except DocumentError:
        raise
    except ImportError as exc:
        raise DocumentError("the package pypdf is missing. Start Apex with Start-Apex.cmd, which installs it") from exc
    except Exception as exc:  # noqa: BLE001 - the libraries raise many kinds for a damaged file
        raise DocumentError(f"it is damaged or not the kind of file that its name says ({type(exc).__name__})") from exc


def read_text(path: Path) -> tuple[str, str] | None:
    """(kind, text) for a supported file, or None. PDF needs ``pypdf``, which is a dependency."""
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
