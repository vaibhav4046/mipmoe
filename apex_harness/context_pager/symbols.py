"""Language-agnostic symbol extraction for source files.

Each language uses regular expressions plus indentation/brace heuristics, so
the pager needs no third-party parser. Markdown files yield heading sections. Line numbers are 1-based and ``bytes``
counts the UTF-8 size of the symbol span.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".h": "cpp",
    ".c": "cpp",
    ".rs": "rust",
    ".go": "go",
    ".md": "markdown",
    ".markdown": "markdown",
}

SOURCE_EXTENSIONS: tuple[str, ...] = tuple(sorted(LANGUAGE_BY_EXTENSION))


@dataclass(frozen=True)
class Symbol:
    """One extracted declaration and the span it covers."""

    path: str
    name: str
    kind: str
    start_line: int
    end_line: int
    bytes: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Symbol:
        return cls(
            path=data["path"],
            name=data["name"],
            kind=data["kind"],
            start_line=data["start_line"],
            end_line=data["end_line"],
            bytes=data["bytes"],
        )


def language_for(path: str | Path) -> str | None:
    """Language name for a file extension, or None when unsupported."""
    return LANGUAGE_BY_EXTENSION.get(Path(path).suffix.lower())


def extract_symbols(path: str | Path, text: str) -> list[Symbol]:
    """Extract symbols from source text, ordered by start line then name."""
    language = language_for(path)
    if language is None:
        return []
    found = _EXTRACTORS[language](text)
    return _collect(path, text, found)


def _collect(path: str | Path, text: str, found: list[tuple[str, str, int, int]]) -> list[Symbol]:
    lines = text.splitlines()
    if not lines:
        return []
    unique: dict[tuple[int, str, str], Symbol] = {}
    for name, kind, start_line, end_line in found:
        start = max(1, start_line)
        end = min(len(lines), max(start, end_line))
        key = (start, name, kind)
        if key in unique:
            continue
        unique[key] = Symbol(
            path=str(path),
            name=name,
            kind=kind,
            start_line=start,
            end_line=end,
            bytes=_span_bytes(lines, start, end),
        )
    return sorted(unique.values(), key=lambda s: (s.start_line, s.name, s.kind))


def _span_bytes(lines: list[str], start_line: int, end_line: int) -> int:
    return len("\n".join(lines[start_line - 1:end_line]).encode("utf-8"))


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip())


def _strip_code_noise(line: str, in_block_comment: bool) -> tuple[str, bool]:
    """Blank out C-style comments and string literals for brace counting."""
    out: list[str] = []
    i = 0
    while i < len(line):
        if in_block_comment:
            end = line.find("*/", i)
            if end == -1:
                return "".join(out), True
            i = end + 2
            in_block_comment = False
            continue
        if line.startswith("//", i):
            break
        if line.startswith("/*", i):
            in_block_comment = True
            i += 2
            continue
        ch = line[i]
        if ch in "\"'`":
            quote = ch
            i += 1
            while i < len(line):
                if line[i] == "\\":
                    i += 2
                    continue
                if line[i] == quote:
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out), in_block_comment


def _brace_end(lines: list[str], start_line: int) -> int:
    """Line where the brace block opened at or after start_line closes."""
    depth = 0
    seen = False
    in_block = False
    for i in range(start_line - 1, len(lines)):
        code, in_block = _strip_code_noise(lines[i], in_block)
        for ch in code:
            if ch == "{":
                depth += 1
                seen = True
            elif ch == "}":
                depth -= 1
                if seen and depth <= 0:
                    return i + 1
    return len(lines)


def _has_body(lines: list[str], start_line: int, lookahead: int = 3) -> bool:
    """True when a declaration gets a brace body before its semicolon."""
    for i in range(start_line - 1, min(len(lines), start_line - 1 + lookahead)):
        code, _ = _strip_code_noise(lines[i], False)
        if "{" in code:
            return True
        if ";" in code:
            return False
    return False


def _statement_end(lines: list[str], start_line: int) -> int:
    """Last line of a statement that may span balanced brackets."""
    depth = 0
    for i in range(start_line - 1, len(lines)):
        code, _ = _strip_code_noise(lines[i], False)
        depth += sum(code.count(ch) for ch in "([{")
        depth -= sum(code.count(ch) for ch in ")]}")
        if depth <= 0:
            return i + 1
    return len(lines)


# ---------------------------------------------------------------------------
# Python
# ---------------------------------------------------------------------------

_PY_CLASS = re.compile(r"^(?P<indent>\s*)class\s+(?P<name>\w+)")
_PY_DEF = re.compile(r"^(?P<indent>\s*)(?:async\s+)?def\s+(?P<name>\w+)")
_PY_CONST = re.compile(r"^(?P<name>[A-Z][A-Z0-9_]*)\s*(?::[^=]+)?=")


def _python_block_end(lines: list[str], start_line: int, indent: int) -> int:
    end = start_line
    for i in range(start_line, len(lines)):
        line = lines[i]
        if not line.strip():
            continue
        if _indent_of(line) <= indent:
            return end
        end = i + 1
    return end


def _with_decorators(lines: list[str], start_line: int, indent: int) -> int:
    start = start_line
    i = start_line - 2
    while i >= 0 and lines[i].strip().startswith("@") and _indent_of(lines[i]) == indent:
        start = i + 1
        i -= 1
    return start


def _python_statement_end(lines: list[str], start_line: int) -> int:
    depth = 0
    for i in range(start_line - 1, len(lines)):
        code = lines[i].split("#", 1)[0]
        depth += sum(code.count(ch) for ch in "([{")
        depth -= sum(code.count(ch) for ch in ")]}")
        if depth <= 0 and not code.rstrip().endswith("\\"):
            return i + 1
    return len(lines)


def _extract_python(text: str) -> list[tuple[str, str, int, int]]:
    lines = text.splitlines()
    found: list[tuple[str, str, int, int]] = []
    classes: list[tuple[int, str]] = []
    for i, line in enumerate(lines, start=1):
        match = _PY_CLASS.match(line)
        if match:
            indent = len(match.group("indent"))
            while classes and classes[-1][0] >= indent:
                classes.pop()
            classes.append((indent, match.group("name")))
            found.append(
                (match.group("name"), "class", _with_decorators(lines, i, indent),
                 _python_block_end(lines, i, indent))
            )
            continue
        match = _PY_DEF.match(line)
        if match:
            indent = len(match.group("indent"))
            while classes and classes[-1][0] >= indent:
                classes.pop()
            kind = "method" if classes else "function"
            found.append(
                (match.group("name"), kind, _with_decorators(lines, i, indent),
                 _python_block_end(lines, i, indent))
            )
            continue
        if not line[:1].isspace():
            match = _PY_CONST.match(line)
            if match:
                found.append((match.group("name"), "constant", i, _python_statement_end(lines, i)))
    return found


# ---------------------------------------------------------------------------
# TypeScript / JavaScript
# ---------------------------------------------------------------------------

_JS_CLASS = re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+(\w+)")
_JS_FUNCTION = re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*(\w+)\s*\(")
_JS_ARROW = re.compile(
    r"^\s*(?:export\s+)?const\s+(\w+)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>"
)
_JS_CONST = re.compile(r"^\s*(?:export\s+)?const\s+([A-Z][A-Z0-9_]*)\s*=")
_JS_METHOD = re.compile(
    r"^\s+(?:static\s+)?(?:async\s+)?(?:get\s+|set\s+)?(\w+)\s*\([^;{}]*\)\s*(?::\s*[^{]+)?\{"
)


def _extract_js(text: str) -> list[tuple[str, str, int, int]]:
    lines = text.splitlines()
    found: list[tuple[str, str, int, int]] = []
    class_spans: list[tuple[int, int]] = []
    for i, line in enumerate(lines, start=1):
        match = _JS_CLASS.match(line)
        if match:
            end = _brace_end(lines, i) if _has_body(lines, i) else i
            class_spans.append((i, end))
            found.append((match.group(1), "class", i, end))
    for i, line in enumerate(lines, start=1):
        if any(start < i <= end for start, end in class_spans):
            match = _JS_METHOD.match(line)
            if match:
                found.append((match.group(1), "method", i, _brace_end(lines, i)))
    for i, line in enumerate(lines, start=1):
        match = _JS_FUNCTION.match(line)
        if match:
            found.append(
                (match.group(1), "function", i,
                 _brace_end(lines, i) if _has_body(lines, i) else i)
            )
            continue
        match = _JS_ARROW.match(line)
        if match:
            end = _brace_end(lines, i) if "{" in line else i
            found.append((match.group(1), "function", i, end))
            continue
        match = _JS_CONST.match(line)
        if match:
            found.append((match.group(1), "constant", i, _statement_end(lines, i)))
    return found


# ---------------------------------------------------------------------------
# C / C++
# ---------------------------------------------------------------------------

_CPP_TYPE = re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?(class|struct)\s+(\w+)\b")
_CPP_ENUM = re.compile(r"^\s*enum\s+(?:class\s+|struct\s+)?(\w+)\b")
_CPP_CONTROL = {"if", "for", "while", "switch", "catch", "return", "sizeof", "else", "do", "try"}


def _cpp_function_name(head: str) -> str | None:
    index = head.find("(")
    if index == -1:
        return None
    before = head[:index].strip()
    match = re.search(r"([~\w]+)\s*$", before)
    if not match:
        return None
    name = match.group(1)
    return None if name in _CPP_CONTROL else name


def _extract_cpp(text: str) -> list[tuple[str, str, int, int]]:
    lines = text.splitlines()
    found: list[tuple[str, str, int, int]] = []
    type_spans: list[tuple[int, int]] = []
    for i, line in enumerate(lines, start=1):
        match = _CPP_TYPE.match(line)
        if match:
            kind = "class" if match.group(1) == "class" else "struct"
            end = _brace_end(lines, i) if _has_body(lines, i) else i
            type_spans.append((i, end))
            found.append((match.group(2), kind, i, end))
            continue
        match = _CPP_ENUM.match(line)
        if match:
            end = _brace_end(lines, i) if _has_body(lines, i) else i
            found.append((match.group(1), "enum", i, end))
    for i, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "//", "/*", "*", "template")):
            continue
        if stripped.endswith(":") and not stripped.endswith("::"):
            continue
        probe = stripped
        j = i
        while "{" not in probe and ";" not in probe and j < len(lines) and j - i < 3:
            j += 1
            probe += " " + lines[j - 1].strip()
        head = probe.split("{", 1)[0]
        if "{" not in probe or "(" not in head or ")" not in head:
            continue
        name = _cpp_function_name(head)
        if not name:
            continue
        kind = "method" if any(start < i < end for start, end in type_spans) else "function"
        found.append((name, kind, i, _brace_end(lines, i)))
    for i, line in enumerate(lines, start=1):
        match = re.search(r"\b([A-Z][A-Z0-9_]{2,})\s*=", line)
        if match and (
            "constexpr" in line or re.match(r"^\s*(?:static\s+)?const\b", line)
        ):
            found.append((match.group(1), "constant", i, i))
    return found


# ---------------------------------------------------------------------------
# Rust
# ---------------------------------------------------------------------------

_RUST_TYPE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(struct|enum)\s+(\w+)")
_RUST_FN = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?"
    r"(?:extern\s+\"[^\"]+\"\s+)?fn\s+(\w+)"
)
_RUST_IMPL = re.compile(r"^\s*(?:pub\s+)?impl(?:<[^>]*>)?\s+(?:\w+\s+for\s+)?(\w+)")
_RUST_CONST = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const|static)\s+([A-Z][A-Z0-9_]*)\s*:"
)


def _extract_rust(text: str) -> list[tuple[str, str, int, int]]:
    lines = text.splitlines()
    found: list[tuple[str, str, int, int]] = []
    impl_spans: list[tuple[int, int]] = []
    for i, line in enumerate(lines, start=1):
        match = _RUST_TYPE.match(line)
        if match:
            end = _brace_end(lines, i) if _has_body(lines, i) else i
            found.append((match.group(2), match.group(1), i, end))
            continue
        match = _RUST_IMPL.match(line)
        if match:
            end = _brace_end(lines, i) if _has_body(lines, i) else i
            impl_spans.append((i, end))
    for i, line in enumerate(lines, start=1):
        match = _RUST_FN.match(line)
        if match:
            kind = "method" if any(start < i < end for start, end in impl_spans) else "function"
            found.append((match.group(1), kind, i, _brace_end(lines, i)))
            continue
        match = _RUST_CONST.match(line)
        if match:
            found.append((match.group(1), "constant", i, i))
    return found


# ---------------------------------------------------------------------------
# Go
# ---------------------------------------------------------------------------

_GO_METHOD = re.compile(r"^func\s+\([^)]*\)\s*(\w+)(?:\[[^\]]*\])?\s*\(")
_GO_FUNC = re.compile(r"^func\s+(\w+)(?:\[[^\]]*\])?\s*\(")
_GO_STRUCT = re.compile(r"^type\s+(\w+)\s+struct\b")
_GO_CONST = re.compile(r"^(?:const|var)\s+([A-Z]\w*)\b")
_GO_CONST_START = re.compile(r"^const\s*\($")
_GO_CONST_ITEM = re.compile(r"^\s+([A-Z]\w*)\b")


def _extract_go(text: str) -> list[tuple[str, str, int, int]]:
    lines = text.splitlines()
    found: list[tuple[str, str, int, int]] = []
    in_const_block = False
    for i, line in enumerate(lines, start=1):
        if _GO_CONST_START.match(line):
            in_const_block = True
            continue
        if in_const_block:
            if line.strip() == ")":
                in_const_block = False
                continue
            match = _GO_CONST_ITEM.match(line)
            if match:
                found.append((match.group(1), "constant", i, i))
            continue
        match = _GO_METHOD.match(line)
        if match:
            found.append((match.group(1), "method", i, _brace_end(lines, i)))
            continue
        match = _GO_FUNC.match(line)
        if match:
            found.append((match.group(1), "function", i, _brace_end(lines, i)))
            continue
        match = _GO_STRUCT.match(line)
        if match:
            found.append((match.group(1), "struct", i, _brace_end(lines, i)))
            continue
        match = _GO_CONST.match(line)
        if match:
            found.append((match.group(1), "constant", i, i))
    return found


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

_MD_HEADING = re.compile(r"^(#{1,6})\s+(\S.*)")
_MD_FENCE = re.compile(r"^\s*(```|~~~)")


def _extract_markdown(text: str) -> list[tuple[str, str, int, int]]:
    """Heading sections as symbols.

    A section runs from its heading to the line before the next heading of any
    level, so sections never overlap; the name is the heading breadcrumb
    ("Install > Windows") so parent headings stay searchable. Headings inside
    fenced code blocks are ignored. A file without headings is one "document".
    """
    lines = text.splitlines()
    headings: list[tuple[int, int, str]] = []
    fence: str | None = None
    for i, line in enumerate(lines, start=1):
        marker = _MD_FENCE.match(line)
        if marker:
            if fence is None:
                fence = marker.group(1)
            elif fence == marker.group(1):
                fence = None
            continue
        if fence is None:
            match = _MD_HEADING.match(line)
            if match:
                headings.append((i, len(match.group(1)), match.group(2).rstrip().rstrip("#").rstrip() or match.group(2)))
    if not headings:
        return [("document", "document", 1, len(lines))] if text.strip() else []

    found: list[tuple[str, str, int, int]] = []
    first = headings[0][0]
    if any(line.strip() for line in lines[: first - 1]):
        found.append(("(preamble)", "section", 1, first - 1))
    trail: list[tuple[int, str]] = []
    for index, (line_no, level, title) in enumerate(headings):
        while trail and trail[-1][0] >= level:
            trail.pop()
        trail.append((level, title))
        end = headings[index + 1][0] - 1 if index + 1 < len(headings) else len(lines)
        found.append((" > ".join(name for _, name in trail), "section", line_no, end))
    return found


_EXTRACTORS = {
    "markdown": _extract_markdown,
    "python": _extract_python,
    "typescript": _extract_js,
    "javascript": _extract_js,
    "cpp": _extract_cpp,
    "rust": _extract_rust,
    "go": _extract_go,
}
