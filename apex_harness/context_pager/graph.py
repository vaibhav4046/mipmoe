"""File dependency graph from import/include/use statements.

``extract_import_specs`` pulls raw import targets out of one file with
regular expressions; ``build_graph`` resolves them against the indexed file
set. Only edges that land on a repository file are kept, so third-party and
standard-library imports drop out. Resolution is heuristic by design:

  Python    ``import a.b`` / ``from .a import b`` -> a/b.py or a/b/__init__.py
            (repo root first, then a unique ``*/a/b.py`` for src layouts)
  JS/TS     relative specifiers only, with extension and index probing
  C/C++     quoted ``#include`` relative to the file, the root, or unique suffix
  Rust      ``mod x;`` and ``use crate::a::b`` under the crate source root
  Go        import paths under a module declared by a go.mod in the repo
  Markdown  relative links to other indexed files
"""
from __future__ import annotations

import posixpath
import re
from pathlib import PurePosixPath

from .symbols import language_for

_PY_IMPORT = re.compile(r"^\s*import\s+(.+)$")
_PY_FROM = re.compile(r"^\s*from\s+(\.*[\w.]*)\s+import\s+(.+)$")
_JS_IMPORT = re.compile(
    r"""(?:\bfrom\s+|\bimport\s+|\brequire\s*\(\s*|\bimport\s*\(\s*)["']([^"']+)["']"""
)
_CPP_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"')
_RUST_MOD = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;")
_RUST_USE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?use\s+crate::([\w:]+)")
_GO_IMPORT_LINE = re.compile(r'^\s*import\s+(?:[\w.]+\s+)?"([^"]+)"')
_GO_BLOCK_ITEM = re.compile(r'^\s*(?:[\w.]+\s+)?"([^"]+)"')
_MD_LINK = re.compile(r"\]\(\s*<?([^)\s>#?]+)")
_JS_EXTENSIONS = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")
_RUST_ROOTS = ("lib.rs", "main.rs", "mod.rs")


def _python_specs(text: str) -> list[str]:
    specs: list[str] = []
    for line in text.splitlines():
        match = _PY_FROM.match(line)
        if match:
            module = match.group(1)
            specs.append(module)
            # ponytail: only names on the "from" line; a parenthesised
            # multi-line list still resolves the base module.
            for name in match.group(2).split("#", 1)[0].strip("() \t").split(","):
                name = name.strip().split(" as ")[0].strip()
                if name.isidentifier():
                    specs.append(f"{module}{'' if module.endswith('.') else '.'}{name}")
            continue
        match = _PY_IMPORT.match(line)
        if match:
            for part in match.group(1).split("#", 1)[0].split(","):
                name = part.strip().split(" as ")[0].strip()
                if name and all(piece.isidentifier() for piece in name.split(".")):
                    specs.append(name)
    return specs


def _go_specs(text: str) -> list[str]:
    specs: list[str] = []
    in_block = False
    for line in text.splitlines():
        stripped = line.strip()
        if in_block:
            if stripped.startswith(")"):
                in_block = False
                continue
            match = _GO_BLOCK_ITEM.match(line)
            if match:
                specs.append(match.group(1))
        elif stripped.startswith("import ("):
            in_block = True
        else:
            match = _GO_IMPORT_LINE.match(line)
            if match:
                specs.append(match.group(1))
    return specs


def _line_specs(pattern: re.Pattern[str], text: str, prefix: str = "") -> list[str]:
    return [prefix + m.group(1) for m in map(pattern.match, text.splitlines()) if m]


def extract_import_specs(path: str, text: str) -> list[str]:
    """Raw import targets of one file, deduplicated, in first-seen order."""
    language = language_for(path)
    if language == "python":
        specs = _python_specs(text)
    elif language in ("typescript", "javascript"):
        specs = _JS_IMPORT.findall(text)
    elif language == "cpp":
        specs = _line_specs(_CPP_INCLUDE, text)
    elif language == "rust":
        specs = _line_specs(_RUST_MOD, text, "mod:") + _line_specs(_RUST_USE, text, "use:")
    elif language == "go":
        specs = _go_specs(text)
    elif language == "markdown":
        specs = [s for s in _MD_LINK.findall(text) if "://" not in s and ":" not in s]
    else:
        specs = []
    return list(dict.fromkeys(specs))


class _Files:
    """Indexed paths with the lookups resolution needs."""

    def __init__(self, paths: list[str], go_modules: dict[str, str]):
        self.paths = set(paths)
        self.go_modules = go_modules
        self.by_name: dict[str, list[str]] = {}
        self.by_dir: dict[str, list[str]] = {}
        for path in sorted(paths):
            pure = PurePosixPath(path)
            self.by_name.setdefault(pure.name, []).append(path)
            self.by_dir.setdefault(_dir(path), []).append(path)

    def first(self, candidates: list[str], suffix_ok: bool = False) -> str | None:
        for candidate in candidates:
            if candidate in self.paths:
                return candidate
        if suffix_ok:
            for candidate in candidates:
                tail = "/" + candidate
                hits = [
                    p for p in self.by_name.get(PurePosixPath(candidate).name, [])
                    if p.endswith(tail)
                ]
                if len(hits) == 1:  # ambiguous suffixes stay unresolved
                    return hits[0]
        return None


def _dir(path: str) -> str:
    parent = posixpath.dirname(path)
    return parent


def _join(base: str, relative: str) -> str | None:
    joined = posixpath.normpath(posixpath.join(base, relative))
    return None if joined.startswith("..") or joined == "." else joined


def _resolve_python(spec: str, source: str, files: _Files) -> list[str]:
    level = len(spec) - len(spec.lstrip("."))
    parts = [piece for piece in spec[level:].split(".") if piece]
    if level:
        base = PurePosixPath(source).parent
        for _ in range(level - 1):
            base = base.parent
        parts = list(base.parts) + parts
    stem = "/".join(parts)
    candidates = [f"{stem}.py", f"{stem}/__init__.py"] if stem else ["__init__.py"]
    hit = files.first(candidates, suffix_ok=not level)
    return [hit] if hit else []


def _resolve_js(spec: str, source: str, files: _Files) -> list[str]:
    if not spec.startswith("."):
        return []
    target = _join(_dir(source), spec)
    if target is None:
        return []
    stems = [target]
    for extension in (".js", ".mjs", ".cjs", ".jsx"):  # TS imports written as .js
        if target.endswith(extension):
            stems.append(target[: -len(extension)])
    candidates = [target]
    for stem in stems:
        candidates += [stem + ext for ext in _JS_EXTENSIONS]
        candidates += [f"{stem}/index{ext}" for ext in _JS_EXTENSIONS]
    hit = files.first(candidates)
    return [hit] if hit else []


def _resolve_cpp(spec: str, source: str, files: _Files) -> list[str]:
    local = _join(_dir(source), spec)
    rooted = posixpath.normpath(spec)
    candidates = ([local] if local else []) + ([] if rooted.startswith("..") else [rooted])
    hit = files.first(candidates, suffix_ok=True)
    return [hit] if hit else []


def _rust_crate_root(source: str, files: _Files) -> str:
    directory = _dir(source)
    probe = directory
    while True:
        if any(posixpath.join(probe, name) in files.paths for name in ("lib.rs", "main.rs")):
            return probe
        if not probe:
            return directory
        probe = posixpath.dirname(probe)


def _resolve_rust(spec: str, source: str, files: _Files) -> list[str]:
    kind, _, value = spec.partition(":")
    if kind == "mod":
        name = PurePosixPath(source).name
        base = _dir(source) if name in _RUST_ROOTS else posixpath.join(
            _dir(source), PurePosixPath(source).stem
        )
        candidates = [posixpath.join(base, f"{value}.rs"), posixpath.join(base, value, "mod.rs")]
    else:
        # ponytail: crate:: paths only; self::/super:: are left unresolved.
        root = _rust_crate_root(source, files)
        parts = [piece for piece in value.split("::") if piece]
        candidates = []
        for count in range(len(parts), 0, -1):
            stem = posixpath.join(root, *parts[:count])
            candidates += [f"{stem}.rs", posixpath.join(stem, "mod.rs")]
    hit = files.first(candidates)
    return [hit] if hit else []


def _resolve_go(spec: str, source: str, files: _Files) -> list[str]:
    for module_dir, module in files.go_modules.items():
        if spec != module and not spec.startswith(module + "/"):
            continue
        package_dir = posixpath.normpath(posixpath.join(module_dir, spec[len(module):].lstrip("/")))
        package_dir = "" if package_dir == "." else package_dir
        return [
            path for path in files.by_dir.get(package_dir, [])
            if path.endswith(".go") and not path.endswith("_test.go")
        ]
    return []


def _resolve_markdown(spec: str, source: str, files: _Files) -> list[str]:
    target = spec.lstrip("/") if spec.startswith("/") else _join(_dir(source), spec)
    return [target] if target in files.paths else []


_RESOLVERS = {
    "python": _resolve_python,
    "typescript": _resolve_js,
    "javascript": _resolve_js,
    "cpp": _resolve_cpp,
    "rust": _resolve_rust,
    "go": _resolve_go,
    "markdown": _resolve_markdown,
}


def build_graph(index: dict) -> dict:
    """Resolve stored import specs into ``deps`` and ``dependents`` edge maps."""
    records = index.get("files", {})
    files = _Files(list(records), index.get("go_modules") or {})
    deps: dict[str, list[str]] = {}
    dependents: dict[str, set[str]] = {}
    for path in sorted(records):
        resolver = _RESOLVERS.get(language_for(path) or "")
        if resolver is None:
            continue
        targets: set[str] = set()
        for spec in records[path].get("imports", []):
            targets.update(resolver(spec, path, files))
        targets.discard(path)
        if targets:
            deps[path] = sorted(targets)
            for target in targets:
                dependents.setdefault(target, set()).add(path)
    return {
        "deps": deps,
        "dependents": {path: sorted(sources) for path, sources in sorted(dependents.items())},
    }
