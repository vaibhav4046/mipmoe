"""Incremental dual-level symbol and dependency graph (LightRAG-style).

Tracks per-file ``(mtime_ns, size, sha256)`` so unchanged files are skipped with zero parsing.
Reuses ``symbols.extract_symbols`` and ``graph.extract_import_specs``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Sequence
from pathlib import Path

from .graph import build_graph, extract_import_specs
from .symbols import SOURCE_EXTENSIONS, extract_symbols, language_for

IGNORED_DIRS = frozenset({
    ".git", ".hg", ".svn", ".apex", ".apex_work", ".mipmoe_work", "__pycache__",
    ".pytest_cache", ".ruff_cache", ".mypy_cache", "node_modules", ".venv", "venv",
    "dist", "build", "target", ".next", "tools",
})
_EXT_SET = frozenset(SOURCE_EXTENSIONS)
_TERM_RE = re.compile(r"[a-z0-9_]{2,}")
SUMMARY_MAX_CHARS = 240  # ~60 tokens


def _make_summary_card(rel_path: str, language: str | None, line_count: int, symbols: list[dict], imports: list[str]) -> str:
    sym_names = ", ".join(s["name"] for s in symbols[:8])
    imp_names = ", ".join(imports[:4])
    parts = [f"{rel_path} ({language or 'text'}, {line_count}L)"]
    if sym_names:
        parts.append(f"syms: {sym_names}")
    if imp_names:
        parts.append(f"imps: {imp_names}")
    card = " | ".join(parts)
    return card[:SUMMARY_MAX_CHARS]


class IncrementalGraph:
    """Persistent mtime/size/SHA-256 keyed code graph with dual-level lookup."""

    def __init__(self, root: str | Path, index_path: str | Path | None = None) -> None:
        self.root = Path(root).resolve()
        self.index_path = Path(index_path) if index_path is not None else None
        self.files: dict[str, dict] = {}
        self.edges: dict[str, list[str]] = {}
        self.reverse_edges: dict[str, list[str]] = {}
        if self.index_path is not None and self.index_path.is_file():
            self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(data, dict) and isinstance(data.get("files"), dict):
            self.files = data["files"]
            self._rebuild_edges()

    def _save(self) -> None:
        if self.index_path is None:
            return
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "files": self.files}
        self.index_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _iter_source_files(self) -> list[str]:
        found: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            base = Path(dirpath)
            for fname in filenames:
                if Path(fname).suffix.lower() not in _EXT_SET:
                    continue
                found.append((base / fname).relative_to(self.root).as_posix())
        return sorted(found)

    def _rebuild_edges(self) -> None:
        index = {"files": {path: {"imports": rec.get("import_specs", [])} for path, rec in self.files.items()}}
        raw_graph = build_graph(index) if self.files else {"deps": {}, "dependents": {}}
        self.edges = {k: sorted(v) for k, v in raw_graph.get("deps", {}).items()}
        self.reverse_edges = {k: sorted(v) for k, v in raw_graph.get("dependents", {}).items()}

    def _index_file(self, rel_path: str, stat_res: os.stat_result) -> bool:
        """Re-parse a file if its SHA-256 changed. Returns True if re-parsed."""
        full = self.root / rel_path
        raw = full.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        prev = self.files.get(rel_path)
        if prev is not None and prev.get("sha256") == digest:
            prev["mtime_ns"] = stat_res.st_mtime_ns
            prev["size"] = stat_res.st_size
            return False
        text = raw.decode("utf-8", errors="replace")
        lang = language_for(rel_path)
        syms = [s.to_dict() for s in extract_symbols(rel_path, text)]
        imports = extract_import_specs(rel_path, text)
        line_count = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
        self.files[rel_path] = {
            "mtime_ns": stat_res.st_mtime_ns,
            "size": stat_res.st_size,
            "sha256": digest,
            "language": lang,
            "line_count": line_count,
            "symbols": syms,
            "import_specs": imports,
            "summary_card": _make_summary_card(rel_path, lang, line_count, syms, imports),
        }
        return True

    def update(self, rel_paths: Sequence[str] | None = None) -> dict:
        """Incrementally update all source files or only the specified relative paths."""
        started = time.perf_counter()
        reindexed = 0
        skipped = 0
        removed = 0
        dirty_edges = False

        if rel_paths is None:
            current = self._iter_source_files()
            current_set = set(current)
            for stale in [p for p in self.files if p not in current_set]:
                del self.files[stale]
                removed += 1
                dirty_edges = True
            targets = current
        else:
            targets = [str(p).replace("\\", "/").lstrip("./") for p in rel_paths]

        for rel in targets:
            full = self.root / rel
            if not full.is_file():
                if rel in self.files:
                    del self.files[rel]
                    removed += 1
                    dirty_edges = True
                continue
            stat_res = full.stat()
            prev = self.files.get(rel)
            if prev is not None and prev.get("mtime_ns") == stat_res.st_mtime_ns and prev.get("size") == stat_res.st_size:
                skipped += 1
                continue
            if self._index_file(rel, stat_res):
                reindexed += 1
                dirty_edges = True
            else:
                skipped += 1

        if dirty_edges:
            self._rebuild_edges()
        if (reindexed > 0 or removed > 0) and self.index_path is not None:
            self._save()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {"reindexed": reindexed, "skipped": skipped, "removed": removed, "elapsed_ms": round(elapsed_ms, 3)}

    def find_symbol(self, name: str, limit: int = 10) -> list[dict]:
        target = name.lower()
        exact: list[dict] = []
        partial: list[dict] = []
        for path, rec in sorted(self.files.items()):
            for sym in rec.get("symbols", []):
                sym_name = sym["name"].lower()
                if sym_name == target:
                    exact.append(sym)
                elif target in sym_name:
                    partial.append(sym)
        return (exact + partial)[:max(0, limit)]

    def query(self, terms: str | Sequence[str], limit: int = 10) -> list[dict]:
        """Dual-level lookup returning summary cards, matching symbols, and graph neighbors."""
        raw_text = terms if isinstance(terms, str) else " ".join(terms)
        qterms = set(_TERM_RE.findall(raw_text.lower()))
        if not qterms:
            return []
        ranked: list[tuple[float, str, list[dict]]] = []
        for path, rec in self.files.items():
            path_terms = set(_TERM_RE.findall(path.lower()))
            card_terms = set(_TERM_RE.findall(rec.get("summary_card", "").lower()))
            matched_syms = [s for s in rec.get("symbols", []) if qterms & set(_TERM_RE.findall(s["name"].lower()))]
            score = 3.0 * len(qterms & path_terms) + 2.5 * len(matched_syms) + 1.0 * len(qterms & card_terms)
            if score > 0.0:
                ranked.append((-score, path, matched_syms[:5]))
        out: list[dict] = []
        for neg_score, path, matched_syms in sorted(ranked)[:max(0, limit)]:
            rec = self.files[path]
            neighbors = sorted(set(self.edges.get(path, [])) | set(self.reverse_edges.get(path, [])))[:8]
            out.append({
                "path": path,
                "score": round(-neg_score, 3),
                "summary_card": rec.get("summary_card", ""),
                "matched_symbols": matched_syms,
                "neighbors": neighbors,
            })
        return out
