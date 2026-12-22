"""Repository symbol index, dependency graph and budgeted context planning.

The index lives in ``<repo>/.mipmoe/context_index.json``. Each file record
carries the sha256 of its content, so a rebuild re-parses only files whose
bytes changed; an unchanged repository is hashed but never re-parsed.

``plan_context`` is the single planning entry point with two modes:

  virtual-1m  retrieval-first. Symbols are ranked against the query (name and
              path matches first, body mentions below them), each hit pulls
              in its direct dependencies and dependents at a discount,
              and the result is packed into a hot window of 32K..128K tokens.
  raw-1m      the whole corpus is sent. The pager only reports the token count
              and whether the backend's configured context can hold it.

Token counts are estimates at ``BYTES_PER_TOKEN`` UTF-8 bytes per token, not
tokenizer counts. The memory ledger is always the last block of the planned
context, so appending to it never changes the bytes that precede it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path

from .graph import build_graph, extract_import_specs
from .ledger import default_ledger_path, parse_ledger
from .symbols import SOURCE_EXTENSIONS, extract_symbols

INDEX_VERSION = 2
INDEX_DIR = ".mipmoe"
INDEX_FILE = "context_index.json"
BYTES_PER_TOKEN = 4
DEFAULT_BUDGET_TOKENS = 8192
HOT_WINDOW_MIN_TOKENS = 32768
HOT_WINDOW_MAX_TOKENS = 131072
MAX_BUDGET_TOKENS = HOT_WINDOW_MAX_TOKENS
MODES = ("virtual-1m", "raw-1m")
MAX_SOURCE_BYTES = 4 * 1024 * 1024
LEDGER_MAX_BYTES = 16 * 1024
DEPENDENCY_WEIGHT = 0.5
DEPENDENT_WEIGHT = 0.35
CONTENT_TERM_SCORE = 10
TOKEN_ESTIMATE = f"utf-8 bytes / {BYTES_PER_TOKEN} (estimate, not a tokenizer count)"
SKIP_DIRS = {
    ".git", ".hg", ".svn", ".mipmoe", "__pycache__", "node_modules", ".venv",
    "venv", "env", "build", "dist", "target", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".tox", ".next", "coverage", "eval_outputs",
}
STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do", "does", "for", "from", "how", "in", "is", "it", "of", "on", "or", "should", "that", "the", "this", "to", "was", "were", "what", "when", "where", "which", "who", "why", "will", "with"]
)
_GO_MODULE = re.compile(r"^\s*module\s+(\S+)", re.MULTILINE)


def default_index_path(root: str | Path = ".") -> Path:
    return Path(root) / INDEX_DIR / INDEX_FILE


def _tokens(byte_count: int) -> int:
    return -(-int(byte_count) // BYTES_PER_TOKEN)


def index_repository(
    root: str | Path,
    index_path: str | Path | None = None,
    force: bool = False,
) -> dict:
    """Index source files under root, re-parsing only files whose hash changed.

    The returned dict also has ``stats`` (``parsed`` / ``reused`` file counts
    for this call); stats are not written to disk.
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    index_path = Path(index_path) if index_path is not None else default_index_path(root)

    previous: dict = {}
    if not force and index_path.is_file():
        try:
            loaded = json.loads(index_path.read_text(encoding="utf-8"))
            if loaded.get("version") == INDEX_VERSION:
                previous = loaded.get("files", {})
        except (OSError, ValueError, AttributeError):
            previous = {}

    files: dict[str, dict] = {}
    parsed = reused = 0
    for path in _walk_source_files(root):
        relative = path.relative_to(root).as_posix()
        try:
            data = path.read_bytes()
            mtime = path.stat().st_mtime
        except OSError:
            continue
        digest = hashlib.sha256(data).hexdigest()
        cached = previous.get(relative)
        if cached and cached.get("sha256") == digest and "symbols" in cached:
            files[relative] = {**cached, "mtime": mtime}
            reused += 1
            continue
        text = data.decode("utf-8", errors="replace")
        files[relative] = {
            "size": len(data),
            "mtime": mtime,
            "sha256": digest,
            "symbols": [symbol.to_dict() for symbol in extract_symbols(relative, text)],
            "imports": extract_import_specs(relative, text),
        }
        parsed += 1

    index = {"version": INDEX_VERSION, "files": files, "go_modules": _go_modules(root, files)}
    index_path.parent.mkdir(parents=True, exist_ok=True)
    scratch = index_path.with_name(
        f"{index_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    scratch.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(scratch, index_path)
    return {**index, "stats": {"parsed": parsed, "reused": reused}}


def load_index(index_path: str | Path) -> dict:
    return json.loads(Path(index_path).read_text(encoding="utf-8"))


def _walk_source_files(root: Path):
    for directory, subdirs, names in os.walk(root):
        subdirs[:] = sorted(name for name in subdirs if name not in SKIP_DIRS)
        for name in sorted(names):
            path = Path(directory) / name
            if path.suffix.lower() not in SOURCE_EXTENSIONS:
                continue
            try:
                if not path.is_file() or path.stat().st_size > MAX_SOURCE_BYTES:
                    continue
            except OSError:
                continue
            yield path


def _go_modules(root: Path, files: dict[str, dict]) -> dict[str, str]:
    """Map module directory -> module path for go.mod files above indexed Go files."""
    directories: set[str] = set()
    for path in files:
        if path.endswith(".go"):
            parent = Path(path).parent
            while True:
                directories.add("" if parent == Path(".") else parent.as_posix())
                if parent == parent.parent:
                    break
                parent = parent.parent
    modules: dict[str, str] = {}
    for directory in sorted(directories):
        try:
            match = _GO_MODULE.search((root / directory / "go.mod").read_text(encoding="utf-8"))
        except OSError:
            continue
        if match:
            modules[directory] = match.group(1)
    return modules


def _query_terms(query: str) -> list[str]:
    return [term for term in re.split(r"[^0-9A-Za-z_]+", query.lower()) if term]


def _content_terms(query: str) -> list[str]:
    """Query terms without stopwords, unless that would leave nothing."""
    terms = _query_terms(query)
    kept = [term for term in terms if term not in STOPWORDS and len(term) > 1]
    return kept or terms


def _name_score(name: str, path: str, terms: list[str]) -> int:
    lowered_name = name.lower()
    lowered_path = path.lower()
    score = 0
    for term in terms:
        if lowered_name == term:
            score += 100
        elif lowered_name.startswith(term):
            score += 80
        elif term in lowered_name:
            score += 60
        elif term in lowered_path:
            score += 40
    return score


def _recency_bonus(mtimes: list[float], mtime: float) -> int:
    low, high = min(mtimes), max(mtimes)
    if high <= low:
        return 0
    return int(round(5 * (mtime - low) / (high - low)))


def _rank_order(entry: dict) -> tuple:
    return (-entry["score"], entry["path"], entry["start_line"], entry["name"], entry["kind"])


def _symbol_key(path: str, symbol: dict) -> tuple:
    return (path, symbol["start_line"], symbol["name"], symbol["kind"])


def _content_scores(root: Path, index: dict, terms: list[str]) -> dict[tuple, int]:
    """Score symbols whose body mentions query terms: 10 per distinct term.

    ponytail: substring presence, read from disk per query (fine at ~4 MB per
    1M tokens). No term frequency or IDF; move to an on-disk BM25 postings
    file if ranking quality or corpus size outgrows this.
    """
    scores: dict[tuple, int] = {}
    for path, record in index.get("files", {}).items():
        try:
            text = (root / path).read_text(encoding="utf-8", errors="replace").lower()
        except OSError:
            continue
        if not any(term in text for term in terms):
            continue
        lines = text.splitlines()
        for symbol in record.get("symbols", []):
            body = "\n".join(lines[symbol["start_line"] - 1: symbol["end_line"]])
            hits = sum(1 for term in terms if term in body)
            if hits:
                scores[_symbol_key(path, symbol)] = hits * CONTENT_TERM_SCORE
    return scores


def _ranked(index: dict, terms: list[str], content: dict[tuple, int] | None = None) -> list[dict]:
    """Every symbol that matches the terms (all symbols when there are none).

    ``content`` adds body-match scores; without it only names and paths count.
    """
    files = index.get("files", {})
    mtimes = [float(record.get("mtime", 0.0)) for record in files.values()] or [0.0]
    ranked: list[dict] = []
    for path in sorted(files):
        record = files[path]
        bonus = _recency_bonus(mtimes, float(record.get("mtime", 0.0)))
        for symbol in record.get("symbols", []):
            name_score = _name_score(symbol["name"], path, terms)
            body_score = content.get(_symbol_key(path, symbol), 0) if content else 0
            if terms and name_score + body_score == 0:
                continue
            ranked.append(
                {
                    "path": path,
                    "name": symbol["name"],
                    "kind": symbol["kind"],
                    "start_line": symbol["start_line"],
                    "end_line": symbol["end_line"],
                    "bytes": symbol["bytes"],
                    "score": name_score + body_score + bonus,
                    "name_hit": name_score > 0,
                }
            )
    return ranked


def select(
    index: dict,
    query: str,
    budget_tokens: int,
    bytes_per_token: int = BYTES_PER_TOKEN,
) -> list[dict]:
    """Rank symbols by query relevance and pack them into the byte budget.

    Order is deterministic: descending score, then path, start line, name and
    kind. A symbol that would overflow the budget is skipped, not truncated.
    """
    if budget_tokens <= 0 or bytes_per_token <= 0:
        return []
    budget_bytes = int(budget_tokens) * int(bytes_per_token)
    chosen: list[dict] = []
    used = 0
    for entry in sorted(_ranked(index, _query_terms(query)), key=_rank_order):
        del entry["name_hit"]
        if used + entry["bytes"] <= budget_bytes:
            chosen.append(entry)
            used += entry["bytes"]
    return chosen


def selection_payload(index: dict, query: str, budget_tokens: int) -> dict:
    entries = select(index, query, budget_tokens)
    return {
        "query": query,
        "budget_tokens": budget_tokens,
        "budget_bytes": budget_tokens * BYTES_PER_TOKEN,
        "used_bytes": sum(entry["bytes"] for entry in entries),
        "entries": entries,
    }


def _covers(outer: dict, inner: dict) -> bool:
    return (
        outer["path"] == inner["path"]
        and outer["start_line"] <= inner["start_line"]
        and inner["end_line"] <= outer["end_line"]
    )


def select_with_graph(
    index: dict,
    query: str,
    budget_tokens: int,
    bytes_per_token: int = BYTES_PER_TOKEN,
    root: str | Path | None = None,
) -> list[dict]:
    """Graph-aware selection: query hits plus their direct neighbours.

    A hit is a symbol whose name or path matches a query term; with ``root``
    (the repository the index was built from) a symbol whose body mentions a
    term also counts, at a lower score. Each file with a query hit lends its best hit score, discounted, to every
    symbol of the files it imports (``DEPENDENCY_WEIGHT``) and of the files
    that import it (``DEPENDENT_WEIGHT``). All candidates then compete for the
    byte budget in score order, so neighbours come in only while they fit.
    Nested spans are never counted twice: a symbol inside an already chosen
    span is skipped, and a wider span replaces the ones it contains. Entries
    are returned in rank order with a ``reason``.
    """
    if budget_tokens <= 0 or bytes_per_token <= 0:
        return []
    terms = _content_terms(query)
    content = _content_scores(Path(root), index, terms) if root is not None and terms else None
    hits = _ranked(index, terms, content)
    for entry in hits:
        if not terms:
            entry["reason"] = "no query terms: whole index"
        else:
            entry["reason"] = "query hit" if entry.pop("name_hit") else "content match"
        entry.pop("name_hit", None)
    candidates = {(e["path"], e["start_line"], e["name"], e["kind"]): e for e in hits}

    if terms:
        graph = build_graph(index)
        best: dict[str, int] = {}
        for entry in hits:
            best[entry["path"]] = max(best.get(entry["path"], 0), entry["score"])
        files = index.get("files", {})
        # ponytail: a neighbour contributes all of its symbols at one score;
        # boost the ones the hit actually references if this gets noisy.
        for source in sorted(best, key=lambda path: (-best[path], path)):
            for edge, weight, label in (
                ("deps", DEPENDENCY_WEIGHT, "dependency of"),
                ("dependents", DEPENDENT_WEIGHT, "dependent of"),
            ):
                score = int(best[source] * weight)
                for neighbour in graph[edge].get(source, []):
                    for symbol in files.get(neighbour, {}).get("symbols", []):
                        key = _symbol_key(neighbour, symbol)
                        if score <= 0 or key in candidates:
                            continue
                        candidates[key] = {
                            "path": neighbour,
                            "name": symbol["name"],
                            "kind": symbol["kind"],
                            "start_line": symbol["start_line"],
                            "end_line": symbol["end_line"],
                            "bytes": symbol["bytes"],
                            "score": score,
                            "reason": f"{label} {source}",
                        }

    budget_bytes = int(budget_tokens) * int(bytes_per_token)
    chosen: dict[str, list[dict]] = {}  # per file: spans can only nest within one file
    used = 0
    for entry in sorted(candidates.values(), key=_rank_order):
        if used >= budget_bytes:
            break
        kept_here = chosen.get(entry["path"], [])
        if any(_covers(kept, entry) for kept in kept_here):
            continue
        inner = [kept for kept in kept_here if _covers(entry, kept)]
        cost = entry["bytes"] - sum(kept["bytes"] for kept in inner)
        if used + cost > budget_bytes:
            continue
        chosen[entry["path"]] = [kept for kept in kept_here if kept not in inner] + [entry]
        used += cost
    return sorted((entry for group in chosen.values() for entry in group), key=_rank_order)


def _block_header(entry: dict) -> str:
    return (
        f"### {entry['path']}:{entry['start_line']}-{entry['end_line']} "
        f"({entry['kind']} {entry['name']}, score {entry['score']})\n"
    )


def _entry_cost(entry: dict) -> int:
    return len(_block_header(entry).encode("utf-8")) + entry["bytes"] + 2


def _read_lines(root: Path, path: str) -> list[str] | None:
    try:
        return (root / path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None


def ledger_block(root: str | Path) -> tuple[str, int]:
    """The memory-ledger context block and its entry count.

    The block is always emitted, even for a missing ledger, so its position in
    the context is fixed. A ledger above ``LEDGER_MAX_BYTES`` keeps its newest
    lines and says that older ones were left out.
    """
    try:
        text = default_ledger_path(root).read_text(encoding="utf-8")
    except OSError:
        text = ""
    entries = len(parse_ledger(text))
    body = text.strip() or "(empty)"
    encoded = body.encode("utf-8")
    if len(encoded) > LEDGER_MAX_BYTES:
        tail = encoded[-LEDGER_MAX_BYTES:].decode("utf-8", errors="ignore")
        body = "(older ledger lines omitted)\n" + tail.split("\n", 1)[-1]
    return f"## Memory ledger ({INDEX_DIR}/memory_ledger.md)\n{body}\n", entries


def _fits(tokens: int, backend_ctx_tokens: int | None) -> bool | None:
    return None if backend_ctx_tokens is None else tokens <= int(backend_ctx_tokens)


def plan_context(
    root: str | Path,
    query: str = "",
    mode: str = "virtual-1m",
    hot_window_tokens: int = HOT_WINDOW_MIN_TOKENS,
    backend_ctx_tokens: int | None = None,
    budget_tokens: int | None = None,
    include_text: bool = False,
) -> dict:
    """Plan the context for one request and say what was chosen and why.

    ``hot_window_tokens`` is clamped to 32K..128K. ``budget_tokens`` optionally
    caps the source bytes selected below the hot window (useful for passage
    retrieval); headers and the ledger are counted in ``tokens_selected``, and
    in virtual-1m the lowest-ranked symbols are dropped until the total fits
    the hot window. ``fits_backend`` is None when ``backend_ctx_tokens`` (the
    backend's configured context) is not supplied. With ``include_text`` the
    result has ``context`` and ``ledger_offset`` (where the ledger block,
    always last, starts).
    """
    if mode not in MODES:
        raise ValueError(f"unknown context mode: {mode!r} (choose from {', '.join(MODES)})")
    root = Path(root)
    index = index_repository(root)
    files = index["files"]
    corpus_bytes = sum(int(record.get("size", 0)) for record in files.values())
    ledger_text, ledger_entries = ledger_block(root)
    ledger_bytes = len(ledger_text.encode("utf-8"))
    plan: dict = {
        "mode": mode,
        "query": query,
        "token_estimate": TOKEN_ESTIMATE,
        "corpus": {"files": len(files), "tokens": _tokens(corpus_bytes)},
        "layout": ["source", "ledger"],
        "ledger": {
            "path": f"{INDEX_DIR}/memory_ledger.md",
            "entries": ledger_entries,
            "tokens": _tokens(ledger_bytes),
            "position": "last",
        },
        "backend_ctx_tokens": backend_ctx_tokens,
        "index": {"path": f"{INDEX_DIR}/{INDEX_FILE}", **index["stats"]},
    }

    if mode == "raw-1m":
        selected_bytes = corpus_bytes + ledger_bytes
        plan["files"] = [
            {
                "path": path,
                "tokens": _tokens(files[path].get("size", 0)),
                "symbols": len(files[path].get("symbols", [])),
                "reasons": ["raw-1m: whole corpus"],
            }
            for path in sorted(files)
        ]
        plan["symbols"] = []
        blocks = [(path, None) for path in sorted(files)]
    else:
        requested = int(hot_window_tokens)
        hot = max(HOT_WINDOW_MIN_TOKENS, min(requested, HOT_WINDOW_MAX_TOKENS))
        source_tokens = hot - _tokens(ledger_bytes)
        if budget_tokens is not None:
            source_tokens = min(source_tokens, max(0, int(budget_tokens)))
        entries = select_with_graph(index, query, source_tokens, root=root)
        while entries and sum(map(_entry_cost, entries)) + ledger_bytes > hot * BYTES_PER_TOKEN:
            entries.pop()  # lowest rank goes first
        selected_bytes = sum(map(_entry_cost, entries)) + ledger_bytes
        entries.sort(key=lambda e: (e["path"], e["start_line"], e["name"], e["kind"]))
        by_file: dict[str, list[dict]] = {}
        for entry in entries:
            by_file.setdefault(entry["path"], []).append(entry)
        plan["hot_window_tokens"] = hot
        plan["hot_window_requested"] = requested
        plan["source_budget_tokens"] = source_tokens
        plan["files"] = [
            {
                "path": path,
                "tokens": _tokens(sum(map(_entry_cost, group))),
                "symbols": len(group),
                "reasons": sorted({entry["reason"] for entry in group}),
            }
            for path, group in by_file.items()
        ]
        plan["symbols"] = entries
        blocks = [(entry["path"], entry) for entry in entries]

    plan["tokens_selected"] = _tokens(selected_bytes)
    plan["fits_backend"] = _fits(plan["tokens_selected"], backend_ctx_tokens)

    if include_text:
        parts: list[str] = []
        cache: dict[str, list[str] | None] = {}
        for path, entry in blocks:
            if path not in cache:
                cache[path] = _read_lines(root, path)
            lines = cache[path]
            if lines is None:
                parts.append(f"### {path}\n(unreadable)\n\n")
            elif entry is None:
                parts.append(f"### {path}\n" + "\n".join(lines) + "\n\n")
            else:
                body = "\n".join(lines[entry["start_line"] - 1: entry["end_line"]])
                parts.append(_block_header(entry) + body + "\n\n")
        source_text = "".join(parts)
        plan["ledger_offset"] = len(source_text)
        plan["context"] = source_text + ledger_text
    return plan
