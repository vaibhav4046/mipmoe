"""On-device personal vault: SQLite + in-memory BM25, symbol index, optional vectors.

Nothing here opens a socket. Hybrid search fuses three ranked lists with
reciprocal rank fusion: BM25 over chunks, symbol-name matches (code), and
cosine over embeddings when an ``Embedder`` was supplied at ingest time.
"""
from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import struct
from collections import Counter
from pathlib import Path

from .embedder import Embedder, cosine
from .text import (
    code_chunks,
    content_words,
    doc_chunks,
    extract_facts,
    fact_id,
    read_text,
    tokens,
)

K1, B, RRF_K = 1.5, 0.75, 60
SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY, path TEXT UNIQUE, sha256 TEXT, kind TEXT);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc_id INTEGER, ord INTEGER, text TEXT,
  start_line INTEGER, end_line INTEGER, symbol TEXT, vec BLOB);
CREATE TABLE IF NOT EXISTS symbols(id INTEGER PRIMARY KEY, doc_id INTEGER, name TEXT, kind TEXT,
  start_line INTEGER, end_line INTEGER);
CREATE TABLE IF NOT EXISTS facts(id TEXT, doc_id INTEGER, text TEXT, line INTEGER, PRIMARY KEY(id, doc_id));
CREATE INDEX IF NOT EXISTS sym_name ON symbols(name);
"""


def default_dir() -> Path:
    override = os.environ.get("MIPMOE_VAULT_DIR")
    if override:
        return Path(override)
    return Path(os.environ.get("MIPMOE_WORK_DIR", ".mipmoe_work")) / "vault"


def _pack(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def _unpack(blob: bytes) -> list[float]:
    return list(struct.unpack(f"{len(blob) // 4}f", blob))


class Vault:
    def __init__(self, root: str | Path | None = None, embedder: Embedder | None = None) -> None:
        self.root = Path(root) if root else default_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "vault.db")
        self.db.executescript(SCHEMA)
        self.embedder = embedder
        self._bm25: tuple[list[int], list[Counter], list[int], dict[str, int]] | None = None

    def close(self) -> None:
        self.db.close()

    # --- ingest ---------------------------------------------------------

    def ingest_path(self, target: str | Path) -> dict:
        target = Path(target)
        files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file()
                                                         and not any(s.startswith(".") for s in p.parts[len(target.parts):]))
        done = skipped = 0
        for path in files:
            if self.ingest_file(path):
                done += 1
            else:
                skipped += 1
        return {"ingested": done, "skipped": skipped}

    def ingest_file(self, path: Path) -> bool:
        loaded = read_text(path)
        if loaded is None:
            return False
        kind, text = loaded
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        row = self.db.execute("SELECT id, sha256 FROM docs WHERE path=?", (str(path),)).fetchone()
        if row and row[1] == digest:
            return True
        if row:
            self._drop(row[0])
        doc_id = self.db.execute("INSERT INTO docs(path, sha256, kind) VALUES(?,?,?)",
                                 (str(path), digest, kind)).lastrowid
        if kind == "code":
            chunks, symbols = code_chunks(str(path), text)
            for s in symbols:
                self.db.execute("INSERT INTO symbols(doc_id,name,kind,start_line,end_line) VALUES(?,?,?,?,?)",
                                (doc_id, s.name, s.kind, s.start_line, s.end_line))
                self._fact(doc_id, f"{s.kind} {s.name} is defined in {path.name} at line {s.start_line}",
                           s.start_line)
        else:
            chunks = [(c, s, e, "") for c, s, e in doc_chunks(text)]
            for fact, line in extract_facts(text):
                self._fact(doc_id, fact, line)
        vectors = self.embedder.embed([c[0] for c in chunks]) if self.embedder and chunks else []
        for order, (body, start, end, symbol) in enumerate(chunks):
            blob = _pack(vectors[order]) if vectors else None
            self.db.execute(
                "INSERT INTO chunks(doc_id,ord,text,start_line,end_line,symbol,vec) VALUES(?,?,?,?,?,?,?)",
                (doc_id, order, body, start, end, symbol, blob))
        self.db.commit()
        self._bm25 = None
        return True

    def _fact(self, doc_id: int, text: str, line: int) -> None:
        self.db.execute("INSERT OR IGNORE INTO facts(id,doc_id,text,line) VALUES(?,?,?,?)",
                        (fact_id(text), doc_id, text, line))

    def _drop(self, doc_id: int) -> None:
        for table in ("chunks", "symbols", "facts"):
            self.db.execute(f"DELETE FROM {table} WHERE doc_id=?", (doc_id,))
        self.db.execute("DELETE FROM docs WHERE id=?", (doc_id,))

    # --- facts ----------------------------------------------------------

    def get_fact(self, ident: str) -> dict | None:
        row = self.db.execute(
            "SELECT f.id, f.text, f.line, d.path FROM facts f JOIN docs d ON d.id=f.doc_id WHERE f.id=? LIMIT 1",
            (ident,)).fetchone()
        return {"id": row[0], "text": row[1], "line": row[2], "path": row[3]} if row else None

    def facts(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT f.id, f.text, f.line, d.path FROM facts f JOIN docs d ON d.id=f.doc_id ORDER BY d.path, f.line")
        return [{"id": r[0], "text": r[1], "line": r[2], "path": r[3]} for r in rows]

    # --- search ---------------------------------------------------------

    def _index(self):
        if self._bm25 is None:
            rows = self.db.execute("SELECT id, text FROM chunks ORDER BY id").fetchall()
            ids = [r[0] for r in rows]
            counts = [Counter(tokens(r[1])) for r in rows]
            lengths = [sum(c.values()) for c in counts]
            df: Counter = Counter()
            for c in counts:
                df.update(c.keys())
            self._bm25 = (ids, counts, lengths, dict(df))
        return self._bm25

    def _bm25_rank(self, query: str) -> list[int]:
        ids, counts, lengths, df = self._index()
        if not ids:
            return []
        avg = sum(lengths) / len(lengths) or 1.0
        terms = [t for t in tokens(query) if t not in {"the", "a", "of"}]
        scored = []
        for i, c in enumerate(counts):
            score = 0.0
            for t in terms:
                if t in c:
                    idf = math.log(1 + (len(ids) - df[t] + 0.5) / (df[t] + 0.5))
                    score += idf * c[t] * (K1 + 1) / (c[t] + K1 * (1 - B + B * lengths[i] / avg))
            if score > 0:
                scored.append((score, ids[i]))
        return [cid for _, cid in sorted(scored, reverse=True)]

    def _symbol_rank(self, query: str) -> list[int]:
        words = content_words(query)
        found: list[int] = []
        for word in words:
            rows = self.db.execute(
                "SELECT c.id FROM symbols s JOIN chunks c ON c.doc_id=s.doc_id AND c.symbol=s.name "
                "WHERE lower(s.name) LIKE ? ORDER BY length(s.name)", (f"%{word}%",)).fetchall()
            found.extend(r[0] for r in rows)
        return list(dict.fromkeys(found))

    def _vector_rank(self, query: str) -> list[int]:
        if not self.embedder:
            return []
        qv = self.embedder.embed([query])[0]
        rows = self.db.execute("SELECT id, vec FROM chunks WHERE vec IS NOT NULL").fetchall()
        scored = sorted(((cosine(qv, _unpack(b)), i) for i, b in rows), reverse=True)
        return [i for s, i in scored if s > 0]

    def search(self, query: str, k: int = 5) -> list[dict]:
        lists = [self._bm25_rank(query), self._symbol_rank(query), self._vector_rank(query)]
        fused: Counter = Counter()
        for ranked in lists:
            for rank, cid in enumerate(ranked):
                fused[cid] += 1.0 / (RRF_K + rank + 1)
        out = []
        for cid, score in fused.most_common(k):
            r = self.db.execute(
                "SELECT c.text, c.start_line, c.end_line, c.symbol, d.path FROM chunks c "
                "JOIN docs d ON d.id=c.doc_id WHERE c.id=?", (cid,)).fetchone()
            out.append({"score": round(score, 5), "path": r[4], "start_line": r[1], "end_line": r[2],
                        "symbol": r[3], "text": r[0],
                        "legs": [n for n, lst in zip(("bm25", "symbol", "vector"), lists, strict=True) if cid in lst]})
        return out

    def stats(self) -> dict:
        count = lambda t: self.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        return {"docs": count("docs"), "chunks": count("chunks"), "symbols": count("symbols"),
                "facts": count("facts"), "vectors": self.db.execute(
                    "SELECT COUNT(*) FROM chunks WHERE vec IS NOT NULL").fetchone()[0]}


__all__ = ["Vault", "default_dir"]
