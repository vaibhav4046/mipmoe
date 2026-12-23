"""Temporal fact store with source URLs, supersession, TTL expiry, and cold archival.

Uses SQLite on disk with minimal RAM footprint (<5 MB). Expired or superseded facts
move to the cold archive (``archived = 1``) instead of being lost, enabling cold recall.
"""
from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS temporal_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    source_url TEXT NOT NULL,
    ingested_at REAL NOT NULL,
    ttl_s REAL NOT NULL,
    archived INTEGER NOT NULL DEFAULT 0,
    superseded_by INTEGER
);
CREATE INDEX IF NOT EXISTS idx_tf_key_arch ON temporal_facts(key, archived);
"""
_TERM_RE = re.compile(r"[a-z0-9_]{2,}")


class TemporalFactStore:
    """SQLite-backed temporal fact memory with hot/cold archival."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.db_path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def upsert(
        self,
        key: str,
        value: str,
        *,
        source_url: str,
        ttl_s: float = 86400.0,
        now: float | None = None,
    ) -> int:
        """Insert a verified fact and archive any prior active fact for the same key."""
        ts = float(time.time() if now is None else now)
        cur = self.db.execute(
            "INSERT INTO temporal_facts(key, value, source_url, ingested_at, ttl_s, archived) VALUES (?, ?, ?, ?, ?, 0)",
            (str(key), str(value), str(source_url), ts, float(ttl_s)),
        )
        new_id = int(cur.lastrowid)
        self.db.execute(
            "UPDATE temporal_facts SET archived = 1, superseded_by = ? WHERE key = ? AND id != ? AND archived = 0",
            (new_id, str(key), new_id),
        )
        self.db.commit()
        return new_id

    def evict_stale(self, now: float | None = None) -> int:
        """Move expired active facts to cold archive (never deletes rows)."""
        ts = float(time.time() if now is None else now)
        cur = self.db.execute(
            "UPDATE temporal_facts SET archived = 1 WHERE archived = 0 AND (ingested_at + ttl_s) < ?",
            (ts,),
        )
        self.db.commit()
        return int(cur.rowcount)

    def query(
        self,
        terms: str,
        *,
        include_archived: bool = False,
        now: float | None = None,
        limit: int = 10,
    ) -> list[dict]:
        """Search hot active facts, or include cold-archived facts when ``include_archived=True``."""
        ts = float(time.time() if now is None else now)
        qterms = set(_TERM_RE.findall(terms.lower()))
        if not qterms:
            return []
        if include_archived:
            rows = self.db.execute("SELECT * FROM temporal_facts ORDER BY ingested_at DESC, id DESC").fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM temporal_facts WHERE archived = 0 AND (ingested_at + ttl_s) >= ? ORDER BY ingested_at DESC, id DESC",
                (ts,),
            ).fetchall()
        scored: list[tuple[int, int, dict]] = []
        for row in rows:
            hay = set(_TERM_RE.findall(f"{row['key']} {row['value']}".lower()))
            hits = len(qterms & hay)
            if hits > 0:
                scored.append((hits, int(row["id"]), {
                    "id": int(row["id"]),
                    "key": row["key"],
                    "value": row["value"],
                    "source_url": row["source_url"],
                    "ingested_at": float(row["ingested_at"]),
                    "ttl_s": float(row["ttl_s"]),
                    "archived": bool(row["archived"]),
                    "superseded_by": row["superseded_by"],
                }))
        scored.sort(key=lambda item: (-item[0], -item[1]))
        return [item[2] for item in scored[:max(0, limit)]]
