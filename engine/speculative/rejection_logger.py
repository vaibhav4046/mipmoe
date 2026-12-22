"""SQLite ring buffer for speculative-decoding rejection events.

Bounded by row count and byte cap. Each rejected draft token is stored with
the repo id, prefix context, drafted tokens and accepted length so the online
drafter can later adapt to the local codebase. No network calls, no weights.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "speculative_rejections.db"


class RejectionLogger:
    def __init__(self, db_path: str | Path | None = None, max_rows: int = 20_000,
                 max_bytes: int = 256 * 1024 * 1024) -> None:
        self.path = Path(db_path) if db_path else DEFAULT_DB
        self.max_rows = max_rows
        self.max_bytes = max_bytes
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connect().close()
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS rejections (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       repo_id TEXT NOT NULL,
                       prefix_tokens TEXT NOT NULL,
                       drafted_tokens TEXT NOT NULL,
                       accepted_len INTEGER NOT NULL,
                       target_token INTEGER NOT NULL,
                       ts REAL NOT NULL)"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.path))

    def log(self, repo_id: str, prefix_tokens: Iterable[int], drafted_tokens: Iterable[int],
            accepted_len: int, target_token: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO rejections (repo_id,prefix_tokens,drafted_tokens,accepted_len,target_token,ts) "
                "VALUES (?,?,?,?,?,?)",
                (repo_id, json.dumps(list(prefix_tokens)), json.dumps(list(drafted_tokens)),
                 int(accepted_len), int(target_token), time.time()),
            )
            self._trim(conn)

    def _trim(self, conn: sqlite3.Connection) -> None:
        count = conn.execute("SELECT COUNT(*) FROM rejections").fetchone()[0]
        if count > self.max_rows:
            conn.execute(
                "DELETE FROM rejections WHERE id IN "
                "(SELECT id FROM rejections ORDER BY id LIMIT ?)",
                (count - self.max_rows,),
            )
        if self.path.stat().st_size > self.max_bytes:
            conn.execute("VACUUM")

    def recent(self, limit: int = 1000, repo_id: str | None = None) -> list[dict]:
        query = "SELECT repo_id,prefix_tokens,drafted_tokens,accepted_len,target_token,ts FROM rejections"
        args: tuple = ()
        if repo_id:
            query += " WHERE repo_id = ?"
            args = (repo_id,)
        query += " ORDER BY id DESC LIMIT ?"
        with self._connect() as conn:
            rows = conn.execute(query, args + (limit,)).fetchall()
        return [
            {
                "repo_id": r[0], "prefix_tokens": json.loads(r[1]),
                "drafted_tokens": json.loads(r[2]), "accepted_len": r[3],
                "target_token": r[4], "ts": r[5],
            }
            for r in rows
        ]

    def stats(self) -> dict:
        with self._connect() as conn:
            n, avg = conn.execute(
                "SELECT COUNT(*), COALESCE(AVG(accepted_len),0) FROM rejections"
            ).fetchone()
        return {
            "rows": n,
            "mean_accepted_len": round(float(avg), 4),
            "db_bytes": self.path.stat().st_size if self.path.exists() else 0,
            "max_rows": self.max_rows,
            "max_bytes": self.max_bytes,
        }


__all__ = ["RejectionLogger", "DEFAULT_DB"]
