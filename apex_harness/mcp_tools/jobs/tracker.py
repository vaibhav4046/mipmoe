"""SQLite job tracker, CV store and human-approval records."""
from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

STATUSES = ("new", "matched", "drafted", "approved", "submitted_dry_run", "rejected")
SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY, company TEXT, title TEXT, url TEXT,
  jd_sha256 TEXT, jd_text TEXT, score REAL, status TEXT, created TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS cvs(id INTEGER PRIMARY KEY, job_id INTEGER, sha256 TEXT, tex TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS approvals(id INTEGER PRIMARY KEY, job_id INTEGER, action TEXT, cv_sha256 TEXT,
  approved_by TEXT, created TEXT, consumed INTEGER DEFAULT 0);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Tracker:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def add_job(self, company: str, title: str, jd_text: str, url: str = "") -> int:
        now = _now()
        digest = hashlib.sha256(jd_text.encode("utf-8")).hexdigest()
        cur = self.db.execute(
            "INSERT INTO jobs(company,title,url,jd_sha256,jd_text,status,created,updated) VALUES(?,?,?,?,?,?,?,?)",
            (company, title, url, digest, jd_text, "new", now, now))
        self.db.commit()
        return int(cur.lastrowid)

    def get_job(self, job_id: int) -> dict | None:
        cur = self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,))
        row = cur.fetchone()
        return dict(zip([d[0] for d in cur.description], row, strict=True)) if row else None

    def list_jobs(self, status: str | None = None) -> list[dict]:
        sql, args = "SELECT id,company,title,score,status FROM jobs", ()
        if status:
            sql, args = sql + " WHERE status=?", (status,)
        return [dict(zip(("id", "company", "title", "score", "status"), r, strict=True))
                for r in self.db.execute(sql + " ORDER BY id", args)]

    def set_score(self, job_id: int, score: float) -> None:
        self.db.execute("UPDATE jobs SET score=?, status=CASE WHEN status='new' THEN 'matched' ELSE status END,"
                        " updated=? WHERE id=?", (score, _now(), job_id))
        self.db.commit()

    def set_status(self, job_id: int, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"unknown status: {status}")
        self.db.execute("UPDATE jobs SET status=?, updated=? WHERE id=?", (status, _now(), job_id))
        self.db.commit()

    def save_cv(self, job_id: int, tex: str) -> str:
        digest = hashlib.sha256(tex.encode("utf-8")).hexdigest()
        self.db.execute("INSERT INTO cvs(job_id,sha256,tex,created) VALUES(?,?,?,?)", (job_id, digest, tex, _now()))
        self.set_status(job_id, "drafted")
        return digest

    def latest_cv(self, job_id: int) -> dict | None:
        row = self.db.execute("SELECT sha256, tex FROM cvs WHERE job_id=? ORDER BY id DESC LIMIT 1",
                              (job_id,)).fetchone()
        return {"sha256": row[0], "tex": row[1]} if row else None

    # approvals -----------------------------------------------------------

    def record_approval(self, job_id: int, action: str, cv_sha256: str, approved_by: str) -> int:
        if not approved_by.strip():
            raise ValueError("an approval needs the approving human's name")
        cur = self.db.execute(
            "INSERT INTO approvals(job_id,action,cv_sha256,approved_by,created) VALUES(?,?,?,?,?)",
            (job_id, action, cv_sha256, approved_by.strip(), _now()))
        self.db.commit()
        return int(cur.lastrowid)

    def find_approval(self, job_id: int, action: str, cv_sha256: str) -> int | None:
        row = self.db.execute(
            "SELECT id FROM approvals WHERE job_id=? AND action=? AND cv_sha256=? AND consumed=0 "
            "ORDER BY id DESC LIMIT 1", (job_id, action, cv_sha256)).fetchone()
        return int(row[0]) if row else None

    def consume_approval(self, approval_id: int) -> bool:
        """Atomically spend an approval; False if it was already spent."""
        cur = self.db.execute("UPDATE approvals SET consumed=1 WHERE id=? AND consumed=0", (approval_id,))
        self.db.commit()
        return cur.rowcount == 1
