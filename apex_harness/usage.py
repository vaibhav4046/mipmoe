"""How much the local model read and wrote, for each day. Numbers only: no text, no file names, no chat titles."""
from __future__ import annotations

import json
import os
import threading
from datetime import date, timedelta
from pathlib import Path

from . import auth

FIELDS = ("replies", "read", "reused", "written", "read_s", "write_s")
KEEP_DAYS = 400
_lock = threading.Lock()


def _path() -> Path:
    return auth.folder().parent / "usage.json"


def _load() -> dict[str, dict]:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}      # a count that is lost must not stop a chat
    return {day: row for day, row in data.items() if isinstance(row, dict)} if isinstance(data, dict) else {}


def add(timings: dict) -> None:
    """One reply, from the engine's own timings."""
    now = {"replies": 1, "read": timings.get("prompt_n") or 0, "reused": timings.get("cache_n") or 0, "written": timings.get("predicted_n") or 0,
           "read_s": (timings.get("prompt_ms") or 0) / 1000, "write_s": (timings.get("predicted_ms") or 0) / 1000}
    with _lock:
        days = _load()
        today = date.today()
        old = days.get(today.isoformat(), {})
        days[today.isoformat()] = {f: round((old.get(f) or 0) + now[f], 3) for f in FIELDS}
        oldest = (today - timedelta(days=KEEP_DAYS)).isoformat()
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_text(json.dumps({d: row for d, row in sorted(days.items()) if d >= oldest}), encoding="utf-8")
        os.replace(part, path)


def _sum(rows: list[dict]) -> dict:
    out = {f: sum(row.get(f) or 0 for row in rows) for f in FIELDS}
    return {**out, "tok_s": round(out["written"] / out["write_s"], 1) if out["write_s"] else None}


def report(days: int = 30) -> dict:
    kept, today = _load(), date.today()
    recent = [(today - timedelta(days=n)).isoformat() for n in reversed(range(days))]
    return {"today": _sum([kept.get(today.isoformat(), {})]), "recent": _sum([kept.get(d, {}) for d in recent]), "all": _sum(list(kept.values())),
            "days": [{"day": d, **_sum([kept.get(d, {})])} for d in recent]}
