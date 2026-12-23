"""Tamper-evident provenance log: JSONL, one SHA-256 hash chain.

Each line holds ``prev`` (hash of the previous line) and ``hash`` (SHA-256 of
the canonical JSON of the line minus ``hash``). ``verify_chain`` detects an
edited, deleted (middle or tail), inserted or reordered line. The head anchor
``<log>.head`` records the last hash and count so tail truncation is caught;
rewriting both files defeats it, which is why this is tamper-*evident* only.

Prompt bodies are never stored: callers pass a hash and metadata. ``verbose``
is an explicit opt-in that keeps a bounded text preview.
"""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64
PREVIEW_CHARS = 2000


def body_digest(body: bytes | str) -> str:
    data = body.encode("utf-8") if isinstance(body, str) else body
    return hashlib.sha256(data).hexdigest()


def _canonical(record: dict) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _link(record: dict) -> str:
    return hashlib.sha256(_canonical({k: v for k, v in record.items() if k != "hash"})).hexdigest()


class ProvenanceLog:
    def __init__(self, path: str | Path, verbose: bool = False) -> None:
        self.path = Path(path)
        self.verbose = verbose
        self._lock = threading.Lock()

    @property
    def _anchor(self) -> Path:
        return self.path.with_name(self.path.name + ".head")

    def _tail(self) -> tuple[int, str]:
        if not self.path.is_file():
            return 0, GENESIS
        last = None
        count = 0
        with self.path.open("rb") as handle:
            for line in handle:
                if line.strip():
                    last, count = line, count + 1
        if last is None:
            return 0, GENESIS
        try:
            return count, str(json.loads(last)["hash"])
        except (ValueError, KeyError, TypeError):
            return count, GENESIS

    def append(self, event: dict, body: bytes | str | None = None) -> dict:
        """Append one record; returns it with seq, prev and hash filled in."""
        with self._lock:
            count, prev = self._tail()
            record = {
                "seq": count + 1,
                "ts": datetime.now(timezone.utc).isoformat(),
                **{k: v for k, v in event.items() if k not in ("seq", "prev", "hash", "ts")},
            }
            if body is not None:
                record["body_sha256"] = body_digest(body)
                record["body_bytes"] = len(body.encode("utf-8") if isinstance(body, str) else body)
                if self.verbose:
                    text = body.decode("utf-8", "replace") if isinstance(body, bytes) else body
                    record["body_preview"] = text[:PREVIEW_CHARS]
            record["prev"] = prev
            record["hash"] = _link(record)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("ab") as handle:
                handle.write(_canonical(record) + b"\n")
            self._anchor.write_text(
                json.dumps({"count": record["seq"], "hash": record["hash"]}), encoding="utf-8"
            )
            return record

    def verify(self) -> dict:
        return verify_chain(self.path)


def verify_chain(path: str | Path) -> dict:
    """``{"ok", "records", "error", "line"}``; ``line`` is the 1-based first bad line."""
    path = Path(path)
    if not path.is_file():
        return {"ok": False, "records": 0, "error": "log file missing", "line": None}
    prev, seq = GENESIS, 0
    with path.open("rb") as handle:
        for number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
                claimed = record["hash"]
            except (ValueError, KeyError, TypeError):
                return {"ok": False, "records": seq, "error": "unparseable line", "line": number}
            if record.get("prev") != prev:
                return {"ok": False, "records": seq, "error": "chain broken (deleted, inserted or reordered)", "line": number}
            if _link(record) != claimed:
                return {"ok": False, "records": seq, "error": "line content edited", "line": number}
            seq += 1
            if record.get("seq") != seq:
                return {"ok": False, "records": seq, "error": "sequence number mismatch", "line": number}
            prev = claimed
    anchor = path.with_name(path.name + ".head")
    if anchor.is_file():
        try:
            head = json.loads(anchor.read_text(encoding="utf-8"))
            if head.get("count") != seq or head.get("hash") != prev:
                return {"ok": False, "records": seq, "error": "tail truncated or head anchor mismatch", "line": seq + 1}
        except ValueError:
            return {"ok": False, "records": seq, "error": "head anchor unreadable", "line": None}
    return {"ok": True, "records": seq, "error": None, "line": None}
