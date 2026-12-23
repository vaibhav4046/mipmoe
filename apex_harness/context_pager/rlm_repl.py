"""Read-only RLM-style context virtualizer.

Keeps large repositories outside the model's KV window and exposes bounded,
read-only slices plus batched worker summarization. Contains zero dynamic code
execution and zero file-write operations.
"""
from __future__ import annotations

import fnmatch
import re
from collections.abc import Callable, Sequence
from pathlib import Path

from apex_harness.agent.paths import resolve_inside

from .incremental_graph import IncrementalGraph

CHARS_PER_TOKEN = 4
DEFAULT_MAX_ACTIVE_TOKENS = 24_000


class RLMContextPager:
    """Strictly read-only indexed context pager for large repositories."""

    def __init__(
        self,
        root: str | Path,
        *,
        graph: IncrementalGraph | None = None,
        max_active_tokens: int = DEFAULT_MAX_ACTIVE_TOKENS,
    ) -> None:
        self.root = Path(root).resolve()
        self.graph = graph or IncrementalGraph(self.root)
        self.max_active_tokens = max(256, int(max_active_tokens))
        if not self.graph.files:
            self.graph.update()

    def manifest(self, max_entries: int = 60) -> dict:
        """Compact overview of the indexed corpus kept outside active KV."""
        total_bytes = sum(int(r.get("size", 0)) for r in self.graph.files.values())
        entries = [
            {
                "path": path,
                "lines": rec.get("line_count", 0),
                "summary_card": rec.get("summary_card", ""),
            }
            for path, rec in sorted(self.graph.files.items())[:max(0, max_entries)]
        ]
        return {
            "total_files": len(self.graph.files),
            "total_bytes": total_bytes,
            "approx_total_tokens": total_bytes // CHARS_PER_TOKEN,
            "shown": len(entries),
            "files": entries,
        }

    def peek(self, rel_path: str, start_line: int = 1, end_line: int = 80, max_chars: int = 8000) -> dict:
        """Read a bounded line slice strictly inside ``self.root``."""
        target = resolve_inside(self.root, rel_path, protect=False)
        if not target.is_file():
            raise FileNotFoundError(f"file not found: {rel_path}")
        start = max(1, int(start_line))
        end = max(start, int(end_line))
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        sliced = lines[start - 1:end]
        numbered = "\n".join(f"{start + i}: {line}" for i, line in enumerate(sliced))
        truncated = len(numbered) > max_chars
        return {
            "path": target.relative_to(self.root).as_posix(),
            "start_line": start,
            "end_line": min(end, len(lines)),
            "total_lines": len(lines),
            "truncated": truncated,
            "text": numbered[:max_chars],
        }

    def grep_regex(
        self,
        pattern: str,
        path_glob: str | None = None,
        max_matches: int = 30,
        context_lines: int = 1,
    ) -> list[dict]:
        """Search indexed files by regular expression with bounded results."""
        regex = re.compile(pattern)
        matches: list[dict] = []
        ctx = max(0, min(5, int(context_lines)))
        for rel_path in sorted(self.graph.files):
            if path_glob and not fnmatch.fnmatch(rel_path, path_glob):
                continue
            target = resolve_inside(self.root, rel_path, protect=False)
            if not target.is_file():
                continue
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            for idx, line in enumerate(lines):
                if regex.search(line):
                    lo = max(0, idx - ctx)
                    hi = min(len(lines), idx + ctx + 1)
                    matches.append({
                        "path": rel_path,
                        "line": idx + 1,
                        "snippet": "\n".join(f"{j + 1}: {lines[j]}" for j in range(lo, hi))[:600],
                    })
                    if len(matches) >= max_matches:
                        return matches
        return matches

    def symbol_def(self, name: str, max_results: int = 10, max_chars: int = 4000) -> list[dict]:
        """Return exact symbol definitions from the incremental graph."""
        out: list[dict] = []
        for sym in self.graph.find_symbol(name, limit=max_results):
            snippet = self.peek(sym["path"], sym["start_line"], sym["end_line"], max_chars=max_chars)
            out.append({
                "path": sym["path"],
                "name": sym["name"],
                "kind": sym["kind"],
                "start_line": sym["start_line"],
                "end_line": sym["end_line"],
                "text": snippet["text"],
            })
        return out

    def call_worker_batch(
        self,
        slices: Sequence[dict],
        worker_fn: Callable[[str, str, str], str],
        *,
        max_summary_lines: int = 15,
    ) -> dict:
        """Dispatch read-only slices to a worker callback and pack bounded summaries within budget.

        Each slice dict uses ``{"slice_id": str, "text": str, "question": str}`` (or ``path``/``start_line``/``end_line``).
        """
        max_chars = self.max_active_tokens * CHARS_PER_TOKEN
        summaries: list[dict] = []
        parts: list[str] = []
        used_chars = 0
        truncated = False

        for idx, item in enumerate(slices):
            slice_id = str(item.get("slice_id") or f"slice-{idx + 1}")
            question = str(item.get("question") or "")
            if "text" in item:
                text = str(item["text"])
            elif "path" in item:
                text = self.peek(str(item["path"]), int(item.get("start_line", 1)), int(item.get("end_line", 80)))["text"]
            else:
                text = ""
            raw_reply = str(worker_fn(slice_id, text, question))
            kept_lines = raw_reply.splitlines()[:max(1, max_summary_lines)]
            summary = "\n".join(kept_lines)
            block = f"[{slice_id}]\n{summary}"
            if used_chars + len(block) + 2 > max_chars:
                remaining = max_chars - used_chars
                if remaining > 32:
                    parts.append(block[:remaining])
                    used_chars += remaining
                truncated = True
                break
            parts.append(block)
            used_chars += len(block) + 2
            summaries.append({"slice_id": slice_id, "summary": summary})

        bundle = "\n\n".join(parts)[:max_chars]
        return {
            "summaries": summaries,
            "active_bundle": bundle,
            "active_chars": len(bundle),
            "approx_active_tokens": len(bundle) // CHARS_PER_TOKEN,
            "max_active_tokens": self.max_active_tokens,
            "truncated": truncated,
        }
