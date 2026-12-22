"""Zero-weight prompt-lookup / suffix n-gram burst drafter for code edits.

Matches the current prefix against existing file lines and diffs, proposing
4-12 exact continuation tokens in microseconds. No model, no GPU, no weights.
Measured throughput is reported by ``benchmark_draft``.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Iterable, Sequence

TOKEN_RE = re.compile(r"[A-Za-z_$][\w$]*|\d+|[^\s\w]|\s+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


@dataclass
class Burst:
    tokens: list[str]
    source: str
    confidence: float


class NgramBurstEditor:
    def __init__(self, min_burst: int = 4, max_burst: int = 12, ngram: int = 3) -> None:
        self.min_burst = min_burst
        self.max_burst = max_burst
        self.ngram = ngram
        self.corpus: list[list[str]] = []
        self.index: dict[tuple[str, ...], list[tuple[int, int]]] = {}

    def add_file(self, text: str) -> None:
        toks = tokenize(text)
        line_id = len(self.corpus)
        self.corpus.append(toks)
        for i in range(len(toks) - self.ngram + 1):
            key = tuple(toks[i : i + self.ngram])
            self.index.setdefault(key, []).append((line_id, i))

    def draft(self, prefix: str | Sequence[str]) -> Burst:
        q = tokenize(prefix) if isinstance(prefix, str) else list(prefix)
        if len(q) < self.ngram:
            return Burst([], "no_context", 0.0)
        key = tuple(q[-self.ngram :])
        hits = self.index.get(key, [])
        best: tuple[list[str], float] = ([], 0.0)
        for line_id, pos in hits[-64:]:
            start = pos + self.ngram
            cand = self.corpus[line_id][start : start + self.max_burst]
            if len(cand) >= self.min_burst and len(cand) > len(best[0]):
                best = (cand, min(1.0, len(cand) / self.max_burst))
        if not best[0]:
            return Burst([], "no_match", 0.0)
        return Burst(best[0], "ngram_prompt_lookup", best[1])


def benchmark_draft(editor: NgramBurstEditor, prefixes: Iterable[str]) -> dict:
    started = time.perf_counter()
    total = 0
    accepted = 0
    for p in prefixes:
        b = editor.draft(p)
        total += 1
        accepted += len(b.tokens)
    elapsed = max(1e-9, time.perf_counter() - started)
    return {
        "prefixes": total,
        "drafted_tokens": accepted,
        "mean_burst_len": round(accepted / max(1, total), 3),
        "microseconds_per_draft": round(elapsed / max(1, total) * 1e6, 2),
    }


__all__ = ["NgramBurstEditor", "Burst", "tokenize", "benchmark_draft"]
