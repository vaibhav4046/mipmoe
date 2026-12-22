"""Edit verification on a host-RAM suffix drafter.

This is a Python port of ``engine/runtime/suffix_drafter.cpp``: an n-gram hash
index over a token buffer that drafts the tokens following the longest known
suffix. The verifier applies an edit at the buffer suffix, drafts what should
come next, and accepts when the draft matches the real continuation.

Edit anchors are a separate, stricter check: ``verify_anchor`` requires the
anchor text to occur in the file exactly once before an edit may be applied.
It runs on the pure-Python matcher; see ``anchor_backend_status`` for why the
C++ drafter is not used for it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

HASH_BASE = 0x9E3779B97F4A7C15
MASK64 = (1 << 64) - 1
MAX_ORDER = 8
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Whitespace-insensitive code tokens: words and single punctuation."""
    return _TOKEN_RE.findall(text)


class SuffixDrafter:
    """N-gram suffix index mirroring the C++ suffix_drafter interface."""

    max_order = MAX_ORDER

    def __init__(self) -> None:
        self.tokens: list[int] = []
        self.prefix: list[int] = []
        self.power: list[int] = []
        self.keys: list[int] = []
        self.heads: list[int] = []
        self.nodes: list[tuple[int, int]] = []
        self.mask = 0

    def build(self, tokens: list[int]) -> SuffixDrafter:
        self.tokens = [int(token) & 0xFFFFFFFF for token in tokens]
        n = len(self.tokens)

        self.prefix = [0] * (n + 1)
        for i, token in enumerate(self.tokens):
            self.prefix[i + 1] = (self.prefix[i] * HASH_BASE + token) & MASK64

        self.power = [1] * (self.max_order + 1)
        for k in range(1, self.max_order + 1):
            self.power[k] = (self.power[k - 1] * HASH_BASE) & MASK64

        entries = sum(min(self.max_order, i + 1) for i in range(n))
        capacity = 16
        while capacity < entries * 2:
            capacity <<= 1
        self.mask = capacity - 1
        self.keys = [0] * capacity
        self.heads = [-1] * capacity
        self.nodes = []

        # Insert in increasing position order so each chain head is the latest
        # occurrence of that n-gram.
        for i in range(n):
            for length in range(1, min(self.max_order, i + 1) + 1):
                h = (
                    self.prefix[i + 1]
                    - self.prefix[i + 1 - length] * self.power[length]
                ) & MASK64
                slot = h & self.mask
                while self.heads[slot] != -1 and self.keys[slot] != h:
                    slot = (slot + 1) & self.mask
                self.keys[slot] = h
                self.nodes.append((i, self.heads[slot]))
                self.heads[slot] = len(self.nodes) - 1
        return self

    def draft(self, tail: list[int], max_draft: int) -> list[int]:
        tail = [int(token) & 0xFFFFFFFF for token in tail]
        if max_draft <= 0 or not tail or not self.nodes:
            return []

        max_len = min(self.max_order, len(tail))
        n = len(self.tokens)
        t = len(tail)
        hashes = [0] * (max_len + 1)
        power = [1] * (max_len + 1)
        for k in range(1, max_len + 1):
            power[k] = (power[k - 1] * HASH_BASE) & MASK64
            hashes[k] = (hashes[k - 1] + tail[t - k] * power[k - 1]) & MASK64

        # Longest suffix first; hash hits are verified against real tokens.
        for length in range(max_len, 0, -1):
            slot = hashes[length] & self.mask
            while self.heads[slot] != -1:
                if self.keys[slot] == hashes[length]:
                    node = self.heads[slot]
                    while node != -1:
                        pos = self.nodes[node][0]
                        if (
                            pos + 1 >= length
                            and pos + 1 < n
                            and tail[t - length:]
                            == self.tokens[pos + 1 - length: pos + 1]
                        ):
                            count = min(max_draft, n - 1 - pos)
                            return self.tokens[pos + 1: pos + 1 + count]
                        node = self.nodes[node][1]
                    break
                slot = (slot + 1) & self.mask
        return []


@dataclass(frozen=True)
class EditVerdict:
    """Outcome of comparing a draft against the real continuation."""

    accepted: bool
    matched: int
    drafted: tuple[str, ...]
    expected: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "matched": self.matched,
            "drafted": list(self.drafted),
            "expected": list(self.expected),
        }


def _encode(tokens: list[str], vocabulary: dict[str, int]) -> list[int]:
    return [vocabulary[token] for token in tokens]


def verify_edit(
    context: str,
    replacement: str,
    continuation: str,
    max_draft: int = MAX_ORDER,
) -> EditVerdict:
    """Verify an edit by drafting its continuation from the suffix automaton.

    ``context`` is the code buffer before the edit, ``replacement`` is the text
    proposed at that point, and ``continuation`` is what really follows the
    edit. The edit is accepted when at least one token was drafted and every
    drafted token matches the continuation.
    """
    context_tokens = tokenize(context)
    replacement_tokens = tokenize(replacement)
    expected_tokens = tokenize(continuation)
    vocabulary = {
        token: i for i, token in enumerate(sorted(set(
            context_tokens + replacement_tokens + expected_tokens
        )))
    }
    reverse = {i: token for token, i in vocabulary.items()}

    drafter = SuffixDrafter().build(_encode(context_tokens, vocabulary))
    tail = _encode(context_tokens + replacement_tokens, vocabulary)
    limit = min(max_draft, len(expected_tokens))
    drafted_ids = drafter.draft(tail, limit)

    matched = 0
    for drafted, expected in zip(drafted_ids, _encode(expected_tokens, vocabulary)):
        if drafted != expected:
            break
        matched += 1
    drafted_tokens = tuple(reverse[token] for token in drafted_ids)
    accepted = bool(drafted_ids) and matched == len(drafted_ids)
    return EditVerdict(accepted, matched, drafted_tokens, tuple(expected_tokens))


def verify_suffix_edit(
    buffer: str,
    suffix: str,
    replacement: str,
    max_draft: int = MAX_ORDER,
) -> EditVerdict:
    """Verify an edit that replaces the last occurrence of suffix in buffer."""
    position = buffer.rfind(suffix)
    if position < 0:
        return EditVerdict(False, 0, (), ())
    return verify_edit(
        buffer[:position],
        replacement,
        buffer[position + len(suffix):],
        max_draft=max_draft,
    )


ANCHOR_BACKEND = "python"


class AnchorError(ValueError):
    """The anchor did not match exactly once, so the edit must not be applied."""


@dataclass(frozen=True)
class AnchorVerdict:
    """Result of matching an edit anchor against file text."""

    ok: bool
    count: int
    offset: int
    line: int
    backend: str
    reason: str

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "count": self.count,
            "offset": self.offset,
            "line": self.line,
            "backend": self.backend,
            "reason": self.reason,
        }


def anchor_backend_status() -> dict:
    """Which exact-match backend verifies anchors, and why.

    ``engine/runtime/suffix_drafter.cpp`` is built only into the
    ``suffix_drafter_test`` self-test executable, which takes no input: there
    is no library target, command-line interface or Python binding to call.
    The class is also an n-gram index of order <= 8 that drafts continuations;
    it cannot count occurrences of an arbitrary-length anchor. Anchors
    therefore run on the Python matcher.
    """
    return {
        "active": ANCHOR_BACKEND,
        "native_available": False,
        "reason": (
            "engine/runtime/suffix_drafter.cpp only builds into the suffix_drafter_test "
            "self-test executable (no library, CLI or Python binding) and is an order-8 "
            "n-gram drafter, not an exact occurrence counter"
        ),
    }


def verify_anchor(text: str, anchor: str) -> AnchorVerdict:
    """Require anchor to occur in text exactly once (overlaps count)."""
    if not anchor:
        return AnchorVerdict(False, 0, -1, 0, ANCHOR_BACKEND, "anchor is empty")
    first = text.find(anchor)
    count = 0
    position = first
    while position != -1:
        count += 1
        position = text.find(anchor, position + 1)
    if count == 0:
        return AnchorVerdict(False, 0, -1, 0, ANCHOR_BACKEND, "anchor not found")
    line = text.count("\n", 0, first) + 1
    if count > 1:
        return AnchorVerdict(
            False, count, first, line, ANCHOR_BACKEND,
            f"anchor is ambiguous: it matches {count} times",
        )
    return AnchorVerdict(True, 1, first, line, ANCHOR_BACKEND, "anchor matches exactly once")


def match_newlines(file_text: str, text: str) -> str:
    """Give anchor/replacement text the file's CRLF endings so matching stays exact."""
    if "\r\n" in file_text and "\r\n" not in text:
        return text.replace("\n", "\r\n")
    return text


def apply_anchor_edit(text: str, anchor: str, replacement: str) -> str:
    """Replace the single occurrence of anchor, or raise AnchorError."""
    verdict = verify_anchor(text, anchor)
    if not verdict.ok:
        raise AnchorError(verdict.reason)
    return text[: verdict.offset] + replacement + text[verdict.offset + len(anchor):]
