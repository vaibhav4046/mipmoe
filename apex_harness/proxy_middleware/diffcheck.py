"""Unified-diff hunk checker.

Models routinely emit ``@@ -a,b +c,d @@`` headers whose counts do not match
the hunk body, which makes ``patch`` / ``git apply`` reject an otherwise
correct edit. Counts are recomputed from the body (what ``git apply
--recount`` does); start lines are taken as given. Nothing is rewritten when
a hunk is structurally broken, because then the body itself is in doubt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
_ANY_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@", re.MULTILINE)
_BODY_PREFIXES = " +-\\"


@dataclass(frozen=True)
class DiffReport:
    hunks: int
    errors: tuple[str, ...]
    fixed: str  # input with recomputed counts; identical to input if not recounted
    recounted: bool

    @property
    def ok(self) -> bool:
        return not self.errors


def looks_like_unified_diff(text: str) -> bool:
    return bool(_ANY_HUNK_RE.search(text))


def _ends_hunk(lines: list[str], index: int) -> bool:
    line = lines[index]
    if line.startswith(("@@", "diff ", "index ")):
        return True
    following = lines[index + 1] if index + 1 < len(lines) else ""
    return line.startswith("--- ") and following.startswith("+++ ")


def _stated_end(lines: list[str], start: int, want_old: int, want_new: int) -> int | None:
    """End of the hunk if its body matches the header counts exactly, else None.

    Checked first so that a correct diff is never rewritten, even when a body
    line happens to look like a file header (a removed ``-- comment``).
    """
    old = new = 0
    j = start
    while j < len(lines) and (old < want_old or new < want_new):
        prefix = lines[j][:1]
        if prefix not in ("", " ", "-", "+", "\\"):
            return None
        old += prefix in ("", " ", "-")
        new += prefix in ("", " ", "+")
        j += 1
    if (old, new) != (want_old, want_new):
        return None
    while j < len(lines) and lines[j].startswith("\\"):
        j += 1
    if j < len(lines) and lines[j] and not _ends_hunk(lines, j):
        return None  # more body lines follow: the header undercounts
    return j


def check_unified_diff(text: str) -> DiffReport:
    lines = text.split("\n")
    out: list[str] = []
    errors: list[str] = []
    structural = False
    hunks = 0
    i = 0
    while i < len(lines):
        match = _HUNK_RE.match(lines[i])
        if not match:
            out.append(lines[i])
            i += 1
            continue
        hunks += 1
        stated = (int(match[2] or 1), int(match[4] or 1))
        end = _stated_end(lines, i + 1, *stated)
        if end is not None:
            out.extend(lines[i:end])
            i = end
            continue
        j = i + 1
        while j < len(lines) and not _ends_hunk(lines, j):
            # An empty line is a context line whose single space was trimmed.
            if lines[j] and lines[j][0] not in _BODY_PREFIXES:
                break
            j += 1
        if j < len(lines) and not _ends_hunk(lines, j):
            structural = True
            errors.append(f"line {j + 1}: not a diff line inside the hunk starting at line {i + 1}")
        while j > i + 1 and lines[j - 1] == "":
            j -= 1  # trailing blank lines are not hunk content
        body = lines[i + 1 : j]
        old = sum(1 for line in body if line[:1] in ("", " ", "-"))
        new = sum(1 for line in body if line[:1] in ("", " ", "+"))
        header = lines[i]
        if not body:
            structural = True
            errors.append(f"line {i + 1}: hunk has no body")
        elif (old, new) != stated:
            errors.append(
                f"line {i + 1}: header says -{stated[0]} +{stated[1]}, body has -{old} +{new}"
            )
            header = f"@@ -{match[1]},{old} +{match[3]},{new} @@{match[5]}"
        out.append(header)
        out.extend(body)
        i = j
    fixed = "\n".join(out)
    recounted = bool(errors) and not structural and fixed != text
    return DiffReport(hunks, tuple(errors), fixed if recounted else text, recounted)
