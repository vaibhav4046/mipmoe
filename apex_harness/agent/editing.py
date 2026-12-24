"""Edits that forgive spaces, and a syntax check after a write. A small model often gets the spaces of 'old' wrong."""
from __future__ import annotations

import ast
import difflib
import json


def loose_match(text: str, old: str, new: str) -> tuple[str, str] | None:
    """(old, new) as the file spells them, when exactly one place differs from ``old`` only in spaces. Else None."""
    newline = old.endswith("\n")
    have, want = text.split("\n"), (old[:-1] if newline else old).split("\n")
    if not any(line.strip() for line in want):
        return None
    for key in (str.rstrip, str.strip):      # first only line ends differ, then the indentation too
        found = [i for i in range(len(have) - len(want) + 1) if all(key(have[i + j]) == key(line) for j, line in enumerate(want))]
        if len(found) > 1:
            return None
        if found:
            start = found[0]
            real = "\n".join(have[start:start + len(want)]) + ("\n" if newline and start + len(want) < len(have) else "")
            if key is str.strip:
                first = next(j for j, line in enumerate(want) if line.strip())
                was, is_ = (line[:len(line) - len(line.lstrip())] for line in (want[first], have[start + first]))
                new = "\n".join(is_ + line[len(was):] if line.strip() and line.startswith(was) else line for line in new.split("\n"))
            return real, new
    return None


def nearest(text: str, old: str) -> str:
    """The lines of the file that look most like the start of ``old``, with their numbers."""
    lines = text.split("\n")
    first = next((line.strip() for line in old.split("\n") if line.strip()), "")
    close = difflib.get_close_matches(first, [line.strip() for line in lines], n=1, cutoff=0.6)
    if not close:
        return ""
    at = next(i for i, line in enumerate(lines) if line.strip() == close[0])
    return " The closest lines are:\n" + "\n".join(f"{i + 1}: {lines[i]}" for i in range(at, min(at + 4, len(lines))))


def syntax_note(suffix: str, content: str) -> str:
    """A warning when a Python, JSON or TOML file no longer parses, so that the model mends it now."""
    try:
        if suffix.lower() == ".py":
            ast.parse(content)
        elif suffix.lower() == ".json" and "//" not in content:      # some tools allow comments in their JSON
            json.loads(content)
        elif suffix.lower() == ".toml":
            import tomllib      # Python 3.11 and newer; an older one raises ImportError and skips the check

            tomllib.loads(content)
    except ImportError:
        return ""
    except (SyntaxError, ValueError, RecursionError) as exc:
        line = getattr(exc, "lineno", None)
        return f"\nWARNING: the file does not parse now{f' (line {line})' if line else ''}: {getattr(exc, 'msg', exc)}. Fix it."
    return ""
