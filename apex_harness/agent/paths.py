"""Path confinement: a relative path may never leave its root."""
from __future__ import annotations

from pathlib import Path

PROTECTED_DIRS = frozenset({".git", ".hg", ".svn", ".apex"})


class PathEscape(ValueError):
    """The path is absolute, malformed, protected, or resolves outside the root."""


def resolve_inside(root: str | Path, relative: str, protect: bool = False) -> Path:
    """Resolve ``relative`` under ``root`` or raise PathEscape.

    Absolute paths, drive letters, ``..`` segments, NUL bytes and symlinks that
    lead outside the root are rejected. ``.`` (or an empty string) means the
    root itself. With ``protect`` the VCS and ``.apex`` directories are off
    limits too, which is what model-directed edits use.
    """
    if not isinstance(relative, str) or "\x00" in relative:
        raise PathEscape("path must be a string without NUL bytes")
    text = relative.replace("\\", "/")
    if text.startswith("/") or ":" in text:
        raise PathEscape(f"path must be relative to the root: {relative!r}. Write it as seen from the project folder, for example {text.rstrip('/').rsplit('/', 1)[-1]!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise PathEscape(f"path must not contain '..': {relative!r}")
    # Windows drops trailing dots and spaces, so ".git." still means ".git".
    if protect and parts and parts[0].rstrip(". ").lower() in PROTECTED_DIRS:
        raise PathEscape(f"path is inside a protected directory: {relative!r}")
    base = Path(root).resolve()
    target = base.joinpath(*parts).resolve()
    if target != base and base not in target.parents:
        raise PathEscape(f"path resolves outside the root: {relative!r}")
    # Re-check after resolution: an 8.3 short name or a link can alias ".git".
    resolved = target.relative_to(base).parts
    if protect and resolved and resolved[0].lower() in PROTECTED_DIRS:
        raise PathEscape(f"path is inside a protected directory: {relative!r}")
    return target


def confine(root: str | Path, path: str) -> Path:
    """Like resolve_inside, but also accepts an absolute path that is inside root."""
    base = Path(root).resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        return resolve_inside(base, path)
    target = candidate.resolve()
    if target != base and base not in target.parents:
        raise PathEscape(f"path is outside the workspace root: {path!r}")
    return target
