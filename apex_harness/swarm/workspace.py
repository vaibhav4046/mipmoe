"""Private copies for a team: the user's folder is read once at the start and written once, when the user applies the result."""
from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

from apex_harness.agent.paths import PathEscape, resolve_inside

IGNORED = frozenset({".git", ".hg", ".svn", ".apex", ".apex_work", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache",
                     ".mypy_cache", "dist", "build", "target", ".next", ".idea", ".vs"})
CACHES = "__pycache__/\n*.pyc\n.pytest_cache/\n.ruff_cache/\n.mypy_cache/\nnode_modules/\n.apex/\n"
MAX_FILES = 20_000
MAX_BYTES = 500 * 2**20


class WorkspaceError(RuntimeError):
    """The folder cannot be copied, merged or changed."""


def git(cwd: Path, *args: str, stdin: bytes | None = None, check: bool = True) -> bytes:
    """Git without the user's settings, hooks or signing: these repositories are ours alone."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    done = subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.hooksPath=" + os.devnull, "-c", "user.name=team", "-c", "user.email=team@localhost",
                           "-c", "core.longpaths=true", "-c", "core.fsmonitor=false", *args], cwd=cwd, input=stdin, capture_output=True, env=env, check=False)
    if check and done.returncode:
        raise WorkspaceError(f"git {args[0]}: {done.stderr.decode('utf-8', 'replace').strip()[:400]}")
    return done.stdout


def _project_files(folder: Path) -> list[str]:
    """What the project is made of: Git's view when it is a repository, so ignored files such as .env stay out."""
    try:
        if git(folder, "rev-parse", "--show-toplevel", check=False).strip():
            names = git(folder, "ls-files", "-z", "--cached", "--others", "--exclude-standard").decode("utf-8", "replace").split("\0")
            return sorted({n for n in names if n and not IGNORED & set(n.split("/")[:-1])})
    except FileNotFoundError:
        raise WorkspaceError("Git is not installed; a team needs it to merge the work") from None
    found = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED)
        found += [(Path(root) / f).relative_to(folder).as_posix() for f in files if f != ".env" and not f.startswith(".env.")]
    return sorted(found)


def _digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


class TeamWorkspace:
    """`base` holds the merged state, `part(id)` is one worker's own checkout."""

    def __init__(self, folder: str | Path, run_dir: Path) -> None:
        self.folder = Path(folder).expanduser().resolve()
        if not self.folder.is_dir():
            raise WorkspaceError(f"not a folder: {self.folder}")
        if self.folder == Path(self.folder.anchor) or self.folder == Path.home().resolve():
            raise WorkspaceError("choose a project folder, not a whole drive or your home folder")
        self.run_dir, self.base = run_dir, run_dir / "base"
        self.origin: dict[str, str | None] = {}

    def create(self) -> list[str]:
        names = _project_files(self.folder)
        if len(names) > MAX_FILES:
            raise WorkspaceError(f"the folder has {len(names)} files; the limit is {MAX_FILES}")
        self.base.mkdir(parents=True)
        total = 0
        for name in names:
            source = self.folder / name
            if source.is_symlink() or not source.is_file():
                continue
            total += source.stat().st_size
            if total > MAX_BYTES:
                raise WorkspaceError(f"the folder holds more than {MAX_BYTES >> 20} MiB")
            target = self.base / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            self.origin[name] = _digest(target)
        git(self.base, "init", "-q", "-b", "team")
        (self.base / ".git/info/exclude").write_text(CACHES, encoding="utf-8")
        git(self.base, "add", "-A", "-f")
        git(self.base, "commit", "-q", "--allow-empty", "-m", "start")
        git(self.base, "tag", "start")
        return list(self.origin)

    def part(self, part_id: str) -> Path:
        path = self.run_dir / "parts" / part_id
        git(self.base, "worktree", "add", "-q", "--detach", str(path), "team")
        return path

    def collect(self, part: Path, owned: list[str]) -> tuple[list[str], list[str]]:
        """Merge a worker's changes to its own files into `base`. Returns (merged files, changed files that it did not own)."""
        git(part, "add", "-A")
        changed = [n for n in git(part, "diff", "--cached", "--name-only", "--no-renames", "-z").decode("utf-8", "replace").split("\0") if n]
        wanted = {name.lower() for name in owned}      # as the hook of the worker compares them
        mine = [n for n in changed if n.lower() in wanted]
        if mine:
            patch = git(part, "diff", "--cached", "--binary", "--no-renames", "--", *mine)
            git(self.base, "apply", "--3way", "--index", "-", stdin=patch)
            git(self.base, "commit", "-q", "-m", part.name)
        return mine, [n for n in changed if n not in mine]

    def diff(self) -> str:
        return git(self.base, "diff", "--no-renames", "start", "team").decode("utf-8", "replace")

    def changes(self) -> list[str]:
        return [n for n in git(self.base, "diff", "--name-only", "--no-renames", "-z", "start", "team").decode("utf-8", "replace").split("\0") if n]

    def apply(self) -> list[str]:
        """Copy the result into the user's folder, all or nothing: refuse when one of these files changed there meanwhile."""
        names = self.changes()
        targets = {}
        for name in names:
            try:
                targets[name] = resolve_inside(self.folder, name, protect=True)
            except PathEscape as exc:
                raise WorkspaceError(str(exc)) from exc
            if _digest(targets[name]) != self.origin.get(name):
                raise WorkspaceError(f"{name} changed in your folder since the team started; nothing was applied")
        before: list[tuple[Path, bytes | None]] = []
        try:
            for name, target in targets.items():
                before.append((target, target.read_bytes() if target.is_file() else None))
                blob = self.base / name
                if blob.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(blob, target)
                else:
                    target.unlink(missing_ok=True)
        except OSError as exc:
            for path, data in reversed(before):
                with contextlib.suppress(OSError):      # the file that failed did not change and can refuse again
                    path.unlink(missing_ok=True) if data is None else path.write_bytes(data)
            raise WorkspaceError(f"{name} could not be written ({exc.strerror}); nothing was applied. Close the program that has it open, then try again") from exc
        for name, target in targets.items():
            self.origin[name] = _digest(target)
        return names

    def cleanup_parts(self) -> None:
        for path in sorted((self.run_dir / "parts").glob("*")):
            git(self.base, "worktree", "remove", "--force", str(path), check=False)
