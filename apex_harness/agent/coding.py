"""Long-horizon coding loop: plan context, edit by anchor, check, repeat.

Each step plans the context with the pager, asks the model for edits as
anchor/replacement pairs, verifies every anchor matches its file exactly once,
applies the edits to a working copy and runs the caller's check command. A
failing check (or a rejected edit) is fed back into the next step, up to
``max_steps``. The repository itself is only touched when the check passed and
``promote`` is set, and then only inside the repository root.

The check command comes from the caller, never from the model, and runs
without a shell.
"""
from __future__ import annotations

import asyncio
import difflib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from apex_harness.context_pager import (
    HOT_WINDOW_MIN_TOKENS,
    anchor_backend_status,
    match_newlines,
    plan_context,
    verify_anchor,
)

from .client import ChatClient, ChatError, ask, extract_json
from .paths import PathEscape, resolve_inside

MAX_STEPS_LIMIT = 50
MAX_EDITS_PER_STEP = 16
OUTPUT_TAIL_CHARS = 4000
DEFAULT_CHECK_TIMEOUT_S = 600.0
COPY_MAX_FILE_BYTES = 32 * 1024 * 1024  # model weights and binaries stay out of the copy
COPY_SKIP = frozenset(
    {".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__",
     ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox"}
)

CODING_SYSTEM = (
    "You change code by exact-match edits. Reply with one JSON object and nothing else: "
    '{"edits": [{"path": "relative/file", "anchor": "text that occurs exactly once in '
    'the file", "replacement": "text that replaces the anchor"}]}. Copy each anchor '
    "character for character from the file and make it long enough to be unique. To "
    'create a new file use an empty anchor and put the whole file in "replacement".'
)


def _copy_ignore(directory: str, names: list[str]) -> list[str]:
    """Skip VCS/cache dirs, symlinks (they could lead outside the copy) and huge files."""
    skipped = []
    for name in names:
        path = os.path.join(directory, name)
        try:
            too_big = os.path.isfile(path) and os.path.getsize(path) > COPY_MAX_FILE_BYTES
        except OSError:
            too_big = True
        if name in COPY_SKIP or os.path.islink(path) or too_big:
            skipped.append(name)
    return skipped


def _run_check(command: list[str], cwd: Path, timeout: float) -> dict:
    try:
        done = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, errors="replace",
            timeout=timeout, stdin=subprocess.DEVNULL, check=False,
            # A stale __pycache__ entry (same size and mtime second after the
            # next edit) would make the check test the previous source.
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": None, "output_tail": f"check timed out after {timeout}s"}
    except OSError as exc:
        return {"ok": False, "returncode": None, "started": False,
                "output_tail": f"check command could not be started: {exc}"}
    output = (done.stdout or "") + (done.stderr or "")
    return {"ok": done.returncode == 0, "returncode": done.returncode,
            "output_tail": output[-OUTPUT_TAIL_CHARS:]}


def parse_edits(reply: str) -> list[dict]:
    """Edits from a model reply, or ValueError saying what was wrong."""
    data = extract_json(reply)
    if isinstance(data, dict) and isinstance(data.get("edits"), list):
        edits = data["edits"]
    elif isinstance(data, dict) and "path" in data:
        edits = [data]
    else:
        raise ValueError('reply was not a JSON object with an "edits" list')
    if not 1 <= len(edits) <= MAX_EDITS_PER_STEP:
        raise ValueError(f"reply must contain 1-{MAX_EDITS_PER_STEP} edits")
    for edit in edits:
        if not isinstance(edit, dict) or not all(
            isinstance(edit.get(key), str) for key in ("path", "anchor", "replacement")
        ):
            raise ValueError("each edit needs string fields path, anchor and replacement")
    return edits


def stage_edits(work: Path, edits: list[dict]) -> tuple[dict[str, tuple[str, str]], list[dict]]:
    """Verify all edits against the working copy without writing anything.

    Returns ``{relative_path: (old_text, new_text)}`` and a per-edit record.
    Raises ValueError (including PathEscape) on the first edit that cannot be
    applied, so a step is all-or-nothing.
    """
    staged: dict[str, tuple[str, str]] = {}
    records: list[dict] = []
    for edit in edits:
        target = resolve_inside(work, edit["path"], protect=True)
        relative = target.relative_to(work.resolve()).as_posix()
        if not relative or relative == ".":
            raise PathEscape(f"path is not a file: {edit['path']!r}")
        if relative in staged:
            original, current = staged[relative]
        elif target.is_file():
            try:
                original = current = target.read_bytes().decode("utf-8")
            except UnicodeDecodeError:
                raise ValueError(f"{relative}: not UTF-8 text") from None
        elif target.exists():
            raise ValueError(f"{relative}: not a regular file")
        else:
            original, current = "", None
        if current is None:
            if edit["anchor"]:
                raise ValueError(f"{relative}: file does not exist (use an empty anchor to create it)")
            staged[relative] = (original, edit["replacement"])
            records.append({"path": relative, "action": "create"})
            continue
        anchor = match_newlines(current, edit["anchor"])
        verdict = verify_anchor(current, anchor)
        if not verdict.ok:
            raise ValueError(f"{relative}: {verdict.reason}")
        replacement = match_newlines(current, edit["replacement"])
        updated = current[: verdict.offset] + replacement + current[verdict.offset + len(anchor):]
        staged[relative] = (original, updated)
        records.append({"path": relative, "action": "edit", "line": verdict.line})
    return staged, records


def _diff(path: str, old: str, new: str) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True), new.splitlines(keepends=True),
            fromfile=f"a/{path}", tofile=f"b/{path}",
        )
    )


async def run_coding(
    client: ChatClient,
    repo_root: str | Path,
    task: str,
    check_command: Sequence[str],
    *,
    max_steps: int = 8,
    hot_window_tokens: int = HOT_WINDOW_MIN_TOKENS,
    check_timeout: float = DEFAULT_CHECK_TIMEOUT_S,
    promote: bool = False,
    skills_text: str = "",
) -> dict:
    """Run the edit/check loop on a working copy of ``repo_root``."""
    repo_root = Path(repo_root).resolve()
    if not repo_root.is_dir():
        raise NotADirectoryError(str(repo_root))
    if isinstance(check_command, str) or not check_command or not all(
        isinstance(part, str) for part in check_command
    ):
        raise ValueError("check_command must be a non-empty list of strings (no shell)")
    command = list(check_command)
    limit = max(1, min(int(max_steps), MAX_STEPS_LIMIT))

    steps: list[dict] = []
    originals: dict[str, str] = {}
    finals: dict[str, str] = {}
    feedback = ""
    success = False
    with tempfile.TemporaryDirectory(prefix="apex-work-") as scratch:
        work = Path(scratch) / "repo"
        # ponytail: a full copy per run (minus VCS/cache dirs and files over
        # COPY_MAX_FILE_BYTES); use a git worktree or overlay if repos get huge.
        shutil.copytree(repo_root, work, ignore=_copy_ignore)
        for number in range(1, limit + 1):
            step: dict = {"step": number, "edits": [], "error": None, "check": None, "diff": ""}
            steps.append(step)
            plan = plan_context(
                work, task, mode="virtual-1m", hot_window_tokens=hot_window_tokens,
                include_text=True,
            )
            step["context_tokens"] = plan["tokens_selected"]
            request = "\n\n".join(part for part in (skills_text, f"Task:\n{task}", feedback) if part)
            try:
                reply = await ask(
                    client,
                    [
                        {"role": "system", "content": CODING_SYSTEM},
                        # One user turn (strict chat templates reject two in a row);
                        # the pager context leads so its tokens stay a cacheable prefix.
                        # The border matters: after a long text without one, a small model
                        # continues the text and forgets the task.
                        {"role": "user", "content": f"<files>\n{plan['context']}\n</files>\n\n{request}"},
                    ],
                )
                staged, step["edits"] = stage_edits(work, parse_edits(reply))
            except ChatError as exc:
                step["error"] = f"model call failed: {exc}"
                break
            except ValueError as exc:
                step["error"] = str(exc)
                feedback = f"Your previous reply was rejected and nothing was applied: {exc}"
                continue
            for relative, (old, new) in staged.items():
                originals.setdefault(relative, old)
                finals[relative] = new
                target = work / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(new.encode("utf-8"))
            step["diff"] = "".join(_diff(path, old, new) for path, (old, new) in staged.items())
            check = await asyncio.to_thread(_run_check, command, work, check_timeout)
            step["check"] = check
            if check["ok"]:
                success = True
                break
            if check.get("started") is False:
                break  # a check that cannot start will not start next time either
            feedback = (
                f"The check failed after your last edit (exit code {check['returncode']}). "
                f"Output tail:\n{check['output_tail']}"
            )

    changed = sorted(path for path in finals if finals[path] != originals[path])
    promoted = False
    if success and promote:
        for relative in changed:
            target = resolve_inside(repo_root, relative, protect=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(finals[relative].encode("utf-8"))
        promoted = True
    failed_checks = [s["check"] for s in steps if s["check"] and not s["check"]["ok"]]
    return {
        "mode": "coding",
        "task": task,
        "success": success,
        "steps": steps,
        "steps_used": len(steps),
        "max_steps": limit,
        "changed_files": changed,
        "diff": "".join(_diff(path, originals[path], finals[path]) for path in changed),
        "promoted": promoted,
        "fixed_after_failure": success and bool(failed_checks),
        "last_failure": failed_checks[-1]["output_tail"] if failed_checks else "",
        "fix_diff": steps[-1]["diff"] if success and failed_checks else "",
        "anchor_backend": anchor_backend_status()["active"],
    }
