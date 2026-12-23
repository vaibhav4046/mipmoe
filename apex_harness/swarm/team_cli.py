"""`apex team "goal"`: plan, work in private copies, check, review, then ask before the result reaches the folder."""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path


def _command(args: argparse.Namespace) -> int:
    from .team import Team, default_check
    from .workspace import WorkspaceError

    check = default_check(args.folder) if args.check is None else args.check
    seen = 0

    def show(state: dict) -> None:
        nonlocal seen
        for line in state["log"][seen:]:
            print(f"{line['at']}  {line['text']}", flush=True)
        seen = len(state["log"])

    root = Path(os.environ.get("APEX_WORK_DIR", ".apex_work")) / "team"
    try:
        team = Team(args.goal, args.folder, run_root=root, check=check, planner=args.planner, worker=args.worker or args.planner, on_change=show)
    except (WorkspaceError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    state = asyncio.run(team.run())
    print(f"\n{state['report']}\n\nDiff and log: {team.run_dir}")
    if state["state"] not in ("done", "failed") or not team.space.base.is_dir() or not team.space.changes():
        return 1
    (team.run_dir / "result.diff").write_text(team.space.diff(), encoding="utf-8", newline="")
    wanted = args.apply and state["state"] == "done"
    if not wanted and sys.stdin.isatty():
        wanted = input(f"Apply {len(team.space.changes())} changed files to {team.space.folder}? [y/N] ").strip().lower() in ("y", "yes")
    if wanted:
        try:
            print(f"applied: {', '.join(team.apply())}")
        except (WorkspaceError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    return 0 if state["state"] == "done" else 1


def add_parser(subparsers) -> None:
    p = subparsers.add_parser("team", help="a planner and workers do a larger job in private copies of a project")
    p.add_argument("goal")
    p.add_argument("--folder", default=".", help="the project; it changes only when you accept the result")
    p.add_argument("--check", default=None, help='command that must pass, for example "python -m pytest -q" (default: guessed from the project; "" for none)')
    p.add_argument("--planner", default="fast", help="serve preset that plans and reviews (default fast)")
    p.add_argument("--worker", default=None, help="serve preset for the workers (default: the planner's, so no model is swapped)")
    p.add_argument("--apply", action="store_true", help="apply without a question when the check and the review accept the result")
    p.set_defaults(func=_command)
