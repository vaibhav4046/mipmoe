"""Apex Control: start and watch the team from a phone. The bridge of that project loads ``make_team`` from here.

    python apex_bridge.py run --team apex_harness.control:make_team

The web side can only start a goal in a project that was offered on this computer, stop it, or approve a diff.
"""
from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path

from apex_harness.swarm.team import Team


class RemoteTeam:
    """Runs a team in its own thread. ``start`` returns at once."""

    def __init__(self, team: Team) -> None:
        self._team = team
        self._thread = threading.Thread(target=lambda: asyncio.run(team.run()), name="team", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._team.stop()

    def apply(self) -> None:
        self._team.apply()

    def snapshot(self) -> dict:
        return {**self._team.snapshot(diff=True), "log": list(self._team.log)}


def make_team(folder: Path, goal: str, check: str) -> RemoteTeam:
    root = Path(os.environ.get("APEX_WORK_DIR", ".apex_work")) / "team"
    preset = os.environ.get("APEX_TEAM_PRESET", "fast")
    return RemoteTeam(Team(goal, folder, run_root=root, check=check, planner=preset))
