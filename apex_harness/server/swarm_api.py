"""The team behind the Swarm page: one run at a time, in its own thread, for the person at this computer."""
from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from ..swarm.team import ACTIVE, Team, default_check
from ..swarm.workspace import WorkspaceError
from .ui_pages import _body, _human_gate

router = APIRouter()
IDLE = {"state": "idle", "goal": "", "folder": "", "check": "", "phase_model": "", "elapsed_s": 0, "tok_s": None, "tasks": [], "log": [], "report": None, "diff": None}
_lock = threading.Lock()
_team: Team | None = None


def run_root() -> Path:
    return Path(os.environ.get("APEX_WORK_DIR", ".apex_work")) / "team"


def _error(text: str, status: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status, content={"ok": False, "error": text})


@router.get("/ui/api/swarm")
async def swarm_state() -> JSONResponse:
    team = _team
    return JSONResponse(await asyncio.to_thread(team.snapshot, True) if team else IDLE)


@router.post("/ui/api/swarm/{action}")
async def swarm_action(action: str, request: Request) -> JSONResponse:
    global _team
    if action not in ("start", "stop", "apply", "check"):
        return _error(f"unknown action: {action}", 404)
    denied = _human_gate(request)
    if denied:
        return denied
    body = await _body(request)
    if action == "check":
        return JSONResponse({"ok": True, "check": default_check(str(body.get("folder", "")))})
    with _lock:
        team = _team
        busy = team is not None and team.state in ACTIVE
        if action == "start":
            if busy:
                return _error("a team is already at work; stop it first", 409)
            planner = str(body.get("planner") or "fast")
            try:
                team = Team(str(body.get("goal", "")), str(body.get("folder", "")), run_root=run_root(), check=str(body.get("check") or ""),
                            planner=planner, worker=str(body.get("worker") or planner))
            except (WorkspaceError, KeyError) as exc:
                return _error(str(exc))
            team.state = "planning"     # taken before the thread runs, so a second start is refused
            _team = team
            threading.Thread(target=lambda: asyncio.run(team.run()), name="team", daemon=True).start()
            return JSONResponse({"ok": True, "id": team.id})
    if team is None:
        return _error("no team has run yet", 409)
    if action == "stop":
        team.stop()
        return JSONResponse({"ok": True})
    try:
        return JSONResponse({"ok": True, "files": await asyncio.to_thread(team.apply)})
    except (WorkspaceError, OSError) as exc:
        return _error(str(exc), 409)
