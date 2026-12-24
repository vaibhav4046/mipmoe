"""Scheduled tasks for the page, and the one thread that starts them.

A scheduled run is a new chat of the agent with the same rules as a message from the page: a change or a command waits
for a click, and no answer is a refusal. It never approves by itself. It waits while another run is active.
"""
from __future__ import annotations

import logging
import threading
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .. import auth, schedule
from . import agent_api
from .ui_pages import _body, workspace

TICK_S = 15.0
SHOWN = ("id", "title", "prompt", "every", "at", "day", "next", "last", "paused")
router = APIRouter()
log = logging.getLogger(__name__)
tasks = schedule.Schedule(lambda: auth.folder().parent / "schedule.json")


def tick(port: int) -> bool:
    """Start one task that is due, in the folder that is open now."""
    folder = workspace()
    if folder is None or not auth.enabled():      # nobody could approve a step on the page
        return False
    return tasks.tick(str(folder), lambda task: agent_api.start_run(task["title"], task["prompt"], port))


def _loop(port: int) -> None:
    said = ""
    while True:
        time.sleep(TICK_S)
        try:
            tick(port)
            said = ""
        except Exception as exc:  # noqa: BLE001 - the thread must go on
            if str(exc) != said:      # the same problem is written once, not every TICK_S seconds
                said = str(exc)
                log.warning("scheduled tasks did not start: %s", exc)


def start(port: int) -> None:
    """Called once by the server, when it starts."""
    threading.Thread(target=_loop, args=(port,), name="schedule", daemon=True).start()


@router.get("/ui/api/schedule")
def schedule_list() -> JSONResponse:
    if not auth.enabled():
        return agent_api._error(agent_api.KEY_CHECK_OFF, 403)
    folder = workspace()
    try:
        found = tasks.tasks(str(folder)) if folder else []
    except (OSError, ValueError) as exc:
        return agent_api._error(str(exc), 409)
    return JSONResponse({"tasks": [{k: t[k] for k in SHOWN} for t in found]}, headers={"Cache-Control": "no-store"})


@router.post("/ui/api/schedule/{action}")
async def schedule_action(action: str, request: Request) -> JSONResponse:
    if action not in ("add", "pause", "resume", "delete", "run"):
        return agent_api._error(f"unknown action: {action}", 404)
    if denied := agent_api._changes_refused(request):
        return denied
    folder = workspace()
    if folder is None:
        return agent_api._error(agent_api.NO_FOLDER, 409)
    body = await _body(request)
    try:
        if action == "add":
            task = tasks.add(str(folder), *(str(body.get(k) or "") for k in ("title", "prompt", "every", "at", "day")))
            return JSONResponse({"ok": True, "id": task["id"]})
        if not tasks.change(str(folder), str(body.get("id") or ""), action):
            return agent_api._error("That task is not there any more. Load the page again.", 404)
        if action == "run":      # False: another run is active, and the thread starts the task after it
            return JSONResponse({"ok": True, "started": tick((request.scope.get("server") or ("", auth.UI_PORT))[1])})
    except ValueError as exc:
        return agent_api._error(str(exc), 400)
    except OSError as exc:
        return agent_api._error(f"The task was not saved: check the free disk space. (Details: {exc})", 409)
    return JSONResponse({"ok": True})
