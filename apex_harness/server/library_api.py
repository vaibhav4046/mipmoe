"""The routes of the library. A read needs our own page or the key; a change needs our own page."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .. import library, library_learn as learner, library_scout as scouting
from ..agent.tools import ToolError
from . import agent_api
from .models_api import _read_refused
from .ui_pages import _body, workspace

ACTIONS = ("preview", "install", "on", "off", "remove", "learn", "keep", "drop", "scout")
router = APIRouter()


def _reply(data: dict) -> JSONResponse:
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


@router.get("/ui/api/library")
async def library_list(request: Request, q: str = "", offset: int = 0) -> JSONResponse:
    if denied := _read_refused(request):
        return denied
    try:
        return _reply(await asyncio.to_thread(library.Library().listing, q, offset, workspace()))
    except (OSError, ValueError) as exc:
        return agent_api._error(str(exc), 409)


@router.get("/ui/api/library/drafts")
async def library_drafts(request: Request) -> JSONResponse:
    if denied := _read_refused(request):
        return denied
    try:
        return _reply({"drafts": learner.drafts(library.Library()), "job": learner.job_state()})
    except (OSError, ValueError) as exc:
        return agent_api._error(str(exc), 409)


@router.get("/ui/api/library/scout")
async def library_scout(request: Request) -> JSONResponse:
    if denied := _read_refused(request):
        return denied
    try:
        return _reply(await asyncio.to_thread(scouting.scout_view, library.Library(), workspace()))
    except (OSError, ValueError) as exc:
        return agent_api._error(str(exc), 409)


def _act(action: str, body: dict, port: int) -> dict:
    lib = library.Library()

    def text(key: str) -> str:
        value = body.get(key)
        return value if isinstance(value, str) else ""

    keys = body.get("keys") if isinstance(body.get("keys"), dict) else None
    if action == "preview":
        return lib.preview(text("source"))
    if action == "install":
        lib.install(text("id"), keys)
    elif action in ("on", "off"):
        lib.switch(text("id"), action == "on", workspace(), keys)
    elif action == "remove":
        lib.remove(text("id"))
    elif action == "learn":
        learner.learn(lib, text("source"), text("topic"), lambda: agent_api.model_for(port)[0])
    elif action == "keep":
        learner.keep(lib, text("id"), text("text"))
    elif action == "drop":
        learner.drop(lib, text("id"))
    else:
        words, folders, channels = (value if isinstance(value, list) else None for value in map(body.get, ("words", "folders", "channels")))
        scouting.set_scout(lib, body.get("on") is True, text("every"), words, folders, channels)
        if body.get("on") is True:      # the first search now, not after an hour
            scouting.scout(lib)
    return {"ok": True}


@router.post("/ui/api/library/{action}")
async def library_action(action: str, request: Request) -> JSONResponse:
    if action not in ACTIONS:
        return agent_api._error(f"unknown action: {action}", 404)
    if denied := agent_api._changes_refused(request):
        return denied
    body = await _body(request)
    port = (request.scope.get("server") or ("", 8088))[1]
    try:
        return _reply(await asyncio.to_thread(_act, action, body, port))
    except (ValueError, ToolError) as exc:
        return agent_api._error(str(exc), 400)
    except OSError as exc:
        return agent_api._error(f"It did not work: check the disk space and the folder. (Details: {exc})", 409)
