"""The browser and the web search of the open chat: the two switches, the live view and the source of the search.

A phone may look and use the switches. The window opens on the computer, so only the person there can act in it, and
only there a key can be changed.
"""
from __future__ import annotations

import base64

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .. import auth
from ..agent import reach, websearch
from . import agent_api
from .models_api import _read_refused
from .ui_pages import _body

router = APIRouter()
error = agent_api._error


def _reply(data: dict) -> JSONResponse:
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


@router.get("/ui/api/browser")
async def browser_state(request: Request, after: int = -1) -> JSONResponse:
    """The switches and the newest picture. ``after``: the number of the picture that the page has already."""
    if denied := _read_refused(request):
        return denied
    chat = agent_api._chat
    data = chat.reach.state(after)
    picture = data.pop("picture")
    return _reply({**data, "chat": chat.id, "running": chat.state != "idle", "asks": bool(chat.pending), "leaves": websearch.leaves(websearch.load()["source"]),
                   "picture": f"data:image/jpeg;base64,{base64.b64encode(picture).decode()}" if picture else None})


@router.get("/ui/api/browser/source")
async def search_source(request: Request) -> JSONResponse:
    """The choice of the person. It says whether a key is saved, never the key."""
    if denied := _read_refused(request):
        return denied
    chosen = websearch.load()
    return _reply({"source": chosen["source"], "address": chosen["address"], "saved_keys": sorted(chosen["keys"]), "leaves": websearch.leaves(chosen["source"])})


@router.post("/ui/api/browser/{action}")
async def browser_action(action: str, request: Request) -> JSONResponse:
    if action not in ("switch", "take", "give", "source"):
        return error(f"unknown action: {action}", 404)
    if denied := agent_api._changes_refused(request):
        return denied
    if action != "switch" and auth.PHONE in request.scope:
        return error("Do this on the computer: the browser window opens there.", 403)
    body, chat = await _body(request), agent_api._chat
    try:
        if action == "switch":
            if body.get("what") not in ("web", "browser") or not isinstance(body.get("on"), bool):
                return error("Choose web or browser, on or off.", 400)
            if body["what"] == "browser" and body["on"] and chat.kind == "chat":
                return error("The browser works in Code. In Chat, use Web.", 400)
            chat.reach.switch(body["what"], body["on"])
        elif action == "take":
            if not chat.reach.take():
                return error("No page is open now.", 409)
        elif action == "give":
            chat.reach.give_back()
        else:
            websearch.save(*(str(body.get(name) or "") for name in ("source", "address", "key")))
    except (reach.ReachError, ValueError) as exc:
        return error(str(exc), 409)
    except OSError as exc:
        return error(f"Not saved. Check the free disk space. (Details: {exc})", 409)
    return _reply({"ok": True})
