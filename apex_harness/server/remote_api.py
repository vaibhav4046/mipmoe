"""Phone access for the page on this computer: on, off, the code to scan and the list of paired phones.

A phone cannot reach these routes: ``remote.PHONE_MAY`` does not have them.
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .. import auth, remote
from . import agent_api
from .ui_pages import _body

NO_STORE = {"Cache-Control": "no-store"}
router = APIRouter()
phones = remote.Phones()


def start(port: int) -> None:
    """Called once by the server, when it starts."""
    from .app import app      # here, because app imports this module

    phones.start(app, port)


@router.get("/ui/api/remote")
def remote_state() -> JSONResponse:
    if not auth.enabled():
        return agent_api._error(agent_api.KEY_CHECK_OFF, 403)
    return JSONResponse(phones.view(), headers=NO_STORE)


@router.post("/ui/api/remote/{action}")
async def remote_action(action: str, request: Request) -> JSONResponse:
    if action not in ("on", "off", "pair", "cancel", "rename", "remove"):
        return agent_api._error(f"unknown action: {action}", 404)
    if denied := agent_api._changes_refused(request):
        return denied
    body = await _body(request)
    ident, name, way = (str(body.get(key) or "") for key in ("id", "name", "way"))
    run = {"on": lambda: phones.turn_on(way), "off": phones.turn_off, "pair": phones.pair, "cancel": phones.cancel,
           "rename": lambda: phones.rename(ident, name), "remove": lambda: phones.remove(ident)}[action]
    try:
        await asyncio.to_thread(run)
        return JSONResponse({"ok": True, **await asyncio.to_thread(phones.view)}, headers=NO_STORE)
    except remote.RemoteError as exc:
        return agent_api._error(str(exc), 409)
    except OSError as exc:
        return agent_api._error(f"The change was not saved. Try again. (Details: {exc})", 409)
