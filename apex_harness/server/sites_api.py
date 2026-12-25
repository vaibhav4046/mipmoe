"""The person's side of ``sites.py``: the page that asks "May this website use the model?", and the list in Settings.

A phone cannot reach these routes: ``remote.PHONE_MAY`` does not have them. A website cannot either: ``site_gate`` ends its
requests, and a change needs the session and a request from our own page (``_changes_refused``).
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .. import auth, sites
from . import agent_api
from .shell import frame
from .ui_pages import _body, _e, _page, icon

NO_STORE = {"Cache-Control": "no-store"}
router = APIRouter()


def _consent(question: dict) -> str:
    origin = question["origin"]
    grant = sites.find(origin) or {}
    again = ("<p>This website has access already. If you allow it again, it gets a new key and its old key stops.</p>" if grant else "")
    return (
        f'<div class="page" id="consent" data-ask="{_e(question["id"])}"><p class="lede">A website asks to use the model on this computer:</p>'
        f'<h2 class="big mono" id="consent-origin">{_e(origin)}</h2>'
        "<p>Is this exactly the website that you came from? Read the full address. If you did not ask for this, choose No.</p>" + again +
        "<section><h2>If you allow it, the website can</h2><ul class=\"facts\"><li>Send text to the model on this computer and read the answers. Every page at this address can do it.</li>"
        f"<li>Do this until you remove it in Settings, one answer at a time, for at most {grant.get('daily', sites.DAILY_TOKENS):,} written tokens in a day.</li></ul></section>"
        '<section><h2>It cannot</h2><ul class="facts"><li>See your chats, files, memory or settings.</li><li>Use your tools, your connectors or a paid model.</li>'
        "<li>Slow you down: when you use the model, its answer stops.</li></ul></section>"
        "<p>Apex sends nothing else to the website. The website itself still sees what you type into it, and it sees when you use the model, because Apex then refuses it for a moment.</p>"
        f'<div class="controls"><button type="button" class="primary" id="consent-no" autofocus>{icon("x")}No, do not allow</button>'
        f'<button type="button" id="consent-yes" disabled>{icon("check")}Allow this website</button></div>'
        '<p class="note" id="consent-status" role="status"></p></div>')


@router.get(sites.CONNECT_PATH, response_class=HTMLResponse)
async def connect_page(request: Request) -> HTMLResponse:
    status = 200
    try:
        if not auth.enabled():
            raise sites.SiteError(agent_api.KEY_CHECK_OFF)
        body = _consent(sites.ask(request.query_params.multi_items(), str(request.base_url).rstrip("/")))
    except sites.SiteError as exc:
        status, body = 400, f'<div class="page"><p>{_e(exc)}</p><p>The website got nothing. You can close this page.</p></div>'
    page = _page(frame("Connect a website", "settings", body, ("sites.js",)))      # with frame-ancestors 'none'
    page.status_code = status
    page.headers.update({"Referrer-Policy": "no-referrer", "Cross-Origin-Opener-Policy": "same-origin"})
    return page


@router.get("/ui/api/sites")
def site_list(request: Request) -> JSONResponse:
    return JSONResponse({"sites": sites.listing(), "url": _url(request), "model": sites.MODEL}, headers=NO_STORE)


def _url(request: Request) -> str:
    return f"http://127.0.0.1:{(request.scope.get('server') or ('', auth.UI_PORT))[1]}/v1"


@router.post("/ui/api/sites/{action}")
async def site_action(action: str, request: Request) -> JSONResponse:
    if action not in ("allow", "remove", "answer"):
        return agent_api._error(f"unknown action: {action}", 404)
    if denied := agent_api._changes_refused(request):
        return denied
    body = await _body(request)
    address = str(body.get("address") or "")
    try:
        if action == "answer":
            return JSONResponse({"ok": True, "location": sites.answer(str(body.get("id") or ""), body.get("yes") is True)}, headers=NO_STORE)
        if action == "remove":
            await asyncio.to_thread(sites.remove, address)
            return JSONResponse({"ok": True}, headers=NO_STORE)
        origin, key = await asyncio.to_thread(sites.allow, address)
        return JSONResponse({"ok": True, "origin": origin, "key": key, "url": _url(request), "model": sites.MODEL}, headers=NO_STORE)
    except sites.SiteError as exc:
        return agent_api._error(str(exc), 400)
    except OSError as exc:
        return agent_api._error(f"The change was not saved. Try again. (Details: {exc})", 409)
