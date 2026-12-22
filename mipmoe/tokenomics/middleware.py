"""ASGI middleware feeding the tracker from real gateway responses."""
from __future__ import annotations

import json
import time

from .tracker import TRACKER, Tracker, usage_tokens

TRACKED_PATHS = frozenset(
    {"/v1/chat/completions", "/v1/messages", "/v1/responses", "/api/chat", "/api/generate"}
)
TAIL_BYTES = 256 * 1024


def parse_usage(tail: bytes) -> tuple[int | None, int | None]:
    """Last (prompt, completion) usage found in a JSON body, SSE stream or NDJSON tail."""
    prompt = completion = None
    try:
        candidates = [json.loads(tail)]
    except ValueError:
        candidates = []
        for line in tail.decode("utf-8", "replace").splitlines():
            line = line.strip().removeprefix("data:").strip()
            if line.startswith("{"):
                try:
                    candidates.append(json.loads(line))
                except ValueError:
                    continue  # first line of a truncated tail
    for item in candidates:
        if not isinstance(item, dict):
            continue
        for obj in (item, item.get("response"), item.get("message")):
            if isinstance(obj, dict):
                p, c = usage_tokens(obj)
                prompt = p if p is not None else prompt
                completion = c if c is not None else completion
    return prompt, completion


class TokenomicsMiddleware:
    def __init__(self, app, tracker: Tracker | None = None) -> None:
        self.app = app
        self.tracker = tracker or TRACKER

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] not in TRACKED_PATHS:
            return await self.app(scope, receive, send)
        token = self.tracker.begin()
        started = time.monotonic()
        state = {"ttft": None, "tail": b"", "ok": True}

        async def watch(message):
            if message["type"] == "http.response.start":
                state["ok"] = message["status"] < 400
            elif message["type"] == "http.response.body" and message.get("body"):
                if state["ttft"] is None:
                    state["ttft"] = time.monotonic() - started
                state["tail"] = (state["tail"] + message["body"])[-TAIL_BYTES:]
            await send(message)

        try:
            await self.app(scope, receive, watch)
        finally:
            prompt, completion = parse_usage(state["tail"]) if state["ok"] else (None, None)
            streaming = state["tail"].lstrip().startswith((b"data:", b"event:"))
            self.tracker.end(token, state["ttft"] if streaming else None, completion, prompt)
