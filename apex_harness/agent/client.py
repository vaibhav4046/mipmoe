"""Chat client contract and reply parsing.

A chat client is any ``async (payload: dict) -> dict`` callable that takes an
OpenAI chat-completions request body and returns the response body. The agent
never talks to a model any other way, so tests inject a fake and production
passes ``HttpChatClient``.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

from apex_harness import auth, offline
from apex_harness.context_pager.prefix_cache import strip_think_blocks

ChatClient = Callable[[dict], Awaitable[dict]]
DEFAULT_GATEWAY_URL = "http://127.0.0.1:8081/v1"
ENGINE_URL = "http://127.0.0.1:8080/v1"      # `apex serve` without --port
DEFAULT_TIMEOUT_S = 1800.0


REPEATED_LINES, REPEATED_LENGTH = 6, 40
# A piece of 2 to 100 characters with a letter in it, six or more times in a row: "now now now", "They gazed. They smiled."
_UNIT = re.compile(r"((?=[^\n]{0,30}[^\W\d_])[\s\S]{2,100}?)\1{5,}")
REPEATED_RUN, LOOKED_AT, CHECK_EVERY = 200, 1500, 200


def repeats_itself(text: str) -> bool:
    """The same long line again and again, or the same words in a row at the end, outside code blocks: a reply that goes in circles.

    ponytail: a loop inside a code block or one that never says the same thing twice is not seen; the length limit ends it.
    """
    prose = re.sub(r"```.*?(?:```|\Z)", "", text, flags=re.S)
    lines = Counter(line.strip() for line in prose.split("\n") if len(line.strip()) >= REPEATED_LENGTH)
    return max(lines.values(), default=0) >= REPEATED_LINES or any(len(run[0]) >= REPEATED_RUN for run in _UNIT.finditer(prose[-LOOKED_AT:]))


class ChatError(RuntimeError):
    """The model endpoint failed or returned something that is not a completion."""

    retry = False      # True: a dropped or refused request, which the same request may pass a moment later


class HttpChatClient:
    """Chat client for an OpenAI-compatible endpoint (the Apex gateway by default)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str = "apex",
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self.base_url = (
            base_url or os.environ.get("APEX_GATEWAY_URL", DEFAULT_GATEWAY_URL)
        ).rstrip("/")
        self.model = model
        self.timeout = timeout
        self.on_stream: Callable[[str, str], None] | None = None    # ("text", piece), ("think", piece) and ("tool", name) as they arrive
        self.on_timings: Callable[[dict], None] | None = None       # the engine's own counts, after each reply

    async def __call__(self, payload: dict) -> dict:
        import httpx

        try:
            offline.check(urlsplit(self.base_url).hostname)     # asked here too: the async libraries lose the reason
            options = auth.chat_options(self.base_url)
        except (auth.AuthError, offline.OfflineError) as exc:
            raise ChatError(str(exc)) from exc
        body = {"model": self.model, "stream": False, **payload}
        try:
            async with httpx.AsyncClient(timeout=self.timeout, **options) as http:
                if self.on_stream and payload.get("tools"):     # a summary request has no tools and is not shown
                    return await self._stream(http, {**body, "stream": True})
                response = await http.post(f"{self.base_url}/chat/completions", json=body)
        except httpx.HTTPError as exc:
            error = ChatError(f"{self.base_url}: {type(exc).__name__}: {exc}")
            error.retry = isinstance(exc, (httpx.ConnectError, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError))
            raise error from exc
        if response.status_code != 200:
            raise self._refused(response.status_code, response.text)
        try:
            reply = response.json()
        except ValueError:
            raise ChatError(f"{self.base_url}: the reply is not JSON: {response.text[:200]}") from None
        self._count(reply)
        return reply

    def _count(self, reply: Any) -> None:
        timings = reply.get("timings") if isinstance(reply, dict) else None
        if self.on_timings and isinstance(timings, dict):
            self.on_timings(timings)

    def _refused(self, status: int, detail: str) -> ChatError:
        hint = (" The server does not accept the key. If you made a new token, stop the engine and start it again. "
                "For a server of your own, set APEX_API_KEY to its key.") if status == 401 else ""
        error = ChatError(f"{self.base_url}: HTTP {status}: {detail[:300]}{hint}")
        error.retry = status == 429 or status >= 500
        return error

    async def _stream(self, http: Any, body: dict) -> dict:
        """Read server-sent events into one completion, reporting each piece to ``on_stream``."""
        text: list[str] = []
        reasoning: list[str] = []
        calls: dict[int, dict] = {}
        written = 0
        repeating = False
        unseen = {"content": 0, "reasoning_content": 0}      # characters since the last look for a loop
        finish, ended = None, False
        async with http.stream("POST", f"{self.base_url}/chat/completions", json=body) as response:
            if response.status_code != 200:
                error = (await response.aread()).decode("utf-8", "replace")
                raise self._refused(response.status_code, error)
            async for line in response.aiter_lines():
                data = line.removeprefix("data:").strip()
                ended = ended or data == "[DONE]"
                if not line.startswith("data:") or data == "[DONE]":
                    continue
                try:
                    chunk = json.loads(data)
                except ValueError:
                    raise ChatError(f"{self.base_url}: unreadable stream event: {data[:200]}") from None
                if chunk.get("error"):
                    raise ChatError(f"{self.base_url}: {json.dumps(chunk['error'])[:300]}")
                self._count(chunk)
                if isinstance(chunk.get("timings"), dict):
                    written = chunk["timings"].get("predicted_n") or 0
                finish = (chunk.get("choices") or [{}])[0].get("finish_reason") or finish
                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                if delta.get("content"):
                    text.append(delta["content"])
                    self.on_stream("text", delta["content"])
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                    self.on_stream("think", delta["reasoning_content"])
                for part in delta.get("tool_calls") or []:
                    call = calls.setdefault(part.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    function = part.get("function") or {}
                    call["id"] = part.get("id") or call["id"]
                    if function.get("name"):
                        call["function"]["name"] += function["name"]
                        self.on_stream("tool", function["name"])
                    call["function"]["arguments"] += function.get("arguments") or ""
                # prose and reasoning only: the content of a file in a call may repeat lines. Leaving here ends the reply.
                looked = False
                for kind, pieces in (("content", text), ("reasoning_content", reasoning)):
                    piece = delta.get(kind) or ""
                    unseen[kind] += len(piece)
                    if not calls and ("\n" in piece or unseen[kind] >= CHECK_EVERY):
                        unseen[kind] = 0
                        looked = looked or repeats_itself("".join(pieces))
                if looked:
                    repeating = True
                    break
        if not (finish or ended or repeating):
            finish = "length"      # the server stopped in the middle: a call may be half written
        message = {"role": "assistant", "content": "".join(text), **({"reasoning_content": "".join(reasoning)} if reasoning else {}),
                   **({"tool_calls": [calls[i] for i in sorted(calls)]} if calls else {}), **({"repeating": True} if repeating else {})}
        return {"choices": [{"message": message, **({"finish_reason": finish} if finish else {})}], **({"usage": {"completion_tokens": written}} if written else {})}


def find_local_server(urls: tuple[str, ...] = (DEFAULT_GATEWAY_URL, ENGINE_URL)) -> str | None:
    """The first local endpoint that answers its health check: the gateway, else an engine started by `apex serve`."""
    import httpx

    for url in urls:
        try:
            if httpx.get(url.removesuffix("/v1") + "/health", timeout=2.0).status_code == 200:
                return url
        except httpx.HTTPError:
            continue
    return None


def reply_message(response: Any) -> dict:
    """The assistant message of a chat-completions response."""
    try:
        message = response["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise ChatError("chat client returned no choices[0].message") from None
    if not isinstance(message, dict):
        raise ChatError("choices[0].message is not an object")
    if response["choices"][0].get("finish_reason") == "length":
        return {**message, "truncated": True}      # the reply stopped at the limit: a call in it may be half written
    return message


def reply_text(response: Any) -> str:
    """Assistant text with reasoning blocks removed."""
    content = reply_message(response).get("content")
    return strip_think_blocks(content).strip() if isinstance(content, str) else ""


async def ask(client: ChatClient, messages: list[dict], **params: Any) -> str:
    return reply_text(await client({"messages": messages, **params}))


def extract_json(text: str) -> Any:
    """First JSON object or array in a model reply, or None.

    Accepts a bare document, a fenced block, or JSON embedded in prose.
    """
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char in "{[":
            try:
                return decoder.raw_decode(text, start)[0]
            except ValueError:
                continue
    return None


async def delegate(run_many: Callable[[list[str]], Awaitable[list]], prompts: list[str]) -> list[dict]:
    """Fan prompts out through an injected ``run_many`` coroutine.

    ``run_many`` receives the prompts and must return one result per prompt, in
    order: either the reply text or a dict with ``text``/``content`` and an
    optional ``error``. Results are normalised to ``{"index", "text", "error"}``.
    """
    results = await run_many(list(prompts))
    if not isinstance(results, (list, tuple)) or len(results) != len(prompts):
        raise ChatError("run_many must return exactly one result per prompt")
    normalised = []
    for index, item in enumerate(results):
        if isinstance(item, str):
            text, error = item, None
        elif isinstance(item, dict):
            text = str(item.get("text") or item.get("content") or "")
            error = str(item["error"]) if item.get("error") else None
        else:
            text, error = "", f"unsupported result type: {type(item).__name__}"
        normalised.append({"index": index, "text": strip_think_blocks(text).strip(), "error": error})
    return normalised
