"""Chat client contract and reply parsing.

A chat client is any ``async (payload: dict) -> dict`` callable that takes an
OpenAI chat-completions request body and returns the response body. The agent
never talks to a model any other way, so tests inject a fake and production
passes ``HttpChatClient``.
"""
from __future__ import annotations

import json
import os
from collections.abc import Awaitable, Callable
from typing import Any

from mipmoe.context_pager.prefix_cache import strip_think_blocks

ChatClient = Callable[[dict], Awaitable[dict]]
DEFAULT_GATEWAY_URL = "http://127.0.0.1:8081/v1"
ENGINE_URL = "http://127.0.0.1:8080/v1"      # `mipmoe serve` without --port
DEFAULT_TIMEOUT_S = 1800.0


class ChatError(RuntimeError):
    """The model endpoint failed or returned something that is not a completion."""


class HttpChatClient:
    """Chat client for an OpenAI-compatible endpoint (the MipMoE gateway by default)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str = "mipmoe",
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self.base_url = (
            base_url or os.environ.get("MIPMOE_GATEWAY_URL", DEFAULT_GATEWAY_URL)
        ).rstrip("/")
        self.model = model
        self.timeout = timeout
        self.on_stream: Callable[[str, str], None] | None = None    # ("text", piece) and ("tool", name) as they arrive

    async def __call__(self, payload: dict) -> dict:
        import httpx

        headers = {}
        api_key = os.environ.get("MIPMOE_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body = {"model": self.model, "stream": False, **payload}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as http:
                if self.on_stream and payload.get("tools"):     # a summary request has no tools and is not shown
                    return await self._stream(http, {**body, "stream": True}, headers)
                response = await http.post(
                    f"{self.base_url}/chat/completions", json=body, headers=headers
                )
        except httpx.HTTPError as exc:
            raise ChatError(f"{self.base_url}: {type(exc).__name__}: {exc}") from exc
        if response.status_code != 200:
            raise ChatError(f"{self.base_url}: HTTP {response.status_code}: {response.text[:300]}")
        return response.json()


    async def _stream(self, http: Any, body: dict, headers: dict) -> dict:
        """Read server-sent events into one completion, reporting each piece to ``on_stream``."""
        text: list[str] = []
        calls: dict[int, dict] = {}
        async with http.stream("POST", f"{self.base_url}/chat/completions", json=body, headers=headers) as response:
            if response.status_code != 200:
                error = (await response.aread()).decode("utf-8", "replace")
                raise ChatError(f"{self.base_url}: HTTP {response.status_code}: {error[:300]}")
            async for line in response.aiter_lines():
                data = line.removeprefix("data:").strip()
                if not line.startswith("data:") or data == "[DONE]":
                    continue
                try:
                    chunk = json.loads(data)
                except ValueError:
                    raise ChatError(f"{self.base_url}: unreadable stream event: {data[:200]}") from None
                if chunk.get("error"):
                    raise ChatError(f"{self.base_url}: {json.dumps(chunk['error'])[:300]}")
                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                if delta.get("content"):
                    text.append(delta["content"])
                    self.on_stream("text", delta["content"])
                for part in delta.get("tool_calls") or []:
                    call = calls.setdefault(part.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    function = part.get("function") or {}
                    call["id"] = part.get("id") or call["id"]
                    if function.get("name"):
                        call["function"]["name"] += function["name"]
                        self.on_stream("tool", function["name"])
                    call["function"]["arguments"] += function.get("arguments") or ""
        message = {"role": "assistant", "content": "".join(text), **({"tool_calls": [calls[i] for i in sorted(calls)]} if calls else {})}
        return {"choices": [{"message": message}]}


def find_local_server(urls: tuple[str, ...] = (DEFAULT_GATEWAY_URL, ENGINE_URL)) -> str | None:
    """The first local endpoint that answers its health check: the gateway, else an engine started by `mipmoe serve`."""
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
