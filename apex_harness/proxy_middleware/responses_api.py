"""OpenAI Responses API <-> chat-completions translation (pure functions).

Shapes follow the OpenAI Responses reference (input items ``message`` /
``function_call`` / ``function_call_output``; output items ``message`` with
``output_text`` parts and ``function_call`` with ``call_id``/``name``/
``arguments``) and the event set Codex CLI consumes in
``codex-rs/codex-api/src/sse/responses.rs``: it needs ``response.created``,
``response.output_item.added`` / ``.done``, ``response.output_text.delta``,
``response.reasoning_text.delta`` and a terminal event
(``response.completed`` / ``.incomplete`` / ``.failed``); it ignores
``response.function_call_arguments.*`` and takes the call from
``output_item.done``, so emitting a tool call only once it is complete and
repaired loses nothing. Event field names match llama-server's own
``/v1/responses`` implementation (``tools/server/server-task.cpp``).
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, Callable

TEXT_PART_TYPES = ("input_text", "output_text", "text")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def _part_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(
        str(part.get("text", ""))
        for part in content
        if isinstance(part, dict) and part.get("type") in TEXT_PART_TYPES
    )


def _chat_content(content: Any) -> Any:
    """Plain text, or chat-completions parts when the item carries images."""
    if not isinstance(content, list) or not any(
        isinstance(part, dict) and part.get("type") == "input_image" for part in content
    ):
        return _part_text(content)
    parts: list[dict] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in TEXT_PART_TYPES:
            parts.append({"type": "text", "text": str(part.get("text", ""))})
        elif part.get("type") == "input_image" and part.get("image_url"):
            parts.append({"type": "image_url", "image_url": {"url": part["image_url"]}})
    return parts


def _tool_choice(choice: Any) -> Any:
    if isinstance(choice, dict) and choice.get("type") == "function" and choice.get("name"):
        return {"type": "function", "function": {"name": choice["name"]}}
    return choice


def to_chat_request(
    body: dict, resolve_model: Callable[[str], str] = lambda model: model
) -> tuple[dict, list[str]]:
    """Return (chat-completions payload, things with no chat equivalent)."""
    dropped: list[str] = []
    system = [body["instructions"]] if isinstance(body.get("instructions"), str) and body["instructions"] else []
    messages: list[dict] = []
    items = body.get("input")
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    for item in items or []:
        if not isinstance(item, dict):
            continue
        kind = item.get("type") or ("message" if "role" in item else "")
        if kind == "message":
            role = str(item.get("role") or "user")
            if role in ("system", "developer"):
                if not messages:
                    system.append(_part_text(item.get("content")))
                    continue
                role = "user"  # chat templates reject a system turn after the first
            messages.append({"role": role, "content": _chat_content(item.get("content"))})
        elif kind == "function_call":
            call = {
                "id": str(item.get("call_id") or item.get("id") or ""),
                "type": "function",
                "function": {
                    "name": str(item.get("name") or ""),
                    "arguments": item.get("arguments") or "{}",
                },
            }
            if messages and messages[-1]["role"] == "assistant":
                last = messages[-1]
                messages[-1] = {**last, "tool_calls": [*last.get("tool_calls", []), call]}
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        elif kind == "function_call_output":
            output = item.get("output")
            text = output if isinstance(output, str) else _part_text(output) or json.dumps(output)
            messages.append(
                {"role": "tool", "tool_call_id": str(item.get("call_id") or ""), "content": text}
            )
        elif kind != "reasoning":  # reasoning items are opaque to a local backend
            dropped.append(f"input:{kind or 'unknown'}")

    tools: list[dict] = []
    for tool in body.get("tools") or []:
        if isinstance(tool, dict) and tool.get("type") == "function" and tool.get("name"):
            function = {"name": tool["name"], "description": tool.get("description") or ""}
            function["parameters"] = tool.get("parameters") or {"type": "object", "properties": {}}
            tools.append({"type": "function", "function": function})
        else:
            dropped.append(f"tool:{tool.get('type') if isinstance(tool, dict) else 'unknown'}")

    if system:
        messages.insert(0, {"role": "system", "content": "\n\n".join(system)})
    payload: dict = {
        "model": resolve_model(str(body.get("model", ""))),
        "messages": messages,
        "stream": bool(body.get("stream", False)),
    }
    if payload["stream"]:
        payload["stream_options"] = {"include_usage": True}
    if tools:
        payload["tools"] = tools
        for key in ("tool_choice", "parallel_tool_calls"):
            if body.get(key) is not None:
                payload[key] = _tool_choice(body[key])
    for source, target in (
        ("max_output_tokens", "max_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
    ):
        if body.get(source) is not None:
            payload[target] = body[source]
    return payload, dropped


# ---------------------------------------------------------------------------
# Output items
# ---------------------------------------------------------------------------


def usage_of(usage: dict | None) -> dict | None:
    """Responses usage from upstream chat usage; None when the upstream sent none."""
    if not usage:
        return None
    prompt = int(usage.get("prompt_tokens", 0))
    completion = int(usage.get("completion_tokens", 0))
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    return {
        "input_tokens": prompt,
        "input_tokens_details": {"cached_tokens": int(cached or 0)},
        "output_tokens": completion,
        "output_tokens_details": {"reasoning_tokens": int(reasoning or 0)},
        "total_tokens": prompt + completion,
    }


def message_item(item_id: str, text: str | None, status: str = "completed") -> dict:
    content = [] if text is None else [{"type": "output_text", "text": text, "annotations": []}]
    return {"id": item_id, "type": "message", "role": "assistant", "status": status, "content": content}


def reasoning_item(item_id: str, text: str | None) -> dict:
    item: dict = {"id": item_id, "type": "reasoning", "summary": []}
    if text is not None:
        item["content"] = [{"type": "reasoning_text", "text": text}]
    return item


def function_call_item(item_id: str, call: dict, status: str = "completed") -> dict:
    return {
        "id": item_id,
        "type": "function_call",
        "call_id": call.get("id") or item_id.replace("fc_", "call_", 1),
        "name": call.get("name", ""),
        "arguments": call.get("arguments", "") if status == "completed" else "",
        "status": status,
    }


def response_object(
    response_id: str,
    model: str,
    created_at: int,
    output: list[dict],
    status: str,
    usage: dict | None = None,
    error: dict | None = None,
) -> dict:
    incomplete = {"reason": "max_output_tokens"} if status == "incomplete" else None
    return {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "model": model,
        "output": output,
        "usage": usage,
        "incomplete_details": incomplete,
        "error": error,
    }


def _status(finish_reason: str | None) -> str:
    return "incomplete" if finish_reason == "length" else "completed"


def chat_to_response(data: dict, requested_model: str) -> dict:
    """Translate a non-stream chat completion into a Response object."""
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    output: list[dict] = []
    if message.get("reasoning_content"):
        output.append(reasoning_item(_new_id("rs"), str(message["reasoning_content"])))
    text = message.get("content")
    if text:
        output.append(message_item(_new_id("msg"), _part_text(text)))
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        flat = {"id": call.get("id", ""), "name": function.get("name", ""), "arguments": function.get("arguments") or "{}"}
        output.append(function_call_item(_new_id("fc"), flat))
    return response_object(
        _new_id("resp"),
        requested_model,
        int(time.time()),
        output,
        _status(choice.get("finish_reason")),
        usage_of(data.get("usage")),
    )


class ResponseStream:
    """Builds the SSE event sequence for one streamed response (no I/O)."""

    def __init__(self, model: str) -> None:
        self.id = _new_id("resp")
        self.model = model
        self.created_at = int(time.time())
        self._sequence = 0
        self._output: list[dict] = []
        self._open: tuple[str, str] | None = None  # (kind, item id)
        self._text: list[str] = []

    def _event(self, kind: str, **fields: Any) -> str:
        data = {"type": kind, "sequence_number": self._sequence, **fields}
        self._sequence += 1
        return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    def _response(self, status: str, usage: dict | None = None, error: dict | None = None) -> dict:
        return response_object(
            self.id, self.model, self.created_at, list(self._output), status, usage, error
        )

    def start(self) -> str:
        response = self._response("in_progress")
        return self._event("response.created", response=response) + self._event(
            "response.in_progress", response=response
        )

    def _delta(self, kind: str, text: str) -> str:
        events = ""
        if self._open is None or self._open[0] != kind:
            events += self._close()
            prefix, added = ("rs", reasoning_item) if kind == "reasoning" else ("msg", message_item)
            item_id = _new_id(prefix)
            self._open = (kind, item_id)
            item = added(item_id, None) if kind == "reasoning" else added(item_id, None, "in_progress")
            events += self._event("response.output_item.added", output_index=len(self._output), item=item)
            if kind == "text":
                part = {"type": "output_text", "text": "", "annotations": []}
                events += self._event(
                    "response.content_part.added",
                    item_id=item_id, output_index=len(self._output), content_index=0, part=part,
                )
        self._text.append(text)
        name = "response.reasoning_text.delta" if kind == "reasoning" else "response.output_text.delta"
        return events + self._event(
            name, item_id=self._open[1], output_index=len(self._output), content_index=0, delta=text
        )

    def reasoning_delta(self, text: str) -> str:
        return self._delta("reasoning", text)

    def text_delta(self, text: str) -> str:
        return self._delta("text", text)

    def _close(self) -> str:
        if self._open is None:
            return ""
        kind, item_id = self._open
        text = "".join(self._text)
        where = {"item_id": item_id, "output_index": len(self._output), "content_index": 0}
        if kind == "reasoning":
            item = reasoning_item(item_id, text)
            events = self._event("response.reasoning_text.done", text=text, **where)
        else:
            item = message_item(item_id, text)
            events = self._event("response.output_text.done", text=text, **where)
            events += self._event("response.content_part.done", part=item["content"][0], **where)
        events += self._event("response.output_item.done", output_index=len(self._output), item=item)
        self._output.append(item)
        self._open, self._text = None, []
        return events

    def finish(self, calls: list[dict], finish_reason: str | None, usage: dict | None) -> str:
        events = self._close()
        for call in calls:
            item_id = _new_id("fc")
            index = len(self._output)
            item = function_call_item(item_id, call)
            pending = {**item, "arguments": "", "status": "in_progress"}
            events += self._event("response.output_item.added", output_index=index, item=pending)
            events += self._event(
                "response.function_call_arguments.delta",
                item_id=item_id, output_index=index, delta=item["arguments"],
            )
            events += self._event(
                "response.function_call_arguments.done",
                item_id=item_id, output_index=index, arguments=item["arguments"],
            )
            events += self._event("response.output_item.done", output_index=index, item=item)
            self._output.append(item)
        status = _status(finish_reason)
        return events + self._event(
            f"response.{status}", response=self._response(status, usage_of(usage))
        )

    def fail(self, message: str, code: str = "server_error") -> str:
        error = {"code": code, "message": message}
        return self._event("response.failed", response=self._response("failed", error=error))
