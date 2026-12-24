"""Request/response hygiene reused from proxy_middleware, applied to agent loops."""
from __future__ import annotations

import json

from ..proxy_middleware import prefix, repair


def stabilize_request(body: dict) -> dict:
    """Canonical request: tool definitions sorted, assistant ``<think>`` text normalised."""
    return prefix.stabilize(body)[0]


def prefix_key(body: dict) -> str:
    """Think-invariant, key-order-invariant serialisation of the cacheable prefix."""
    return prefix.prefix_text(body)


def shield_message(message: dict, tools: list | None, strict: bool, notes: list[str], truncated: bool = False) -> dict:
    """Repair the tool calls of one assistant message; unusable calls become a note.

    A call that cannot be repaired is dropped from the message and recorded in
    ``notes`` so the loop never executes an arguments blob it could not parse.
    """
    calls = message.get("tool_calls")
    if not calls:
        return message
    flat = [
        {"id": c.get("id"), "name": (c.get("function") or {}).get("name"),
         "arguments": (c.get("function") or {}).get("arguments")}
        for c in calls
    ]
    kept = []
    for original, result in zip(calls, repair.shield_calls(flat, tools, truncated=truncated, strict_schema=strict), strict=True):
        if result.error:
            notes.append(result.error)
            continue
        kept.append({**original, "function": {"name": result.name, "arguments": result.arguments}})
    fixed = {k: v for k, v in message.items() if k != "tool_calls"}
    if kept:
        fixed["tool_calls"] = kept
    return fixed


def repair_text_json(text: str):
    """JSON repair shield for model output; returns (value, repairs). Raises RepairError."""
    value, repairs = repair.repair_json(text)
    return json.loads(json.dumps(value)), repairs
