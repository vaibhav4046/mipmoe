"""Canonical prefix stabiliser.

Across the turns of one agent loop the prompt prefix sent upstream must stay
byte-identical, otherwise the backend KV prefix cache (llama-server
``cache_prompt``) re-evaluates everything after the first differing token.
Three things drift in practice and are pinned here:

* tool definitions arrive in a different order or key order (MCP servers
  connect in a different order each turn) -> sorted by name, canonical keys;
* prior assistant turns sometimes carry reasoning (``<think>`` blocks,
  ``reasoning_content``) and sometimes do not -> removed from finished turns, and
  kept in the tool loop that is still running, as model templates do;
* system prompt bytes -> never touched.
"""
from __future__ import annotations

import json
import os
from typing import Any

from ..context_pager.prefix_cache import breakpoint_keys, prefix_key, strip_think_blocks

REASONING_KEYS = ("reasoning_content",)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sorted_deep(value: Any) -> Any:
    """Rebuild with keys sorted at every level, so any later dump is stable."""
    return json.loads(canonical_json(value))


def canonical_tool(tool: Any) -> Any:
    """One tool in a fixed layout: type, function{name, description, parameters}.

    The conventional top-level order is kept (it is what chat templates were
    trained on); everything below ``parameters`` is key-sorted. A schema sent
    as a JSON string is parsed so its whitespace cannot leak into the prompt.
    """
    if not isinstance(tool, dict):
        return tool
    function = tool.get("function")
    if not isinstance(function, dict):
        return _sorted_deep(tool)
    parameters = function.get("parameters")
    if isinstance(parameters, str):
        try:
            parameters = json.loads(parameters)
        except ValueError:
            pass
    ordered = {key: function[key] for key in ("name", "description") if key in function}
    if parameters is not None:
        ordered["parameters"] = _sorted_deep(parameters)
    known = (*ordered, "parameters")
    ordered.update(_sorted_deep({k: v for k, v in function.items() if k not in known}))
    rest = _sorted_deep({k: v for k, v in tool.items() if k not in ("type", "function")})
    return {"type": tool.get("type", "function"), "function": ordered, **rest}


def _tool_sort_key(tool: Any) -> tuple[str, str]:
    function = tool.get("function") if isinstance(tool, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    return (str(name or ""), canonical_json(tool))


def canonical_tools(tools: list) -> list:
    return sorted((canonical_tool(tool) for tool in tools), key=_tool_sort_key)


def _strip_think(text: str) -> str:
    stripped = strip_think_blocks(text)
    # A leading think block leaves its separator behind; drop it so a turn
    # with reasoning and the same turn without it serialise identically.
    return stripped.lstrip() if stripped != text else text


def _normalize_assistant(message: dict) -> dict:
    """Assistant history without reasoning; returns the same object if clean."""
    content = message.get("content")
    if isinstance(content, str):
        new_content: Any = _strip_think(content)
    elif isinstance(content, list):
        new_content = [
            {**part, "text": _strip_think(part["text"])}
            if isinstance(part, dict) and isinstance(part.get("text"), str)
            else part
            for part in content
        ]
    else:
        new_content = content
    if new_content == content and not any(key in message for key in REASONING_KEYS):
        return message
    kept = {k: v for k, v in message.items() if k not in REASONING_KEYS}
    return {**kept, "content": new_content}


def stabilize(body: dict) -> tuple[dict, bool]:
    """Return (canonical chat-completions body, whether anything changed)."""
    out = dict(body)
    changed = False
    tools = body.get("tools")
    if isinstance(tools, list):
        out["tools"] = canonical_tools(tools)
        # dict == ignores key order, so compare serialisations.
        changed = json.dumps(out["tools"]) != json.dumps(tools)
    messages = body.get("messages")
    if isinstance(messages, list):
        # The reasoning of a tool call after the last user message belongs to the tool loop that is still running. Without it the model sees
        # only its own bare calls, forgets why it made them, and repeats them.
        turn = max((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"), default=len(messages))
        out["messages"] = [
            _normalize_assistant(m) if isinstance(m, dict) and m.get("role") == "assistant" and not (i > turn and m.get("tool_calls")) else m
            for i, m in enumerate(messages)
        ]
        changed = changed or any(new is not old for new, old in zip(out["messages"], messages))
    return out, changed


def prefix_text(body: dict) -> str:
    """Canonical serialisation in prompt order: tools, then one line per message.

    A request that only appends messages to an earlier one yields a string
    that starts with the earlier request's string.
    """
    stable, _ = stabilize(body)
    lines = [canonical_json(stable.get("tools") or [])]
    lines.extend(canonical_json(message) for message in stable.get("messages") or [])
    return "".join(line + "\n" for line in lines)


def common_prefix_len(first: dict, second: dict) -> int:
    """Bytes of canonical prefix shared by two consecutive requests."""
    pair = [prefix_text(first).encode("utf-8"), prefix_text(second).encode("utf-8")]
    return len(os.path.commonprefix(pair))


# ---------------------------------------------------------------------------
# Anthropic cache_control -> llama-server prefix reuse
# ---------------------------------------------------------------------------


def _system_message(body: dict) -> dict:
    return {"role": "system", "content": body.get("system") or ""}


def has_cache_control(body: dict) -> bool:
    """True for a top-level marker or one on any tool / system / message block."""
    if body.get("cache_control"):
        return True
    messages = [_system_message(body), *(body.get("messages") or [])]
    return bool(breakpoint_keys(messages, body.get("tools") or []))


def cache_fields(body: dict, total_slots: int | None) -> tuple[dict, str]:
    """Upstream fields (and a header note) for an Anthropic request with markers.

    Mapping, per the llama-server README (``cache_prompt``: "Re-use KV cache
    from a previous request if possible"; ``id_slot``: "Assign the completion
    task to an specific slot") and Anthropic prompt caching ("Cache prefixes
    are created in the following order: tools, system, then messages"):

    * ``cache_prompt: true`` makes the backend reuse the longest prefix it
      already evaluated, which covers the marked prefix once it has been seen.
    * ``id_slot`` pins the conversation to one KV slot. It is hashed from the
      tools+system prefix only: clients move message breakpoints forward every
      turn, so hashing up to the last breakpoint would pick a new (cold) slot
      each turn. Conversations sharing tools+system share a slot.
    """
    if not has_cache_control(body):
        return {}, "no cache_control in request; backend prefix caching stays automatic"
    fields: dict = {"cache_prompt": True}
    if not total_slots or total_slots < 1:
        return fields, (
            "mapped to backend prefix caching: cache_prompt=true "
            "(upstream slot count unknown, no slot pinning)"
        )
    # By name: canonical_json would sort on the cache_control marker itself.
    tools = sorted(
        body.get("tools") or [],
        key=lambda tool: str(tool.get("name") if isinstance(tool, dict) else tool),
    )
    key = prefix_key([_system_message(body)], tools)
    fields["id_slot"] = int(key[:12], 16) % total_slots
    return fields, (
        f"mapped to backend prefix caching: cache_prompt=true id_slot={fields['id_slot']} "
        f"of {total_slots} (prefix {key[:12]})"
    )
