"""Thinking-invariant prefix cache keys.

The cache normalizes a message prefix by removing `` thinking...</think>``
blocks from assistant history and dropping ``cache_control`` markers, then
keys entries by a stable hash of roles, content and tools. Anthropic cache
breakpoints map onto the same prefix keys.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import re
from typing import Any

CACHE_CONTROL = "cache_control"
_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL)
_OPEN_THINK_RE = re.compile(r"<think(?:ing)?>.*\Z", re.DOTALL)


def strip_think_blocks(text: str) -> str:
    """Remove think blocks, including an unclosed block at the end."""
    text = _THINK_RE.sub("", text)
    return _OPEN_THINK_RE.sub("", text)


def _strip_cache_control(value: Any) -> Any:
    if isinstance(value, list):
        return [_strip_cache_control(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _strip_cache_control(item)
            for key, item in value.items()
            if key != CACHE_CONTROL
        }
    return value


def normalize_messages(messages: list[dict]) -> list[dict]:
    """Keep only role/content and hide reasoning from assistant history."""
    normalized = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role == "assistant":
            if isinstance(content, str):
                content = strip_think_blocks(content)
            elif isinstance(content, list):
                content = [
                    {**block, "text": strip_think_blocks(block["text"])}
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                    else block
                    for block in content
                ]
        normalized.append({"role": role, "content": _strip_cache_control(content)})
    return normalized


def normalize_tools(tools: list[dict] | None) -> list[dict]:
    return [_strip_cache_control(tool) for tool in (tools or [])]


def prefix_key(messages: list[dict], tools: list[dict] | None = None) -> str:
    """Stable sha256 over the normalized prefix."""
    payload = {
        "messages": normalize_messages(messages),
        "tools": normalize_tools(tools),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _has_cache_control(message: dict) -> bool:
    content = message.get("content")
    if isinstance(content, list):
        return any(isinstance(block, dict) and CACHE_CONTROL in block for block in content)
    return isinstance(content, dict) and CACHE_CONTROL in content


def breakpoint_keys(messages: list[dict], tools: list[dict] | None = None) -> list[tuple[int, str]]:
    """Map cache_control breakpoints to (message index, prefix key) pairs.

    A breakpoint on the tools list is reported as index -1. The breakpoint
    marker itself is excluded from the key, so moving it does not change it.
    """
    keys: list[tuple[int, str]] = []
    if tools and any(isinstance(tool, dict) and CACHE_CONTROL in tool for tool in tools):
        keys.append((-1, prefix_key([], tools)))
    for i, message in enumerate(messages):
        if _has_cache_control(message):
            keys.append((i, prefix_key(messages[: i + 1], tools)))
    return keys


class PrefixCache:
    """LRU cache keyed by normalized prefix hashes."""

    def __init__(self, max_entries: int = 64):
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._entries: OrderedDict[str, Any] = OrderedDict()

    def get(self, key: str, default: Any = None) -> Any:
        if key not in self._entries:
            return default
        self._entries.move_to_end(key)
        return self._entries[key]

    def put(self, key: str, value: Any) -> str:
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = value
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return key

    def key_for(self, messages: list[dict], tools: list[dict] | None = None) -> str:
        return prefix_key(messages, tools)

    def get_prefix(self, messages: list[dict], tools: list[dict] | None = None) -> Any:
        return self.get(prefix_key(messages, tools))

    def put_prefix(
        self, messages: list[dict], tools: list[dict] | None = None, value: Any = None
    ) -> str:
        return self.put(prefix_key(messages, tools), value)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def keys(self) -> list[str]:
        return list(self._entries)
