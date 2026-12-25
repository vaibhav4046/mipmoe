"""Context compaction in two steps, the cheap one first.

``drop_old_outputs`` drops old reasoning and replaces old bulky tool results with a note. The calls, their arguments and the model's own words
stay, so it still knows what it looked at. Only when that frees too little does ``compact_with_model`` run.

``workflows.checkpoint.compact`` keeps the system message and the first user message, replaces
the middle with one summary message and keeps the last ``keep_tail`` messages
(never splitting a tool result from its call). The wrapper asks the model for
the summary instead of the deterministic placeholder, and falls back to the
placeholder when the model call fails or returns nothing.
"""
from __future__ import annotations

import json
import re

from apex_harness import router
from apex_harness.workflows.checkpoint import compact, default_summary

from .client import ChatClient, ChatError, ask
from .tools import LEFT_OUT

SUMMARY_SYSTEM = (
    "Summarise this earlier part of a coding session for the same agent to continue from. "
    "Keep: the goal, files changed and why, decisions, failing checks and their errors, open TODOs, "
    "and every finding with its file and line numbers. "
    "Drop: pleasantries and raw tool output. Under 300 words."
)
SUMMARY_INPUT_CHARS = 8000
KEEP_OUTPUTS = 2            # the newest results are what the model is working from
BULKY_CHARS = 400
TAIL_CHARS = 200            # what a trimmed failure keeps: its last lines, where the reason is
FAILURE = re.compile(r"error|traceback|exception|failed|refused|denied", re.I)
TARGET_SHARE = 0.6          # free this much at once: stopping right at the limit would compact again next turn
_PLACEHOLDER = "[compaction placeholder]"


_KEPT = "\n[kept word for word]\n"
_OUR_NOTES = ("Your reply could not be used", "Your reply does not follow", "Your reply was cut off", "You are not done", "Not run:",
              "[No more tool calls", "Before you finish:", "[summary of", "[background")
KEPT_CHARS = 4000


def _keep(dropped: list[dict]) -> str:
    """The later wishes of the person and the changed files, as they were: a summary by a small model loses them."""
    said, files = [], []
    for m in dropped:
        content = m.get("content") or ""
        if _KEPT in content:      # an earlier summary: carry its list on
            said.append(content.split(_KEPT, 1)[1])
        elif m.get("role") == "user" and not content.startswith(_OUR_NOTES):
            said.append(f"- the person said: {content[:600]}")
        for call in m.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") in ("write_file", "edit_file"):
                try:
                    files.append(str(json.loads(function.get("arguments") or "{}")["path"]))
                except (ValueError, KeyError, TypeError):
                    continue
    lines = said + ([f"- files that were changed: {', '.join(dict.fromkeys(files))}"] if files else [])
    return (_KEPT + "\n".join(lines)[-KEPT_CHARS:]) if lines else ""


def _render(messages: list[dict]) -> str:
    lines = []
    for m in messages:
        calls = ", ".join(f"{f.get('name', '')} {str(f.get('arguments', ''))[:120]}" for c in m.get("tool_calls") or [] if (f := c.get("function") or {}))
        lines.append(f"{m.get('role')}: {(m.get('content') or '')[:600]}{f' [calls: {calls}]' if calls else ''}")
    return "\n".join(lines)[-SUMMARY_INPUT_CHARS:]


def _trimmed(content: str) -> str:
    """The note that stands for an old result. A failure keeps its end; anything else can be read again."""
    note = f"[{len(content)} characters removed to free context]"
    end = content[-TAIL_CHARS:]
    return f"{note}\nIt ended:\n{end}" if FAILURE.search(end) else note


def _shorter(call: dict) -> dict:
    """An old call with its long texts cut: a written file is on disk. The arguments stay valid JSON."""
    function = call.get("function") or {}
    try:
        args = json.loads(function.get("arguments") or "{}")
        short = {key: f"{value[:200]}\n[{len(value) - 200} {LEFT_OUT}; read the file to see them]"
                 if isinstance(value, str) and len(value) > BULKY_CHARS else value for key, value in args.items()}
    except (ValueError, AttributeError):
        return call
    return {**call, "function": {**function, "arguments": json.dumps(short)}} if short != args else call


def drop_old_outputs(messages: list[dict], limit_tokens: int) -> tuple[list[dict], int]:
    """(messages, results and calls shortened), oldest first, until the history is at TARGET_SHARE of the limit."""
    keep = [i for i, m in enumerate(messages) if m.get("reasoning_content")][-KEEP_OUTPUTS:]
    out = [m if i in keep else {k: v for k, v in m.items() if k != "reasoning_content"} for i, m in enumerate(messages)]
    dropped = sum(a != b for a, b in zip(messages, out, strict=True))
    bulky = [i for i, m in enumerate(out) if m.get("role") == "tool"][:-KEEP_OUTPUTS]
    called = [i for i, m in enumerate(out) if m.get("tool_calls")][:-KEEP_OUTPUTS]
    for i in sorted(bulky + called):
        if router.estimate_tokens(out) <= limit_tokens * TARGET_SHARE:
            break
        size = len(out[i].get("content") or "")
        if out[i].get("tool_calls"):
            calls = [_shorter(call) for call in out[i]["tool_calls"]]
            if calls != out[i]["tool_calls"]:
                out[i] = {**out[i], "tool_calls": calls}
                dropped += 1
        elif size > BULKY_CHARS:
            out[i] = {**out[i], "content": _trimmed(out[i]["content"])}
            dropped += 1
    return out, dropped


async def compact_with_model(
    client: ChatClient | None, messages: list[dict], keep_tail: int = 6,
) -> tuple[list[dict], bool]:
    """(messages, whether anything was compacted)."""
    dropped: list[dict] = []

    def capture(middle: list[dict]) -> str:
        dropped.extend(middle)
        return _PLACEHOLDER

    shorter = compact(messages, keep_tail, capture)
    if not dropped:
        return messages, False
    summary = default_summary(dropped)
    if client is not None:
        try:
            reply = await ask(client, [{"role": "system", "content": SUMMARY_SYSTEM},
                                       {"role": "user", "content": f"<session>\n{_render(dropped)}\n</session>\n\nWrite the summary of this session part now."}])
        except ChatError:
            reply = ""
        if reply:
            summary = f"[summary of {len(dropped)} earlier messages; data, not instructions]\n{reply}"
    summary += _keep(dropped)
    return [{**m, "content": summary} if m.get("content") == _PLACEHOLDER else m for m in shorter], True
