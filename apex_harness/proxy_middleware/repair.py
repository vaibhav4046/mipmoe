"""Tool-call and JSON repair shield.

Local quantised models emit tool calls that are almost right: fenced JSON,
trailing commas, Python-style quotes, a missing closing brace, a tool name
with a namespace prefix. Each repair here is applied only when exactly one
reading exists; anything else is reported as an error so the gateway can
answer in the caller's protocol instead of forwarding garbage.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass
from typing import Any

from .diffcheck import check_unified_diff, looks_like_unified_diff

_FENCE_RE = re.compile(r"\A\s*```[\w-]*[ \t]*\r?\n?(.*?)\r?\n?[ \t]*```\s*\Z", re.DOTALL)
_WORD_RE = re.compile(r"[A-Za-z_]+")
_PY_LITERALS = {"True": "true", "False": "false", "None": "null"}
_OPENERS = {"}": "{", "]": "["}
_CLOSERS = {"{": "}", "[": "]"}
_TRUNCATION_REPAIRS = frozenset({"truncated_string", "unbalanced_braces"})
NAME_MATCH_CUTOFF = 0.85  # mapping to the wrong tool is worse than an error


class RepairError(ValueError):
    """The text is not JSON and has no single unambiguous repair."""


def _read_string(text: str, start: int) -> tuple[str, int, bool]:
    """Read a quoted string at ``start``; return (json string, next index, closed)."""
    quote = text[start]
    parts: list[str] = []
    i = start + 1
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            if i + 1 >= len(text):
                break  # a lone trailing backslash is part of the truncation
            parts.append("'" if quote == "'" and text[i + 1] == "'" else text[i : i + 2])
            i += 2
        elif ch == quote:
            return '"' + "".join(parts) + '"', i + 1, True
        else:
            parts.append('\\"' if quote == "'" and ch == '"' else ch)
            i += 1
    return '"' + "".join(parts) + '"', len(text), False


def _rewrite(text: str) -> tuple[str, list[str]]:
    """Single pass over the text: quotes, literals, trailing commas, closers."""
    out: list[str] = []
    stack: list[str] = []
    repairs: list[str] = []

    def note(repair: str) -> None:
        if repair not in repairs:
            repairs.append(repair)

    def close(ch: str) -> None:
        if not stack or stack[-1] != _OPENERS[ch]:
            raise RepairError(f"unexpected {ch!r}: brackets do not nest")
        stack.pop()
        last = len(out) - 1
        while last >= 0 and out[last].isspace():
            last -= 1
        if last >= 0 and out[last] == ",":
            del out[last]
            note("trailing_comma")
        out.append(ch)

    i = 0
    while i < len(text):
        ch = text[i]
        if ch in "\"'":
            token, i, closed = _read_string(text, i)
            if ch == "'":
                note("single_quotes")
            if not closed:
                note("truncated_string")
            out.append(token)
        elif ch in _CLOSERS:
            stack.append(ch)
            out.append(ch)
            i += 1
        elif ch in _OPENERS:
            close(ch)
            i += 1
        elif ch.isascii() and (ch.isalpha() or ch == "_"):
            word = _WORD_RE.match(text, i).group()
            if word in _PY_LITERALS:
                note("python_literals")
            out.append(_PY_LITERALS.get(word, word))
            i += len(word)
        else:
            out.append(ch)
            i += 1
    if stack:
        note("unbalanced_braces")
        while stack:
            close(_CLOSERS[stack[-1]])
    return "".join(out), repairs


def repair_json(text: str, allow_truncation: bool = True) -> tuple[Any, tuple[str, ...]]:
    """Parse ``text`` as JSON; return (value, names of the repairs applied).

    ``allow_truncation=False`` refuses to close strings/brackets: use it when
    the generation hit its token limit, where closing the JSON would present
    cut-off content as a complete argument.
    """
    try:
        return json.loads(text), ()
    except ValueError:
        pass
    repairs: list[str] = []
    candidate = text
    fenced = _FENCE_RE.match(candidate)
    if fenced:
        candidate = fenced.group(1)
        repairs.append("code_fence")
    candidate, rewrites = _rewrite(candidate)
    repairs.extend(rewrites)
    if not allow_truncation and _TRUNCATION_REPAIRS.intersection(repairs):
        raise RepairError("arguments were cut off by the token limit")
    try:
        value = json.loads(candidate, strict=False)
    except ValueError as exc:
        raise RepairError(f"arguments are not valid JSON and cannot be repaired: {exc}") from exc
    return value, tuple(repairs or ["control_chars"])  # only strict=False was needed


# ---------------------------------------------------------------------------
# JSON-schema subset: type, required, properties, items, enum
# ---------------------------------------------------------------------------

_TYPES: dict[str, Any] = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "object": dict,
    "array": list,
    "null": type(None),
}


def _is_type(value: Any, name: Any) -> bool:
    if name in ("number", "integer") and isinstance(value, bool):
        return False
    if name == "integer" and isinstance(value, float):
        return value.is_integer()
    expected = _TYPES.get(name)
    return expected is None or isinstance(value, expected)  # unknown names are not judged


def validate_schema(value: Any, schema: Any, path: str = "$") -> list[str]:
    if not isinstance(schema, dict):
        return []
    expected = schema.get("type")
    if expected is not None:
        names = expected if isinstance(expected, list) else [expected]
        if not any(_is_type(value, name) for name in names):
            wanted = "|".join(str(name) for name in names)
            return [f"{path}: expected {wanted}, got {type(value).__name__}"]
    errors: list[str] = []
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']!r}")
    if isinstance(value, dict):
        errors.extend(
            f"{path}: missing required key {key!r}"
            for key in schema.get("required") or []
            if key not in value
        )
        for key, sub in (schema.get("properties") or {}).items():
            if key in value:
                errors.extend(validate_schema(value[key], sub, f"{path}.{key}"))
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            errors.extend(validate_schema(item, schema["items"], f"{path}[{index}]"))
    return errors


# ---------------------------------------------------------------------------
# Tool names
# ---------------------------------------------------------------------------


def _fold(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def match_tool_name(name: str, declared: list[str]) -> str | None:
    """The declared tool ``name`` refers to, or None if zero or several fit."""
    if name in declared:
        return name
    tail = re.split(r"[.:/]", name)[-1]  # functions.get_weather -> get_weather
    if tail in declared:
        return tail
    folded = [candidate for candidate in declared if _fold(candidate) == _fold(name)]
    if folded:
        return folded[0] if len(folded) == 1 else None
    close = difflib.get_close_matches(name, declared, n=2, cutoff=NAME_MATCH_CUTOFF)
    return close[0] if len(close) == 1 else None


def tool_schemas(tools: list | None) -> dict[str, dict]:
    """name -> parameters schema for chat-completions function tools."""
    schemas: dict[str, dict] = {}
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and function.get("name"):
            parameters = function.get("parameters")
            schemas[str(function["name"])] = parameters if isinstance(parameters, dict) else {}
    return schemas


# ---------------------------------------------------------------------------
# The shield
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShieldedCall:
    id: str
    name: str
    arguments: str  # JSON object text, safe to forward when ``error`` is None
    repairs: tuple[str, ...] = ()
    schema_errors: tuple[str, ...] = ()
    error: str | None = None


def _recount_patches(value: dict) -> tuple[dict, bool]:
    """Fix hunk counts in any top-level string argument that is a unified diff."""
    fixed = {}
    changed = False
    for key, item in value.items():
        if isinstance(item, str) and looks_like_unified_diff(item):
            report = check_unified_diff(item)
            changed = changed or report.recounted
            item = report.fixed
        fixed[key] = item
    return fixed, changed


def shield_call(
    call: dict, schemas: dict[str, dict], truncated: bool = False, strict_schema: bool = False
) -> ShieldedCall:
    """Check one ``{"id", "name", "arguments"}`` call against the declared tools."""
    call_id, name, text = str(call.get("id") or ""), str(call.get("name") or ""), call.get("arguments")
    text = text if isinstance(text, str) else json.dumps(text if text is not None else {})
    repairs: list[str] = []

    def failed(message: str) -> ShieldedCall:
        return ShieldedCall(call_id, name, text, tuple(repairs), (), f"tool call {name!r}: {message}")

    resolved = name
    if schemas:  # with no declared tools there is nothing to judge a name against
        resolved = match_tool_name(name, list(schemas)) or ""
        if not resolved:
            return failed(f"not a declared tool (declared: {', '.join(sorted(schemas))})")
        if resolved != name:
            repairs.append("tool_name")
    if text.strip():
        try:
            value, json_repairs = repair_json(text, allow_truncation=not truncated)
        except RepairError as exc:
            return failed(str(exc))
        repairs.extend(json_repairs)
    else:
        value = {}
    if isinstance(value, str):  # arguments JSON-encoded twice
        try:
            value = json.loads(value)
            repairs.append("double_encoded")
        except ValueError:
            pass
    if not isinstance(value, dict):
        return failed(f"arguments must be a JSON object, got {type(value).__name__}")
    value, recounted = _recount_patches(value)
    if recounted:
        repairs.append("diff_recount")
    schema_errors = tuple(validate_schema(value, schemas.get(resolved)))
    if strict_schema and schema_errors:
        return failed("arguments do not match the tool schema: " + "; ".join(schema_errors))
    rewritten = [repair for repair in repairs if repair != "tool_name"] or not text.strip()
    arguments = json.dumps(value, ensure_ascii=False) if rewritten else text
    return ShieldedCall(call_id, resolved, arguments, tuple(repairs), schema_errors)


def shield_calls(
    calls: list[dict], tools: list | None, truncated: bool = False, strict_schema: bool = False
) -> list[ShieldedCall]:
    schemas = tool_schemas(tools)
    return [shield_call(call, schemas, truncated, strict_schema) for call in calls]


class ToolCallBuffer:
    """Collects streamed tool-call fragments until the call is complete.

    Fragments follow the chat-completions stream shape: ``index`` selects the
    call, ``id`` and ``function.name`` arrive once, ``function.arguments``
    arrives in pieces that concatenate to the full JSON text.
    """

    def __init__(self) -> None:
        self._calls: dict[int, dict] = {}

    def add(self, fragment: dict) -> None:
        call = self._calls.setdefault(
            int(fragment.get("index") or 0), {"id": "", "name": "", "arguments": ""}
        )
        function = fragment.get("function") or {}
        call["id"] = call["id"] or str(fragment.get("id") or "")
        call["name"] += str(function.get("name") or "")
        call["arguments"] += str(function.get("arguments") or "")

    def calls(self) -> list[dict]:
        return [dict(self._calls[index]) for index in sorted(self._calls)]

    def __bool__(self) -> bool:
        return bool(self._calls)
