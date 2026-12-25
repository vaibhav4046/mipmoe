"""Format-preserving edits for JSON(C), TOML, YAML and env config text.

Stdlib only. Every function takes the current file text and returns the new
text; nothing here touches the filesystem. The rules shared by all formats:

  * unrelated bytes are left alone: edits splice text instead of re-dumping;
  * a file that cannot be parsed raises ``EditError`` (the caller leaves the
    file untouched);
  * after a splice the result is parsed again and compared with the expected
    document, so an edit that would alter any unrelated setting is refused.
"""
from __future__ import annotations

import copy
import difflib
import json
import re

from .. import auth

try:
    import tomllib
except ModuleNotFoundError:     # Python 3.10
    import tomli as tomllib

MARK = "# apex:managed"
SECTION_MARK = "# apex:managed-section"


class EditError(ValueError):
    """The text cannot be parsed or edited safely; the caller must not write."""


def newline_of(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


# A value under a key ending in one of these words is never echoed in a diff.
_SECRET_LINE = re.compile(
    r"""(?ix)
    ( ["']? [\w.\-]* (?:token|key|secret|password|passwd|credentials?|authorization) ["']?
      \s* [:=] \s* )
    ( "(?:[^"\\]|\\.)*" | '[^']*' | [^\s,}]+ )
    """
)


def redact(line: str) -> str:
    """Mask credential-looking values. Apex's token is masked everywhere, its placeholders stay readable."""
    line = auth.redact(line)

    def mask(match: re.Match) -> str:
        if "apex" in match.group(2).lower():
            return match.group()
        return match.group(1) + '"<redacted>"'

    return _SECRET_LINE.sub(mask, line)


def unified_diff(old: str, new: str, name: str) -> str:
    """Exact line diff with no context lines, so untouched settings are never echoed."""
    lines = difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"{name} (current)",
        tofile=f"{name} (after)",
        n=0,
    )
    return "".join(
        line if line.startswith(("---", "+++", "@@")) else redact(line)
        for line in (item if item.endswith("\n") else item + "\n" for item in lines)
    )


# ---------------------------------------------------------------------------
# JSON / JSONC
# ---------------------------------------------------------------------------

_JSON_TOKEN = re.compile(r'"(?:[^"\\\n]|\\.)*"|//[^\n]*|/\*.*?\*/', re.S)
_JSON_STRING = re.compile(r'"(?:[^"\\\n]|\\.)*"')
_JSON_SCALAR = re.compile(r"-?\d[\d.eE+\-]*|true|false|null")
_WS = re.compile(r"[ \t\r\n]*")


def _blank_comments(text: str) -> str:
    """Replace // and /* */ comments by spaces so offsets stay identical."""

    def keep_or_blank(match: re.Match) -> str:
        token = match.group()
        return token if token[0] == '"' else re.sub(r"[^\r\n]", " ", token)

    return _JSON_TOKEN.sub(keep_or_blank, text)


def _ws(text: str, pos: int) -> int:
    return _WS.match(text, pos).end()


def _scan(text: str, pos: int) -> tuple:
    """Span tree: ('obj', start, end, [(key, key_start, node)]) or ('val', start, end)."""
    pos = _ws(text, pos)
    char = text[pos : pos + 1]
    if char == "{":
        members: list[tuple] = []
        cursor = _ws(text, pos + 1)
        if text[cursor : cursor + 1] == "}":
            return ("obj", pos, cursor + 1, members)
        while True:
            key = _JSON_STRING.match(text, cursor)
            if not key:
                raise EditError(f"expected an object key at offset {cursor}")
            colon = _ws(text, key.end())
            if text[colon : colon + 1] != ":":
                raise EditError(f"expected ':' at offset {colon}")
            node = _scan(text, colon + 1)
            members.append((json.loads(key.group()), cursor, node))
            after = _ws(text, node[2])
            if text[after : after + 1] == ",":
                cursor = _ws(text, after + 1)
            elif text[after : after + 1] == "}":
                return ("obj", pos, after + 1, members)
            else:
                raise EditError(f"expected ',' or '}}' at offset {after}")
    if char == "[":
        cursor = _ws(text, pos + 1)
        if text[cursor : cursor + 1] == "]":
            return ("val", pos, cursor + 1)
        while True:
            node = _scan(text, cursor)
            after = _ws(text, node[2])
            if text[after : after + 1] == ",":
                cursor = after + 1
            elif text[after : after + 1] == "]":
                return ("val", pos, after + 1)
            else:
                raise EditError(f"expected ',' or ']' at offset {after}")
    scalar = _JSON_STRING.match(text, pos) or _JSON_SCALAR.match(text, pos)
    if not scalar:
        raise EditError(f"unexpected content at offset {pos}")
    return ("val", pos, scalar.end())


def json_load(text: str) -> tuple[dict, tuple | None]:
    """Parse strict JSON (comments allowed). Returns (data, span tree)."""
    text = text.removeprefix("\ufeff")
    if not text.strip():
        return {}, None
    blanked = _blank_comments(text)
    try:
        data = json.loads(blanked)
    except ValueError as exc:
        raise EditError(f"not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise EditError("top level is not a JSON object")
    return data, _scan(blanked, 0)


def json_get(data, path: tuple):
    for key in path:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def _member(node: tuple, key: str) -> int | None:
    hits = [index for index, member in enumerate(node[3]) if member[0] == key]
    return hits[-1] if hits else None  # JSON semantics: the last duplicate wins


def _line_indent(text: str, pos: int) -> str:
    start = text.rfind("\n", 0, pos) + 1
    return re.match(r"[ \t]*", text[start:]).group()


def _indent_unit(text: str) -> str:
    found = re.search(r"[{\[][ \t]*\r?\n([ \t]+)\S", text)
    return found.group(1) if found else "  "


def _dump(value, indent: str, unit: str, nl: str, compact: bool) -> str:
    if compact:
        return json.dumps(value, ensure_ascii=False)
    return json.dumps(value, indent=unit, ensure_ascii=False).replace("\n", nl + indent)


def _insert_member(text: str, node: tuple, key: str, value, unit: str, nl: str) -> str:
    _, start, end, members = node
    compact = "\n" not in text
    quoted = json.dumps(key, ensure_ascii=False)
    if not members:
        if compact:
            return f"{text[: start + 1]}{quoted}: {_dump(value, '', unit, nl, True)}{text[end - 1 :]}"
        base = _line_indent(text, start)
        body = f"{quoted}: {_dump(value, base + unit, unit, nl, False)}"
        return f"{text[: start + 1]}{nl}{base}{unit}{body}{nl}{base}{text[end - 1 :]}"
    # New members go first: no existing line is modified, so a diff shows only
    # added lines and removing the member later restores the bytes exactly.
    first_key = members[0][1]
    line_start = text.rfind("\n", 0, first_key) + 1
    if line_start > start and not text[line_start:first_key].strip():
        indent = text[line_start:first_key]
        body = f"{quoted}: {_dump(value, indent, unit, nl, False)}"
        return f"{text[: start + 1]}{nl}{indent}{body},{text[start + 1 :]}"
    return f"{text[: start + 1]}{quoted}: {_dump(value, '', unit, nl, True)}, {text[start + 1 :]}"


def json_raw(text: str, path: tuple) -> str | None:
    """Source text of the value at ``path`` exactly as written, or None."""
    node = json_load(text)[1]
    for key in path:
        index = _member(node, key) if node and node[0] == "obj" else None
        if index is None:
            return None
        node = node[3][index][2]
    return text[node[1] : node[2]] if node else None


def json_set(text: str, path: tuple, value, raw: str | None = None) -> str:
    """Set ``path`` to ``value``, splicing only the affected member.

    ``raw`` is the exact source text to write for ``value`` when an existing
    member is replaced (used to put a user's value back byte for byte).
    """
    data, root = json_load(text)
    if root is None:
        doc = value
        for key in reversed(path):
            doc = {key: doc}
        return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    if json_get(data, path) == value:
        return text
    nl, unit = newline_of(text), _indent_unit(text)
    node, keys = root, list(path)
    while keys:
        index = _member(node, keys[0])
        if index is None:
            break
        _, key_start, child = node[3][index]
        if len(keys) == 1:
            rendered = raw or _dump(value, _line_indent(text, key_start), unit, nl, "\n" not in text)
            new = text[: child[1]] + rendered + text[child[2] :]
            return _json_verified(new, data, path, value)
        if child[0] != "obj":
            raise EditError(f"{'.'.join(path)}: '{keys[0]}' is not an object")
        node = child
        keys.pop(0)
    for key in reversed(keys[1:]):
        value = {key: value}
    new = _insert_member(text, node, keys[0], value, unit, nl)
    return _json_verified(new, data, path[: len(path) - len(keys) + 1], value)


def _json_verified(new: str, old_data: dict, path: tuple, value) -> str:
    expected = copy.deepcopy(old_data)
    cursor = expected
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value
    if json_load(new)[0] != expected:
        raise EditError("edit would alter unrelated settings")
    return new


def json_delete(text: str, path: tuple) -> str:
    """Remove ``path`` and any parent object the removal leaves empty."""
    data, root = json_load(text)
    if root is None or json_get(data, path) is None:
        return text
    chain: list[tuple] = []
    node = root
    for key in path:
        index = _member(node, key)
        chain.append((node, index))
        node = node[3][index][2]
    # ponytail: prunes any parent left empty, including one the user had as {};
    # record created parents in the state file if that ever matters.
    cut = len(chain) - 1
    while cut > 0 and len(chain[cut][0][3]) == 1:
        cut -= 1
    parent, index = chain[cut]
    members = parent[3]
    if len(members) == 1:
        span = (parent[1] + 1, parent[2] - 1)
    elif index == len(members) - 1:
        span = (members[index - 1][2][2], members[index][2][2])
    else:
        comma = _blank_comments(text).index(",", members[index][2][2])
        span = (members[index][1], _ws(text, comma + 1))  # stops at a comment
    new = text[: span[0]] + text[span[1] :]
    expected = copy.deepcopy(data)
    cursor = expected
    for key in path[:cut]:
        cursor = cursor[key]
    del cursor[path[cut]]
    if json_load(new)[0] != expected:
        raise EditError("edit would alter unrelated settings")
    return new


# ---------------------------------------------------------------------------
# TOML: owned tables appended as marked blocks
# ---------------------------------------------------------------------------

_TOML_HEADER = re.compile(r"^[ \t]*\[\[?[ \t]*([^\]\r\n]+?)[ \t]*\]\]?[ \t]*(?:#.*)?$")


def toml_load(text: str) -> dict:
    try:
        return tomllib.loads(text.removeprefix("\ufeff"))
    except tomllib.TOMLDecodeError as exc:
        raise EditError(f"not valid TOML: {exc}") from exc


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{key} = {_toml_value(item)}" for key, item in value.items()) + " }"
    return json.dumps(str(value), ensure_ascii=False)


def toml_block(name: str, table: dict, nl: str = "\n") -> str:
    lines = [f"{MARK} (remove with: apex disconnect)", f"[{name}]"]
    lines += [f"{key} = {_toml_value(value)}" for key, value in table.items()]
    return nl.join(lines) + nl


def _toml_header_name(line: str) -> str | None:
    found = _TOML_HEADER.match(line.rstrip("\r\n"))
    if not found:
        return None
    return re.sub(r"\s*\.\s*", ".", found.group(1)).replace('"', "").replace("'", "")


def _toml_span(lines: list[str], name: str) -> tuple[int, int] | None:
    """Lines [a, b) holding table ``name`` (and name.*) plus its marker line."""
    start = end = None
    for index, line in enumerate(lines):
        header = _toml_header_name(line)
        if header is None:
            continue
        owned = header == name or header.startswith(name + ".")
        if owned and start is None:
            start = index
        elif not owned and start is not None:
            end = index
            break
    if start is None:
        return None
    end = len(lines) if end is None else end
    while end > start + 1 and (not lines[end - 1].strip() or lines[end - 1].lstrip().startswith("#")):
        end -= 1
    if start > 0 and lines[start - 1].lstrip().startswith(MARK):
        start -= 1
    return start, end


def _nested_set(data: dict, dotted: str, value) -> dict:
    result = copy.deepcopy(data)
    cursor = result
    keys = dotted.split(".")
    for key in keys[:-1]:
        cursor = cursor.setdefault(key, {})
    if value is None:
        cursor.pop(keys[-1], None)
        for depth in range(len(keys) - 1, 0, -1):  # drop parents left empty
            parent = result
            for key in keys[: depth - 1]:
                parent = parent[key]
            if parent.get(keys[depth - 1]) == {}:
                del parent[keys[depth - 1]]
    else:
        cursor[keys[-1]] = value
    return result


def toml_set_table(text: str, name: str, table: dict) -> str:
    old = toml_load(text)
    nl = newline_of(text)
    block = toml_block(name, table, nl)
    lines = text.splitlines(keepends=True)
    span = _toml_span(lines, name)
    if span:
        new = "".join(lines[: span[0]]) + block + "".join(lines[span[1] :])
    elif not text.strip():
        new = text + block
    else:
        new = text + ("" if text.endswith("\n") else nl) + nl + block
    try:
        parsed = tomllib.loads(new.removeprefix("\ufeff"))
    except tomllib.TOMLDecodeError as exc:
        raise EditError(f"cannot add [{name}] to this file: {exc}") from exc
    if parsed != _nested_set(old, name, table):
        raise EditError("edit would alter unrelated settings")
    return new


def toml_remove_table(text: str, name: str) -> str:
    old = toml_load(text)
    lines = text.splitlines(keepends=True)
    span = _toml_span(lines, name)
    if not span:
        return text
    start, end = span
    if start > 0 and not lines[start - 1].strip():
        start -= 1  # the separator line connect added
    new = "".join(lines[:start]) + "".join(lines[end:])
    if toml_load(new) != _nested_set(old, name, None):
        raise EditError("edit would alter unrelated settings")
    return new


# ---------------------------------------------------------------------------
# YAML: owned child keys under a top-level block mapping (line editor)
# ---------------------------------------------------------------------------

_YAML_BARE = re.compile(r"[A-Za-z_][\w.\-]*")


def _yaml_parse(text: str):
    """Parsed document when PyYAML happens to be installed, else None.

    PyYAML is not an Apex dependency; without it only the structural checks
    in ``_yaml_lines`` guard the edit.
    """
    try:
        import yaml
    except ImportError:
        return None
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise EditError(f"not valid YAML: {exc}") from exc
    if data is not None and not isinstance(data, dict):
        raise EditError("top level is not a YAML mapping")
    return data or {}


def _is_content(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith("#")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _yaml_lines(text: str) -> list[str]:
    lines = text.splitlines(keepends=True)
    seen_content = False
    for number, line in enumerate(lines, 1):
        if re.match(r" *\t", line):
            raise EditError(f"line {number}: tab indentation is not supported")
        if not _is_content(line):
            continue
        bare = line.rstrip("\r\n")
        if bare in ("---", "...") and seen_content:
            raise EditError(f"line {number}: multi-document YAML is not supported")
        if _indent(line) == 0 and bare != "---" and not re.match(r"[A-Za-z_][\w.\-]*:(\s|$)", bare):
            raise EditError(f"line {number}: unsupported top-level YAML construct")
        seen_content = True
    return lines


def _yaml_scalar(value) -> str:
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)    # a JSON object is a YAML flow mapping
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def yaml_emit(value: dict, indent: str, unit: str = "  ") -> list[str]:
    lines: list[str] = []
    for key, item in value.items():
        name = str(key) if _YAML_BARE.fullmatch(str(key)) else json.dumps(str(key))
        if isinstance(item, dict):
            lines.append(f"{indent}{name}:")
            lines += yaml_emit(item, indent + unit, unit)
        elif isinstance(item, list):
            lines.append(f"{indent}{name}:")
            lines += [f"{indent}{unit}- {_yaml_scalar(entry)}" for entry in item]
        else:
            lines.append(f"{indent}{name}: {_yaml_scalar(item)}")
    return lines


def _yaml_walk(lines: list[str], path: tuple) -> list[tuple[int, int, str]]:
    """(key line, block end, child indent) for each key of ``path`` that is there as a block mapping, outer first."""
    found: list[tuple[int, int, str]] = []
    start, end, indent = 0, len(lines), ""
    for key in path:
        head = rf"{indent}{re.escape(key)}:"
        index = next((i for i in range(start, end) if re.match(head, lines[i])), None)
        if index is None:
            break
        if not re.match(head + r"[ \t]*(#.*)?$", lines[index].rstrip("\r\n")):
            raise EditError(f"'{key}:' uses an inline value; edit it by hand")
        stop = index + 1
        while stop < end and (not _is_content(lines[stop]) or _indent(lines[stop]) > len(indent)):
            stop += 1
        while stop > index + 1 and not _is_content(lines[stop - 1]):
            stop -= 1
        after = next((ln for ln in lines[index + 1 : end] if _is_content(ln)), "")
        if after.lstrip().startswith("- ") and _indent(after) >= len(indent):
            raise EditError(f"'{key}:' is a list, expected a mapping")
        below = " " * (_indent(after) if _indent(after) > len(indent) else len(indent) + 2)
        found.append((index, stop, below))
        start, end, indent = index + 1, stop, below
    return found


def _yaml_child(lines: list[str], start: int, end: int, indent: str, child: str) -> tuple[int, int] | None:
    pattern = re.compile(rf"{indent}{re.escape(child)}:(\s.*)?$")      # a block below, or a value on the same line
    for index in range(start, end):
        if not pattern.match(lines[index].rstrip("\r\n")):
            continue
        stop = index + 1
        while stop < end and (not _is_content(lines[stop]) or _indent(lines[stop]) > len(indent)):
            stop += 1
        while stop > index + 1 and not _is_content(lines[stop - 1]):
            stop -= 1
        if index > start and lines[index - 1].strip().startswith(MARK):
            index -= 1
        return index, stop
    return None


def _yaml_without(doc: dict, path: tuple, child: str) -> tuple[dict, object]:
    """(``doc`` without path.child and the mappings that this leaves empty, the value of path.child)."""
    doc = copy.deepcopy(doc)
    chain = [doc]
    for key in path:
        node = chain[-1].get(key)
        chain[-1][key] = node = node if isinstance(node, dict) else {}
        chain.append(node)
    got = chain[-1].pop(child, None)
    for depth in range(len(path), 0, -1):
        if not chain[depth]:
            del chain[depth - 1][path[depth - 1]]
    return doc, got


def _yaml_check(old, new_text: str, path: tuple, child: str, value) -> None:
    if old is None:
        return
    rest, got = _yaml_without(_yaml_parse(new_text), path, child)
    if rest != _yaml_without(old, path, child)[0] or got != value:
        raise EditError("edit would alter unrelated settings")


def yaml_set_child(text: str, parent: str | tuple, child: str, value: dict) -> str:
    """Add or replace ``parent.child`` as a marked block; all else untouched.

    ``parent`` is a top-level key, or a path of keys for a deeper mapping.
    """
    path = (parent,) if isinstance(parent, str) else parent
    old = _yaml_parse(text)
    lines = _yaml_lines(text)
    nl = newline_of(text)
    found = _yaml_walk(lines, path)
    indent = found[-1][2] if found else ""
    block = []
    for key in path[len(found):]:      # the levels that are not there yet, each marked for removal
        block += [f"{indent}{SECTION_MARK}", f"{indent}{key}:"]
        indent += "  "
    block.append(f"{indent}{MARK}")
    block += [f"{indent}{child}:", *yaml_emit(value, indent + "  ")] if isinstance(value, dict) else [f"{indent}{child}: {_yaml_scalar(value)}"]
    if not found:
        prefix = "" if not text.strip() else ("" if text.endswith("\n") else nl) + nl
        new = text + prefix + nl.join(block) + nl
    else:
        index, end, below = found[-1]
        span = _yaml_child(lines, index + 1, end, below, child) if len(found) == len(path) else None
        start, stop = span if span else (index + 1, index + 1)
        rendered = [line + nl for line in block]
        if not lines[start - 1].endswith("\n"):     # the file ends at the parent key, without a newline
            rendered[0] = nl + rendered[0]
        new = "".join(lines[:start] + rendered + lines[stop:])
    _yaml_check(old, new, path, child, value)
    return new


def yaml_remove_child(text: str, parent: str | tuple, child: str) -> str:
    path = (parent,) if isinstance(parent, str) else parent
    old = _yaml_parse(text)
    lines = _yaml_lines(text)
    found = _yaml_walk(lines, path)
    if len(found) < len(path):
        return text
    index, end, indent = found[-1]
    span = _yaml_child(lines, index + 1, end, indent, child)
    if span is None:
        return text
    del lines[span[0] : span[1]]
    for depth in range(len(path), 0, -1):   # remove the levels that connect made and that are empty now
        index, end, _ = _yaml_walk(lines, path[:depth])[-1]
        created_here = index > 0 and lines[index - 1].strip().startswith(SECTION_MARK)
        if not created_here or any(_is_content(line) for line in lines[index + 1 : end]):
            break
        start = index - 1
        if depth == 1 and start > 0 and not lines[start - 1].strip():
            start -= 1      # the separator line that connect added
        del lines[start:end]
    new = "".join(lines)
    _yaml_check(old, new, path, child, None)
    return new


# ---------------------------------------------------------------------------
# KEY=VALUE env files
# ---------------------------------------------------------------------------


def _env_key(line: str) -> str | None:
    stripped = line.strip()
    if stripped and not stripped.startswith("#") and "=" in stripped:
        return stripped.split("=", 1)[0].strip()
    return None


def env_merge(text: str, updates: dict[str, str]) -> str:
    remaining = dict(updates)
    merged: list[str] = []
    for line in text.splitlines():
        key = _env_key(line)
        merged.append(f"{key}={remaining.pop(key)}" if key in remaining else line)
    merged.extend(f"{key}={value}" for key, value in remaining.items())
    return "\n".join(merged) + ("\n" if merged else "")


def env_remove(text: str, keys: set[str]) -> str:
    kept = [line for line in text.splitlines() if _env_key(line) not in keys]
    return "\n".join(kept) + ("\n" if kept else "")
