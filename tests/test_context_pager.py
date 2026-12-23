"""Tests for the context pager package."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex_harness import cli  # noqa: E402
from apex_harness.context_pager import edit_verify, ledger, pager, prefix_cache, symbols  # noqa: E402

PYTHON_SOURCE = """\
MAX_TOKENS = 1024

class Greeter:
    def greet(self, name):
        return f"hi {name}"

def helper(x):
    return x + 1
"""

TYPESCRIPT_SOURCE = """\
export const MAX_RETRIES = 3;

export class Client {
  connect(url: string) {
    return url;
  }
}

export function parse(input: string) {
  return input;
}

const slugify = (value: string) => value.trim();
"""

JAVASCRIPT_SOURCE = """\
const VERSION = "1.0";

class Runner {
  run() {
    return VERSION;
  }
}

function boot() {
  return new Runner();
}
"""

CPP_SOURCE = """\
constexpr int MAX_DEPTH = 8;

struct Node {
    int value;
};

enum class Color { Red, Green };

class Tree {
public:
    int depth() const {
        return MAX_DEPTH;
    }
};

int walk(Node node) {
    return node.value;
}
"""

RUST_SOURCE = """\
pub const LIMIT: usize = 8;

pub struct Buffer {
    len: usize,
}

pub enum Mode { Fast, Slow }

impl Buffer {
    pub fn len(&self) -> usize {
        self.len
    }
}

pub fn parse(input: &str) -> usize {
    input.len()
}
"""

GO_SOURCE = """\
package demo

const MaxItems = 10

type Queue struct {
    items []int
}

func (q *Queue) Push(item int) {
    q.items = append(q.items, item)
}

func NewQueue() *Queue {
    return &Queue{}
}
"""


def write_tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("filename", "source", "expected"),
    [
        ("sample.py", PYTHON_SOURCE, [("MAX_TOKENS", "constant"), ("Greeter", "class"), ("greet", "method"), ("helper", "function")]),
        ("sample.ts", TYPESCRIPT_SOURCE, [("MAX_RETRIES", "constant"), ("Client", "class"), ("connect", "method"), ("parse", "function"), ("slugify", "function")]),
        ("sample.js", JAVASCRIPT_SOURCE, [("VERSION", "constant"), ("Runner", "class"), ("run", "method"), ("boot", "function")]),
        ("sample.cpp", CPP_SOURCE, [("MAX_DEPTH", "constant"), ("Node", "struct"), ("Color", "enum"), ("Tree", "class"), ("depth", "method"), ("walk", "function")]),
        ("sample.rs", RUST_SOURCE, [("LIMIT", "constant"), ("Buffer", "struct"), ("Mode", "enum"), ("len", "method"), ("parse", "function")]),
        ("sample.go", GO_SOURCE, [("MaxItems", "constant"), ("Queue", "struct"), ("Push", "method"), ("NewQueue", "function")]),
    ],
)
def test_symbol_extraction_per_language(filename: str, source: str, expected: list[tuple[str, str]]) -> None:
    found = symbols.extract_symbols(filename, source)
    got = {(symbol.name, symbol.kind) for symbol in found}
    for item in expected:
        assert item in got
    for symbol in found:
        assert symbol.path == filename
        assert symbol.end_line >= symbol.start_line
        assert symbol.bytes > 0
    if filename == "sample.cpp":
        assert len([symbol for symbol in found if symbol.name == "depth"]) == 1


def test_python_symbol_spans_and_bytes() -> None:
    found = {symbol.name: symbol for symbol in symbols.extract_symbols("sample.py", PYTHON_SOURCE)}
    assert (found["Greeter"].start_line, found["Greeter"].end_line) == (3, 5)
    assert (found["greet"].start_line, found["greet"].end_line) == (4, 5)
    assert (found["helper"].start_line, found["helper"].end_line) == (7, 8)
    assert found["MAX_TOKENS"].start_line == 1
    lines = PYTHON_SOURCE.splitlines()
    for symbol in found.values():
        span = "\n".join(lines[symbol.start_line - 1:symbol.end_line])
        assert symbol.bytes == len(span.encode("utf-8"))
    assert symbols.extract_symbols("notes.txt", "plain text") == []


def test_index_rebuild_is_incremental(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = write_tree(tmp_path / "repo", {"a.py": PYTHON_SOURCE, "b.ts": TYPESCRIPT_SOURCE})
    calls: list[str] = []
    original = pager.extract_symbols

    def counting(path, text):
        calls.append(str(path))
        return original(path, text)

    monkeypatch.setattr(pager, "extract_symbols", counting)

    first = pager.index_repository(root)
    assert sorted(calls) == ["a.py", "b.ts"]

    calls.clear()
    second = pager.index_repository(root)
    assert calls == []
    assert second["files"]["a.py"]["symbols"] == first["files"]["a.py"]["symbols"]

    (root / "a.py").write_text(PYTHON_SOURCE + "\ndef added():\n    return 2\n", encoding="utf-8")
    calls.clear()
    third = pager.index_repository(root)
    assert calls == ["a.py"]
    assert "added" in [symbol["name"] for symbol in third["files"]["a.py"]["symbols"]]
    assert third["files"]["b.ts"] == first["files"]["b.ts"]

    (root / "b.ts").unlink()
    fourth = pager.index_repository(root)
    assert "b.ts" not in fourth["files"]


def test_selection_is_deterministic_within_budget(tmp_path: Path) -> None:
    root = write_tree(
        tmp_path / "repo",
        {
            "alpha.py": "def parse():\n    return 1\n\nMAX = 3\n",
            "beta.py": "def parse_more():\n    return 2\n",
            "gamma.ts": "export function parseThing() { return 3; }\n",
        },
    )
    index = pager.index_repository(root)
    budget = 10  # 40 bytes
    first = pager.select(index, "parse", budget)
    second = pager.select(index, "parse", budget)

    assert first == second
    assert first
    assert first[0]["name"] == "parse"
    assert sum(entry["bytes"] for entry in first) <= budget * pager.BYTES_PER_TOKEN
    assert [entry["score"] for entry in first] == sorted(
        (entry["score"] for entry in first), reverse=True
    )
    total_symbols = sum(len(record["symbols"]) for record in index["files"].values())
    assert len(first) < total_symbols

    reordered = {
        "version": index["version"],
        "files": dict(reversed(list(index["files"].items()))),
    }
    assert pager.select(reordered, "parse", budget) == first
    assert pager.select(index, "parse", 0) == []


def test_ledger_append_and_parse_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / ".apex" / "memory_ledger.md"
    appended = [
        ledger.append_entry(path, "invariants", "output must stay ASCII", timestamp="2026-01-01T00:00:00Z"),
        ledger.append_entry(path, "gotchas", "mtime granularity on Windows", timestamp="2026-01-02T00:00:00Z"),
        ledger.append_entry(path, "decisions", "use regex extractors", timestamp="2026-01-03T00:00:00Z"),
    ]
    assert ledger.read_ledger(path) == appended
    assert ledger.read_ledger(tmp_path / "missing.md") == []

    latest = ledger.append_entry(path, "invariants", "keep it deterministic")
    assert latest.section == "Invariants"
    assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", latest.timestamp)
    parsed = ledger.read_ledger(path)
    assert latest in parsed
    assert [entry.section for entry in parsed] == [
        "Invariants", "Invariants", "Gotchas", "Decisions"
    ]

    with pytest.raises(ValueError):
        ledger.append_entry(path, "unknown", "x")


def _messages(assistant_text: str) -> list[dict]:
    return [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": assistant_text},
        {"role": "user", "content": "next"},
    ]


def test_prefix_cache_is_thinking_invariant() -> None:
    first = _messages("visible\n<think>hidden A</think>")
    second = _messages("visible\n<think>hidden B, much longer</think>")
    changed = _messages("different\n<think>hidden A</think>")

    assert prefix_cache.prefix_key(first) == prefix_cache.prefix_key(second)
    assert prefix_cache.prefix_key(first) != prefix_cache.prefix_key(changed)

    plain = _messages("visible")
    plain[-1]["content"] = [{"type": "text", "text": "next"}]
    marked = _messages("visible")
    marked[-1]["content"] = [{"type": "text", "text": "next", "cache_control": {"type": "ephemeral"}}]
    assert prefix_cache.prefix_key(plain) == prefix_cache.prefix_key(marked)

    assert prefix_cache.breakpoint_keys(marked) == [
        (3, prefix_cache.prefix_key(marked[:4]))
    ]


def test_prefix_cache_lru_eviction() -> None:
    cache = prefix_cache.PrefixCache(max_entries=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # a becomes most recent
    cache.put("c", 3)  # b is evicted
    assert "b" not in cache
    assert cache.get("a") == 1
    assert cache.get("c") == 3

    messages = _messages("visible")
    cache.put_prefix(messages, value="hit")
    assert cache.get_prefix(messages) == "hit"


def test_edit_verification_accepts_matching_continuation() -> None:
    context = "x = foo(1)\ny = foo(1)\n"
    verdict = edit_verify.verify_edit(context, "foo(1)", "y = foo(1)")
    assert verdict.accepted
    assert verdict.matched == 6
    assert verdict.drafted == ("y", "=", "foo", "(", "1", ")")


def test_edit_verification_rejects_mismatch_and_empty_draft() -> None:
    context = "x = foo(1)\ny = foo(1)\n"

    mismatch = edit_verify.verify_edit(context, "foo(1)", "z = 2")
    assert not mismatch.accepted
    assert mismatch.matched == 0

    partial = edit_verify.verify_edit(context, "foo(1)", "y = foo(2)")
    assert not partial.accepted
    assert partial.matched == 4

    empty = edit_verify.verify_edit("int a;\n", "b;", "")
    assert not empty.accepted
    assert empty.matched == 0
    assert empty.drafted == ()

    missing = edit_verify.verify_suffix_edit(context, "not present", "x")
    assert not missing.accepted
    assert missing.matched == 0


def test_pager_cli_index_select_and_ledger(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = write_tree(tmp_path / "repo", {"alpha.py": "def greet(name):\n    return name\n"})

    assert cli.main(["pager", "index", str(root)]) == 0
    indexed = json.loads(capsys.readouterr().out)
    assert indexed["files"] == 1
    assert indexed["symbols"] == 1

    assert cli.main(["pager", "select", "greet", str(root), "--budget-tokens", "256"]) == 0
    selected = json.loads(capsys.readouterr().out)
    assert selected["entries"][0]["name"] == "greet"
    assert selected["used_bytes"] <= selected["budget_bytes"]

    ledger_path = tmp_path / "ledger.md"
    assert cli.main(["pager", "ledger", "add", "gotchas", "windows mtime", "--ledger", str(ledger_path)]) == 0
    capsys.readouterr()
    assert cli.main(["pager", "ledger", "show", "--ledger", str(ledger_path)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown[0]["section"] == "Gotchas"
    assert shown[0]["text"] == "windows mtime"
