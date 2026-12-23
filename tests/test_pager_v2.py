"""Context pager v2: Markdown, dependency graph, modes, hash index, ledger, slots, anchors."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from apex_harness.context_pager import (
    AnchorError,
    SlotError,
    anchor_backend_status,
    apply_anchor_edit,
    backend_context_tokens,
    build_graph,
    erase_slot,
    extract_symbols,
    index_repository,
    pager,
    plan_context,
    prefix_key,
    read_ledger,
    remember,
    restore_slot,
    save_slot,
    select_with_graph,
    slot_filename,
    verify_anchor,
)
from apex_harness.context_pager.ledger import default_ledger_path

FILLER = "".join(f"    total += {i}\n" for i in range(40))
REPO = {
    "app/core.py": "def parse_config(text):\n    total = 0\n" + FILLER + "    return total\n",
    "app/service.py": (
        "from app.core import parse_config\n\n\n"
        "def run_service(text):\n    total = 0\n" + FILLER + "    return parse_config(text)\n"
    ),
    "app/helpers.py": "def slugify(text):\n    total = 0\n" + FILLER + "    return text\n",
    "app/unrelated.py": "def paint(canvas):\n    total = 0\n" + FILLER + "    return canvas\n",
    "web/main.ts": "import { render } from './view';\nexport function boot() { return render(); }\n",
    "web/view.ts": "export function render() { return 1; }\n",
    "native/engine.cpp": '#include "engine.h"\nint start() { return 1; }\n',
    "native/engine.h": "int start();\n",
    "docs/guide.md": (
        "# Guide\n\nIntro text.\n\n## Install\n\nSee [the core](../app/core.py).\n\n"
        "```sh\n# not a heading\n```\n\n### Windows\n\nRun the installer.\n"
    ),
}


def write_tree(root: Path, files: dict[str, str]) -> Path:
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    return root


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return write_tree(tmp_path / "repo", REPO)


# --- Markdown ---------------------------------------------------------------


def test_markdown_sections_become_symbols() -> None:
    symbols = {s.name: s for s in extract_symbols("docs/guide.md", REPO["docs/guide.md"])}

    assert list(symbols) == ["Guide", "Guide > Install", "Guide > Install > Windows"]
    assert all(s.kind == "section" for s in symbols.values())
    install = symbols["Guide > Install"]
    # The section runs to the line before the next heading; the fenced "#" is not a heading.
    assert (install.start_line, install.end_line) == (5, 12)


def test_markdown_without_headings_is_one_document() -> None:
    symbols = extract_symbols("notes.md", "just some notes\nmore notes\n")

    assert [(s.name, s.kind, s.start_line, s.end_line) for s in symbols] == [
        ("document", "document", 1, 2)
    ]


# --- persistent index -------------------------------------------------------


def test_second_run_on_unchanged_repo_does_not_reparse(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parsed: list[str] = []
    real = pager.extract_symbols
    monkeypatch.setattr(
        pager, "extract_symbols", lambda path, text: parsed.append(path) or real(path, text)
    )

    first = index_repository(repo)
    assert first["stats"] == {"parsed": len(REPO), "reused": 0}
    assert (repo / ".apex" / "context_index.json").is_file()

    parsed.clear()
    second = index_repository(repo)
    assert parsed == []
    assert second["stats"] == {"parsed": 0, "reused": len(REPO)}
    assert second["files"] == first["files"]


def test_index_invalidates_per_file_by_content_hash(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_repository(repo)
    parsed: list[str] = []
    real = pager.extract_symbols
    monkeypatch.setattr(
        pager, "extract_symbols", lambda path, text: parsed.append(path) or real(path, text)
    )

    # Same bytes, new mtime: the hash is unchanged, so nothing is re-parsed.
    os.utime(repo / "app/core.py", (1_900_000_000, 1_900_000_000))
    assert index_repository(repo)["stats"]["parsed"] == 0

    (repo / "app/helpers.py").write_text("def slugify(text):\n    return text.lower()\n", encoding="utf-8")
    third = index_repository(repo)
    assert parsed == ["app/helpers.py"]
    assert third["stats"] == {"parsed": 1, "reused": len(REPO) - 1}

    (repo / "app/unrelated.py").unlink()
    assert "app/unrelated.py" not in index_repository(repo)["files"]


def test_index_stores_hash_and_survives_corrupt_file(repo: Path) -> None:
    index = index_repository(repo)
    assert all(len(record["sha256"]) == 64 for record in index["files"].values())

    (repo / ".apex" / "context_index.json").write_text("{not json", encoding="utf-8")
    assert index_repository(repo)["stats"]["parsed"] == len(REPO)


# --- dependency graph -------------------------------------------------------


def test_graph_resolves_imports_includes_and_links_to_repo_files(repo: Path) -> None:
    graph = build_graph(index_repository(repo))

    assert graph["deps"]["app/service.py"] == ["app/core.py"]
    assert graph["deps"]["web/main.ts"] == ["web/view.ts"]
    assert graph["deps"]["native/engine.cpp"] == ["native/engine.h"]
    assert graph["deps"]["docs/guide.md"] == ["app/core.py"]
    assert graph["dependents"]["app/core.py"] == ["app/service.py", "docs/guide.md"]
    assert "app/unrelated.py" not in graph["deps"]


def test_query_hit_pulls_in_dependencies_and_dependents(repo: Path) -> None:
    index = index_repository(repo)

    chosen = select_with_graph(index, "run_service", 4096)
    reasons = {entry["path"]: entry["reason"] for entry in chosen}
    assert reasons["app/service.py"] == "query hit"
    assert reasons["app/core.py"] == "dependency of app/service.py"
    assert "app/unrelated.py" not in reasons

    chosen = select_with_graph(index, "parse_config", 4096)
    reasons = {entry["path"]: entry["reason"] for entry in chosen}
    assert reasons["app/core.py"] == "query hit"
    assert reasons["app/service.py"] == "dependent of app/core.py"
    # A hit outranks the neighbours it pulled in.
    assert chosen[0]["path"] == "app/core.py"
    assert chosen[0]["score"] > max(e["score"] for e in chosen[1:])


def test_graph_expansion_respects_budget(repo: Path) -> None:
    index = index_repository(repo)
    hit_bytes = index["files"]["app/service.py"]["symbols"][0]["bytes"]
    dep_bytes = index["files"]["app/core.py"]["symbols"][0]["bytes"]

    for budget_tokens in (1, hit_bytes // 4 + 1, (hit_bytes + dep_bytes) // 4 + 1, 4096):
        chosen = select_with_graph(index, "run_service", budget_tokens)
        assert sum(entry["bytes"] for entry in chosen) <= budget_tokens * 4

    # Room for the hit only: the dependency is left out rather than truncated.
    only_hit = select_with_graph(index, "run_service", hit_bytes // 4 + 1)
    assert [entry["path"] for entry in only_hit] == ["app/service.py"]
    assert select_with_graph(index, "run_service", 0) == []


def test_nested_spans_are_not_selected_twice(tmp_path: Path) -> None:
    root = write_tree(
        tmp_path / "repo",
        {"shapes.py": "class ShapeBox:\n    def shape_area(self):\n        return 1\n"},
    )
    chosen = select_with_graph(index_repository(root), "shape", 4096)

    assert [entry["name"] for entry in chosen] == ["ShapeBox"]


# --- context modes ----------------------------------------------------------


def test_virtual_mode_reports_what_was_chosen_and_why(repo: Path) -> None:
    plan = plan_context(repo, "how does run_service work", hot_window_tokens=40000)

    assert plan["mode"] == "virtual-1m"
    assert plan["hot_window_tokens"] == 40000
    assert 0 < plan["tokens_selected"] <= plan["hot_window_tokens"]
    assert "estimate" in plan["token_estimate"]
    files = {entry["path"]: entry for entry in plan["files"]}
    assert files["app/service.py"]["reasons"] == ["query hit"]
    assert files["app/core.py"]["reasons"] == ["dependency of app/service.py"]
    assert {s["name"] for s in plan["symbols"]} >= {"run_service", "parse_config"}
    assert plan["fits_backend"] is None  # backend context was not supplied
    assert plan["corpus"]["files"] == len(REPO)


def test_hot_window_is_clamped_to_32k_128k(repo: Path) -> None:
    assert plan_context(repo, "parse", hot_window_tokens=100)["hot_window_tokens"] == 32768
    assert plan_context(repo, "parse", hot_window_tokens=10**7)["hot_window_tokens"] == 131072
    assert plan_context(repo, "parse", hot_window_tokens=65536)["hot_window_tokens"] == 65536


def test_virtual_mode_never_exceeds_the_hot_window(tmp_path: Path) -> None:
    body = "".join(f"    value_{i} = {i}\n" for i in range(700))
    files = {f"mod_{n}.py": f"def handler_{n}():\n{body}    return 0\n" for n in range(16)}
    root = write_tree(tmp_path / "big", files)

    plan = plan_context(root, "handler", hot_window_tokens=32768, include_text=True)

    assert plan["corpus"]["tokens"] > 32768  # the corpus does not fit
    assert plan["tokens_selected"] <= 32768
    assert len(plan["context"].encode("utf-8")) <= 32768 * 4
    assert 0 < len(plan["symbols"]) < 16


def test_raw_mode_reports_tokens_and_backend_fit(repo: Path) -> None:
    plan = plan_context(repo, "anything", mode="raw-1m")
    corpus_bytes = sum(len(text.encode("utf-8")) for text in REPO.values())

    assert plan["mode"] == "raw-1m"
    assert plan["corpus"]["tokens"] == -(-corpus_bytes // 4)
    assert plan["tokens_selected"] >= plan["corpus"]["tokens"]
    assert [entry["path"] for entry in plan["files"]] == sorted(REPO)
    assert plan["files"][0]["reasons"] == ["raw-1m: whole corpus"]
    assert plan["fits_backend"] is None

    tokens = plan["tokens_selected"]
    assert plan_context(repo, "x", mode="raw-1m", backend_ctx_tokens=tokens)["fits_backend"] is True
    assert plan_context(repo, "x", mode="raw-1m", backend_ctx_tokens=tokens - 1)["fits_backend"] is False


def test_raw_mode_text_contains_every_file(repo: Path) -> None:
    plan = plan_context(repo, "", mode="raw-1m", include_text=True)

    for path, text in REPO.items():
        assert f"### {path}\n" in plan["context"]
        assert text.splitlines()[0] in plan["context"]


def test_unknown_mode_is_rejected(repo: Path) -> None:
    with pytest.raises(ValueError, match="unknown context mode"):
        plan_context(repo, "parse", mode="raw-2m")


def test_plan_reuses_the_index_on_the_second_call(repo: Path) -> None:
    assert plan_context(repo, "parse")["index"]["parsed"] == len(REPO)
    assert plan_context(repo, "parse")["index"] == {
        "path": ".apex/context_index.json", "parsed": 0, "reused": len(REPO),
    }


# --- episodic memory ledger -------------------------------------------------


def test_ledger_entries_are_dated_and_deduplicated(repo: Path) -> None:
    entry, added = remember(repo, "Invariants", "Index writes are atomic")
    _, added_again = remember(repo, "invariants", "  index writes are   ATOMIC ")
    _, other_section = remember(repo, "Gotchas", "Index writes are atomic")

    assert (added, added_again, other_section) == (True, False, True)
    assert entry.timestamp[:2] == "20" and entry.timestamp.endswith("Z")
    entries = read_ledger(default_ledger_path(repo))
    assert [(e.section, e.text) for e in entries] == [
        ("Invariants", "Index writes are atomic"),
        ("Gotchas", "Index writes are atomic"),
    ]
    assert default_ledger_path(repo) == repo / ".apex" / "memory_ledger.md"


def test_ledger_is_last_and_appending_keeps_the_prefix_stable(repo: Path) -> None:
    before = plan_context(repo, "run_service", include_text=True)
    assert before["layout"] == ["source", "ledger"]
    assert before["ledger"] == {
        "path": ".apex/memory_ledger.md", "entries": 0, "tokens": before["ledger"]["tokens"],
        "position": "last",
    }
    assert before["context"][before["ledger_offset"]:].startswith("## Memory ledger")
    assert before["context"].rstrip().endswith("(empty)")

    remember(repo, "Gotchas", "service.py must import core lazily on Windows")
    after = plan_context(repo, "run_service", include_text=True)

    # Everything before the ledger is byte-identical, so a cached prefix stays valid.
    assert after["ledger_offset"] == before["ledger_offset"]
    assert after["context"][: after["ledger_offset"]] == before["context"][: before["ledger_offset"]]
    assert after["ledger"]["entries"] == 1
    assert "import core lazily" in after["context"][after["ledger_offset"]:]
    assert "import core lazily" not in after["context"][: after["ledger_offset"]]


def test_ledger_is_included_in_raw_mode_too(repo: Path) -> None:
    remember(repo, "Invariants", "never reorder source blocks")
    plan = plan_context(repo, "", mode="raw-1m", include_text=True)

    assert "never reorder source blocks" in plan["context"][plan["ledger_offset"]:]


def test_ledger_file_is_not_indexed_as_source(repo: Path) -> None:
    remember(repo, "Invariants", "ledger stays out of the corpus")

    assert all(not path.startswith(".apex") for path in index_repository(repo)["files"])


# --- cold-prefix slot persistence -------------------------------------------


class FakeResponse:
    def __init__(self, status_code: int, body: dict) -> None:
        self.status_code = status_code
        self._body = body
        self.text = str(body)

    def json(self) -> dict:
        return self._body


class FakeHttp:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.calls: list[tuple] = []

    def post(self, url: str, json: dict, timeout: float) -> FakeResponse:
        self.calls.append(("POST", url, json))
        return self.response

    def get(self, url: str, timeout: float) -> FakeResponse:
        self.calls.append(("GET", url, None))
        return self.response


def test_slot_save_restore_erase_use_the_llama_server_api() -> None:
    http = FakeHttp(FakeResponse(200, {"id_slot": 0, "filename": "p.bin", "n_saved": 4226}))

    assert save_slot("http://127.0.0.1:8088/v1/", 0, "p.bin", http=http)["n_saved"] == 4226
    restore_slot("http://127.0.0.1:8088", 2, "p.bin", http=http)
    erase_slot("http://127.0.0.1:8088", 1, http=http)

    assert http.calls == [
        ("POST", "http://127.0.0.1:8088/slots/0?action=save", {"filename": "p.bin"}),
        ("POST", "http://127.0.0.1:8088/slots/2?action=restore", {"filename": "p.bin"}),
        ("POST", "http://127.0.0.1:8088/slots/1?action=erase", {}),
    ]


def test_slot_error_names_the_missing_server_flag() -> None:
    body = {"error": {"code": 501, "type": "not_supported_error",
                      "message": "This server does not support slots action."}}
    http = FakeHttp(FakeResponse(501, body))

    with pytest.raises(SlotError, match="--slot-save-path"):
        save_slot("http://127.0.0.1:8088", 0, "p.bin", http=http)


@pytest.mark.parametrize("name", ["../p.bin", "a/b.bin", "..", "", "C:\\p.bin", "p bin"])
def test_slot_filename_must_be_a_plain_name(name: str) -> None:
    http = FakeHttp(FakeResponse(200, {}))

    with pytest.raises(ValueError):
        save_slot("http://127.0.0.1:8088", 0, name, http=http)
    assert http.calls == []  # rejected before any request


def test_slot_transport_failure_is_a_slot_error() -> None:
    class Down:
        def post(self, *args: object, **kwargs: object) -> None:
            raise ConnectionError("refused")

    with pytest.raises(SlotError, match="ConnectionError"):
        restore_slot("http://127.0.0.1:1", 0, "p.bin", http=Down())


def test_slot_filename_from_prefix_key_and_backend_context() -> None:
    key = prefix_key([{"role": "system", "content": "stable prefix"}], None)
    name = slot_filename(key)
    assert name.startswith("prefix-") and name.endswith(".bin")
    assert name == slot_filename(key)
    with pytest.raises(ValueError):
        slot_filename("../../etc")

    props = FakeHttp(FakeResponse(200, {"default_generation_settings": {"n_ctx": 65536}}))
    assert backend_context_tokens("http://127.0.0.1:8088/v1", http=props) == 65536
    assert props.calls == [("GET", "http://127.0.0.1:8088/props", None)]
    assert backend_context_tokens("http://x", http=FakeHttp(FakeResponse(404, {}))) is None


# --- edit anchors -----------------------------------------------------------


def test_anchor_must_match_exactly_once() -> None:
    text = "alpha = 1\nbeta = 2\nalpha = 1\ngamma = 3\n"

    unique = verify_anchor(text, "beta = 2")
    assert (unique.ok, unique.count, unique.line, unique.offset) == (True, 1, 2, 10)

    ambiguous = verify_anchor(text, "alpha = 1")
    assert (ambiguous.ok, ambiguous.count) == (False, 2)
    assert "ambiguous" in ambiguous.reason

    assert verify_anchor(text, "delta").reason == "anchor not found"
    assert verify_anchor(text, "").ok is False
    # Overlapping occurrences count: "aa" occurs twice in "aaa".
    assert verify_anchor("aaa", "aa").count == 2


def test_anchor_edit_is_applied_only_when_unambiguous() -> None:
    text = "alpha = 1\nbeta = 2\nalpha = 1\n"

    assert apply_anchor_edit(text, "beta = 2", "beta = 20") == "alpha = 1\nbeta = 20\nalpha = 1\n"
    with pytest.raises(AnchorError, match="ambiguous"):
        apply_anchor_edit(text, "alpha = 1", "alpha = 9")
    with pytest.raises(AnchorError, match="not found"):
        apply_anchor_edit(text, "missing", "x")


def test_anchor_backend_reports_the_active_matcher() -> None:
    status = anchor_backend_status()

    assert status["active"] == "python"
    assert status["native_available"] is False
    assert "suffix_drafter" in status["reason"]
    assert verify_anchor("abc", "b").backend == status["active"]


# --- body-content matches ---------------------------------------------------


def test_body_mentions_match_below_name_hits(repo: Path) -> None:
    index = index_repository(repo)

    # "installer" appears only in the body of the Windows section of the guide.
    by_content = select_with_graph(index, "installer", 4096, root=repo)
    assert [(e["path"], e["reason"]) for e in by_content][0] == ("docs/guide.md", "content match")
    assert select_with_graph(index, "installer", 4096) == []  # names/paths only without a root

    # A name hit outranks symbols that merely mention the term.
    ranked = select_with_graph(index, "parse_config", 4096, root=repo)
    assert (ranked[0]["path"], ranked[0]["reason"]) == ("app/core.py", "query hit")
    service = next(e for e in ranked if e["path"] == "app/service.py")
    assert service["reason"] == "content match" and service["score"] < ranked[0]["score"]

    reasons = {f["path"]: f["reasons"] for f in plan_context(repo, "installer")["files"]}
    assert reasons["docs/guide.md"] == ["content match"]
    assert reasons["app/core.py"] == ["dependency of docs/guide.md"]  # the guide links to it
