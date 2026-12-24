"""search_files: the parts of a large folder that fit a question."""
import os
import time

import pytest

from apex_harness.agent.folder_index import FolderIndex
from apex_harness.agent.permissions import PermissionEngine
from apex_harness.agent.tools import ToolError, ToolRegistry


def lines_of(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_returns_only_the_function_that_fits_with_its_line_numbers(tmp_path):
    filler = "".join(f"def helper_{n}():\n    return {n}\n\n\n" for n in range(40))
    (tmp_path / "billing.py").write_text(filler + "def late_payment_fee(days):\n    return days * 3\n", encoding="utf-8")
    found = FolderIndex(tmp_path, lines_of).search("how is the late payment fee worked out")
    assert "billing.py:161-162" in found and "days * 3" in found
    assert "helper_7" not in found


def test_finds_a_document_part_and_names_its_page(tmp_path):
    pages = "".join(f"[page {n}]\nnothing of interest here\n" for n in range(1, 30))
    (tmp_path / "lease.txt").write_text(pages + "[page 30]\nThe deposit is returned within ten days.\n", encoding="utf-8")
    found = FolderIndex(tmp_path, lines_of, marks={".txt": r"\[(page \d+)\]"}).search("when is the deposit returned")
    assert "[page 30]" in found and "ten days" in found


def test_a_changed_file_is_read_again_and_a_removed_one_is_gone(tmp_path):
    note = tmp_path / "note.md"
    note.write_text("the codename is falcon", encoding="utf-8")
    index = FolderIndex(tmp_path, lines_of)
    assert "falcon" in index.search("codename")
    note.write_text("the codename is now heron and it is longer", encoding="utf-8")
    assert "heron" in index.search("codename") and "falcon" not in index.search("codename")
    note.unlink()
    assert index.search("codename") == "no matches"


def test_skips_build_folders_and_says_when_the_limit_cuts_the_search(tmp_path):
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("zebra", encoding="utf-8")
    assert FolderIndex(tmp_path, lines_of).search("zebra") == "no matches"
    for n in range(4):
        (tmp_path / f"{n}.md").write_text("giraffe " * 20, encoding="utf-8")
    cut = FolderIndex(tmp_path, lines_of, max_chars=200).search("giraffe")
    assert "not searched" in cut


def test_the_tool_is_a_read_in_every_mode(tmp_path):
    (tmp_path / "a.md").write_text("the port is 4321", encoding="utf-8")
    registry = ToolRegistry(tmp_path, PermissionEngine("plan"))
    assert "4321" in registry.call("search_files", {"query": "which port"})
    with pytest.raises(ToolError):
        registry.call("search_files", {"query": "  "})


@pytest.mark.skipif(os.name != "nt", reason="junctions are a Windows thing")
def test_a_junction_loop_is_not_walked(tmp_path):
    import _winapi

    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "a.md").write_text("otter", encoding="utf-8")
    _winapi.CreateJunction(str(tmp_path / "work"), str(tmp_path / "work" / "again"))
    index = FolderIndex(tmp_path / "work", lines_of)
    assert "a.md" in index.search("otter") and list(index.files) == ["a.md"]


def test_a_broken_character_does_not_stop_the_search(tmp_path):
    (tmp_path / "a.md").write_text("x", encoding="utf-8")
    assert "a.md" in FolderIndex(tmp_path, lambda _p: ["a heron \udcff here"]).search("heron")


def test_a_heading_with_many_spaces_is_read_at_once(tmp_path):
    (tmp_path / "a.md").write_text("# " + " " * 4000 + "x" + " " * 4000 + "y\n\nheron\n", encoding="utf-8")
    began = time.perf_counter()
    assert "a.md" in FolderIndex(tmp_path, lines_of).search("heron") and time.perf_counter() - began < 2


def test_the_limit_also_holds_for_files_that_were_read_before(tmp_path):
    (tmp_path / "b.md").write_text("giraffe " * 20, encoding="utf-8")
    index = FolderIndex(tmp_path, lines_of, max_chars=200)
    index.search("giraffe")
    (tmp_path / "a.md").write_text("giraffe " * 30, encoding="utf-8")
    index.search("giraffe")
    assert sum(size for _, size in index.files.values()) <= 240 and "b.md" in index.skipped


def test_a_file_that_a_rule_hides_is_not_found(tmp_path):
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "key.md").write_text("the walrus code is 9", encoding="utf-8")
    (tmp_path / "open.md").write_text("a walrus lives here", encoding="utf-8")
    registry = ToolRegistry(tmp_path, PermissionEngine("default", deny=("read_file(secrets/*)",)))
    for found in (registry.call("search_files", {"query": "walrus"}), registry.call("grep", {"pattern": "walrus"})):
        assert "open.md" in found and "secrets" not in found
