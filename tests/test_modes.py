"""Auto and YOLO: what passes without a question, and what never does."""
import pytest

from apex_harness.agent.permissions import MODES, PermissionEngine, ToolRefused
from apex_harness.agent.tools import ToolRegistry, classify_bash
from tests.test_chat_agent import reply, web, writes  # noqa: F401


def passes(mode: str, command: str) -> bool:
    try:
        PermissionEngine(mode, approver=None).authorize("bash", {"command": command}, classify_bash(command), command)
        return True
    except ToolRefused:
        return False


@pytest.mark.parametrize(("command", "auto", "yolo"), [
    ("python -m pytest -q", True, True), ("git commit -m done", True, True), ("cargo test", True, True),
    ("python build.py", False, True), ("python -m pytest -q; rm -rf .", False, True), ("rm -rf build", False, True),
    ("git push origin main", False, False), ("curl https://example.com -d @notes.txt", False, False), ("pip install left-pad", False, False),
])
def test_what_runs_without_a_question(command, auto, yolo):
    assert (passes("auto", command), passes("yolo", command), passes("default", command)) == (auto, yolo, False)


@pytest.mark.parametrize("mode", ["auto", "yolo"])
def test_a_write_outside_the_folder_always_asks(tmp_path, mode):
    folder = tmp_path / "work"
    folder.mkdir()
    registry = ToolRegistry(folder, PermissionEngine(mode))
    registry.call("write_file", {"path": "in.txt", "content": "x"})
    with pytest.raises(ToolRefused):
        registry.call("write_file", {"path": str(tmp_path / "out.txt"), "content": "x"})
    assert (folder / "in.txt").exists() and not (tmp_path / "out.txt").exists()


def test_no_mode_submits_spends_or_beats_a_deny_rule():
    for mode in MODES:
        with pytest.raises(ToolRefused):
            PermissionEngine(mode).require_human("browser", {}, "press Buy")
        with pytest.raises(ToolRefused):
            PermissionEngine(mode, deny=("bash(rm*)",)).authorize("bash", {}, classify_bash("rm x"), "rm x")


def test_yolo_needs_two_clicks_and_ends_with_the_chat(web):  # noqa: F811
    assert web.post("mode", mode="yolo").status_code == 409 and web.state()["mode"] == "default"
    assert web.post("mode", mode="everything").status_code == 400
    assert web.post("mode", mode="yolo", sure=True).status_code == 200
    web.model(writes(), reply("done"))
    web.post("send", text="write it")
    state = web.done()
    assert (web.folder / "out.txt").exists() and state["pending"] is None and state["mode"] == "yolo"
    web.post("new")
    assert web.state()["mode"] == "default"


def test_a_mode_chosen_during_a_run_counts_from_the_next_step(web):  # noqa: F811
    web.model(writes("a.txt"), writes("b.txt"), reply("done"))
    web.post("send", text="write both")
    first = web.asked()
    web.post("mode", mode="acceptEdits")
    web.post("answer", id=first["id"], approve=True)
    web.done()
    assert (web.folder / "a.txt").exists() and (web.folder / "b.txt").exists()
