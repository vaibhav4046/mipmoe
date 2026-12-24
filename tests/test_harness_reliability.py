"""Faults that a small model meets often: a cut-off call, spaces that do not match, line ends, long output, summaries."""
import asyncio

import pytest

from apex_harness.agent import compaction, permissions
from apex_harness.agent.editing import syntax_note
from apex_harness.agent.loop import Agent
from apex_harness.agent.permissions import PermissionEngine
from apex_harness.agent.tools import ToolError, ToolRegistry, _clip
from tests.test_agent_live import Model, reply


def tools(folder, mode="acceptEdits"):
    return ToolRegistry(folder, PermissionEngine(mode))


def test_a_call_cut_off_at_the_length_limit_does_not_run(tmp_path):
    cut = reply(name="write_file", args={"path": "a.py", "content": "x"})
    cut["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = '{"path": "a.py", "content": "def f():\\n    ret'
    cut["choices"][0]["finish_reason"] = "length"
    model = Model(cut, reply("done"))
    agent = Agent(model, tmp_path, mode="acceptEdits")
    model.agent = agent
    asyncio.run(agent.run("write it"))
    assert not (tmp_path / "a.py").exists() and "could not be used" in model.seen[1][-1]["content"]


def test_an_edit_keeps_windows_line_ends(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")
    tools(tmp_path).call("edit_file", {"path": "a.txt", "old": "two\n", "new": "2\n"})
    assert (tmp_path / "a.txt").read_bytes() == b"one\r\n2\r\nthree\r\n"


def test_an_edit_forgives_indentation_when_only_one_place_fits(tmp_path):
    (tmp_path / "a.py").write_text("class A:\n    def f(self):\n        return 1\n", "utf-8")
    tools(tmp_path).call("edit_file", {"path": "a.py", "old": "def f(self):\n    return 1", "new": "def f(self):\n    return 2"})
    assert (tmp_path / "a.py").read_text("utf-8") == "class A:\n    def f(self):\n        return 2\n"


def test_an_edit_that_fits_two_places_is_refused_and_a_miss_shows_the_closest_lines(tmp_path):
    (tmp_path / "a.py").write_text("  x = 1\n    x = 1\n\ndef total(items):\n    return sum(items)\n", "utf-8")
    with pytest.raises(ToolError, match="not found"):
        tools(tmp_path).call("edit_file", {"path": "a.py", "old": "x = 1 ", "new": "x = 2"})
    with pytest.raises(ToolError, match="closest lines"):
        tools(tmp_path).call("edit_file", {"path": "a.py", "old": "def total(item):\n    return 0", "new": "x"})


def test_a_write_that_breaks_the_syntax_says_so(tmp_path):
    out = tools(tmp_path).call("write_file", {"path": "a.py", "content": "def f(:\n"})
    assert "does not parse" in out and "line 1" in out
    assert syntax_note(".json", '{"a": 1}') == "" and syntax_note(".toml", "a = 1\n") == ""


def test_long_command_output_keeps_its_end():
    text = "start\n" + "x" * 30_000 + "\nFAILED test_total"
    assert _clip(text, 1000, ends=True).endswith("FAILED test_total") and _clip(text, 1000, ends=True).startswith("start")


def test_a_summary_keeps_what_the_person_said_later_and_the_changed_files():
    dropped = [{"role": "user", "content": "Use tabs, not spaces."},
               {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "edit_file", "arguments": '{"path": "src/a.py"}'}}]},
               {"role": "user", "content": "You are not done. The check fails."}]
    kept = compaction._keep(dropped)
    assert "Use tabs" in kept and "src/a.py" in kept and "not done" not in kept
    assert "Use tabs" in compaction._keep([{"role": "user", "content": "[summary of 9 earlier messages]" + kept}])


@pytest.mark.parametrize("command", ["rm -rf /", "rm -rf ~", "rm -fr C:\\", "rmdir /s /q C:\\", "Remove-Item -Recurse -Force C:\\", "format D: /q", "diskpart"])
def test_even_yolo_asks_before_a_whole_drive_is_wiped(command):
    assert permissions.wipes_everything(command)


@pytest.mark.parametrize("command", ["rm -rf build", "rm old.log", "rmdir /s /q dist", "del /q out\\tmp.txt", "Remove-Item -Recurse -Force .\\dist", "git format-patch -1", "echo format"])
def test_ordinary_deletes_are_not_a_wipe(command):
    assert not permissions.wipes_everything(command)


@pytest.mark.parametrize("loop", ["now " * 80, "They gazed. They smiled. " * 20, "- ski (i,i = 2) — no\n" * 20])
def test_a_reply_that_says_the_same_words_again_and_again_is_a_loop(loop):
    from apex_harness.agent.client import repeats_itself

    assert repeats_itself("Here is the answer. " + loop)


@pytest.mark.parametrize("fine", [
    "|---|---|---|---|---|---|---|---|\n| a | b |\n",             # a table line
    "=" * 400,                                                    # a rule without letters
    "very " * 10 + "good.",                                       # short, on purpose
    "".join(f"Step {n}: read file number {n} and note the total.\n" for n in range(40)),
    "```\n" + "x = 0\n" * 100 + "```\nDone.",                       # code is not prose
])
def test_ordinary_text_is_not_a_loop(fine):
    from apex_harness.agent.client import repeats_itself

    assert not repeats_itself(fine)


@pytest.mark.parametrize("windows", [True, False])
def test_an_allowed_command_may_have_signs_inside_its_quotes_only(windows):
    from apex_harness.agent.permissions import chains

    assert not chains('python -c "import csv; print(1 > 0)"', windows)
    for bad in ('python -c "1"; calc', 'python a.py & calc', 'python a.py | sort', 'python a.py > out.txt',
                'python -c "$(calc)"', 'python -c "`calc`"', 'python a.py\ncalc', 'python -c "a & calc', 'echo \\"a; calc'):
        assert chains(bad, windows), bad


def test_cmd_does_not_see_an_escaped_quote_as_sh_does():
    from apex_harness.agent.permissions import chains

    command = 'python -c "print(\\"a&calc\\")"'
    assert chains(command, True) and not chains(command, False)
    assert chains('python x ^"a&calc^"', True) and chains("python x 'a&calc'", True)

