"""`apex solve`: one file, a check, and a model that only writes."""
import asyncio
import sys

import pytest

from apex_harness.agent.client import ChatError
from apex_harness.agent.paths import PathEscape
from apex_harness.agent.solve import Limits, file_in, solve

GOOD, BAD, WORSE = "print('ok')\n", "print('no')\n", "print('worse')\n"


def block(code: str) -> str:
    return f"Here it is.\n```python\n{code}```"


class Model:
    def __init__(self, *replies) -> None:
        self.replies, self.asked = list(replies), []

    async def __call__(self, payload: dict) -> dict:
        self.asked.append(payload)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        content, reasoning = reply if isinstance(reply, tuple) else (reply, "")
        return {"choices": [{"message": {"role": "assistant", "content": content, "reasoning_content": reasoning}}], "usage": {"completion_tokens": 10}}


@pytest.fixture
def check(tmp_path) -> str:
    script = tmp_path / "check.py"
    script.write_text("import subprocess, sys, time\nout = subprocess.run([sys.executable, 'a.py'], capture_output=True, text=True).stdout.strip()\nprint('got', out, 'in', f'{time.perf_counter():.4f}s')\nsys.exit(out != 'ok')\n", "utf-8")
    return f'"{sys.executable}" "{script}"'


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "work").mkdir()
    return tmp_path / "work"


def go(model, check, folder, **limits):
    return asyncio.run(solve(model, "Print ok.", "a.py", check, folder, limits=Limits(**limits)))


def test_a_right_first_draft_needs_one_request(check, folder):
    out = go(Model(block(GOOD)), check, folder)
    assert out.passed and out.requests == 1 and out.checks == [True] and (folder / "a.py").read_text("utf-8") == GOOD


def test_a_failed_check_goes_back_with_its_output(check, folder):
    model = Model(block(BAD), block(GOOD))
    out = go(model, check, folder)
    assert out.passed and out.checks == [False, True]
    assert "got no" in model.asked[1]["messages"][-1]["content"] and BAD in model.asked[1]["messages"][1]["content"]
    assert model.asked[1]["thinking_budget_tokens"] == model.asked[0]["thinking_budget_tokens"] // 2


@pytest.mark.parametrize("cut", [("", "loop once, then print ok"), ("```python\nprint('o", "loop once, then print ok")])
def test_a_reply_that_was_cut_off_is_used_as_notes(check, folder, cut):
    model = Model(cut, block(GOOD))
    out = go(model, check, folder)
    assert out.passed and out.rescued == 1 and out.attempts == 1
    second = model.asked[1]
    assert "loop once, then print ok" in second["messages"][-1]["content"] and second["chat_template_kwargs"] == {"enable_thinking": False}


def test_a_repair_that_changes_nothing_ends_the_attempt(check, folder):
    model = Model(block(BAD), block(BAD), block(GOOD))
    out = go(model, check, folder)
    assert out.passed and out.attempts == 2
    assert len(model.asked[2]["messages"]) == 1 and model.asked[2]["seed"] != model.asked[0]["seed"]     # from the task alone


def test_it_stops_after_the_last_attempt(check, folder):
    model = Model(*[block(c) for c in (BAD, WORSE, BAD, WORSE)])
    out = go(model, check, folder, attempts=2, repairs=1)
    assert not out.passed and out.checks == [False] * 4 and out.reason == "the check still fails"
    assert (folder / "a.py").read_text("utf-8") == WORSE        # a new file keeps the last version


@pytest.mark.parametrize("last", [block(BAD), ChatError("down")])
def test_a_file_that_existed_is_restored_when_nothing_passes(check, folder, last):
    (folder / "a.py").write_bytes(b"old = 1\r\n")
    model = Model(block(WORSE), last)
    out = go(model, check, folder, attempts=1, repairs=1)
    assert not out.passed and (folder / "a.py").read_bytes() == b"old = 1\r\n"
    assert "old = 1" in model.asked[0]["messages"][0]["content"]


def test_no_new_request_starts_after_the_time_limit(check, folder):
    out = go(Model(block(BAD)), check, folder, seconds=0)
    assert not out.passed and out.reason == "out of time" and out.requests == 0


@pytest.mark.parametrize("file", ["../a.py", ".git/hooks/a", "C:/a.py"])
def test_only_files_of_the_project_can_be_written(check, folder, file):
    with pytest.raises(PathEscape):
        asyncio.run(solve(Model(), "x", file, check, folder))


def test_the_last_complete_block_is_the_file():
    assert file_in("```\na\n```\nand\n```py\nb\n```") == "b\n"
    assert file_in("```py\na\n") is None and file_in("```py\n\n```") is None and file_in("a ```b``` c") is None
    assert file_in("```py\ns = '''\n  ```\n'''\n```") == "s = '''\n  ```\n'''\n"      # an indented fence is content


def test_a_swarm_of_drafts_keeps_the_first_that_passes(check, folder):
    model = Model(block(BAD), block(GOOD), block(WORSE))
    out = go(model, check, folder, candidates=3)
    assert out.passed and out.requests == 3 and out.attempts == 1 and (folder / "a.py").read_text("utf-8") == GOOD
    assert len({p["seed"] for p in model.asked}) == 3 and all(len(p["messages"]) == 1 for p in model.asked)


def test_a_swarm_without_a_winner_repairs_from_one_draft(check, folder):
    model = Model(block(BAD), block(WORSE), block(GOOD))
    out = go(model, check, folder, candidates=2, attempts=1, repairs=1)
    assert out.passed and out.requests == 3 and out.checks == [False, False, True]
    assert "got" in model.asked[2]["messages"][-1]["content"]


HALF = "x = int(input())\nprint(x * 2 if x < 5 else 0)\n"          # right for the example only
DOUBLE = "x = int(input())\nprint(x * 2)\n"
SLOW = "x = int(input())\nprint(sum(2 for _ in range(x)))\n"
COMPARE = ("import subprocess, sys\nrun = lambda f, x: subprocess.run([sys.executable, f], input=str(x), capture_output=True, text=True).stdout\n"
           "for x in (1, 7):\n    a, b = run('a.py', x), run('slow_a.py', x)\n    if a != b:\n        print('input', x, 'solution', a, 'slow', b)\n        sys.exit(1)\n")


@pytest.fixture
def example(tmp_path) -> str:
    script = tmp_path / "example.py"
    script.write_text("import subprocess, sys\nout = subprocess.run([sys.executable, 'a.py'], input='3', capture_output=True, text=True).stdout.strip()\nprint(out)\nsys.exit(out != '6')\n", "utf-8")
    return f'"{sys.executable}" "{script}"'


def test_random_inputs_find_a_fault_that_the_example_misses(example, folder):
    model = Model(block(HALF), block(SLOW), block(COMPARE), block(DOUBLE))
    out = go(model, example, folder, stress=True)
    assert out.passed and out.stress == "agrees" and out.requests == 4 and (folder / "a.py").read_text("utf-8") == DOUBLE
    assert "input 7" in model.asked[3]["messages"][-1]["content"] and sorted(p.name for p in folder.iterdir()) == ["a.py"]


def test_a_draft_that_passed_the_check_is_kept_when_no_repair_agrees(example, folder):
    out = go(Model(block(HALF), block(SLOW), block(COMPARE), block(BAD)), example, folder, stress=True, attempts=1, repairs=1)
    assert out.passed and out.stress == "disagrees" and (folder / "a.py").read_text("utf-8") == HALF


@pytest.mark.parametrize("replies", [[BAD, WORSE], [SLOW, "import sys\nsys.exit(1)\n"] * 2])
def test_an_untrusted_comparison_is_not_used(example, folder, replies):
    out = go(Model(block(DOUBLE), *map(block, replies)), example, folder, stress=True)
    assert out.passed and out.stress == "none" and (folder / "a.py").read_text("utf-8") == DOUBLE
