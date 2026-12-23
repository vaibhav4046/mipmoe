"""Scoring rules of the public tests. No model and no download."""
import base64
import json
import pickle
import sys
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import public_tests as pt  # noqa: E402


@pytest.mark.parametrize(("text", "want"), [
    ("because...\nAnswer: B", "B"), ("**Answer:** C", "C"), ("Answer: A\nno wait\nAnswer: D", "D"),
    ("so \\boxed{B}", "B"), ("the answer is (C).", "C"), ("", None), ("Answer: Because it is", None),
])
def test_choice(text, want):
    assert pt.choice(text) == want


@pytest.mark.parametrize(("text", "want"), [
    ("\\boxed{70}", 70), ("first \\boxed{1} then \\boxed{204}", 204), ("\\boxed{336^\\circ}", 336), ("\\boxed{1,000}", 1000), ("\\boxed{x}", None), ("70", None),
])
def test_boxed_integer(text, want):
    assert pt.boxed_integer(text) == want


def test_code_block_takes_the_last_python_block():
    assert pt.code_block("```python\na = 1\n```\ntext\n```python\nb = 2\n```") == "b = 2"
    assert pt.code_block("no code") == ""


def test_private_cases_are_read_without_running_a_pickle():
    cases = [{"input": "1", "output": "2", "testtype": "stdin"}]
    packed = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(cases)))).decode()
    assert pt.private_cases(packed) == cases
    assert pt.private_cases(json.dumps(cases)) == cases
    evil = base64.b64encode(zlib.compress(b"cos\nsystem\n(S'echo hi'\ntR.")).decode()
    with pytest.raises(pickle.UnpicklingError):
        pt.private_cases(evil)


STDIN = [{"input": "2 3\n", "output": "5\n", "testtype": "stdin"}, {"input": "1 1", "output": "2", "testtype": "stdin"}]
CALL = [{"input": "[1, 2]\n3", "output": "[4, 5]", "testtype": "functional"}]


@pytest.mark.parametrize(("code", "cases", "func", "want"), [
    ("print(sum(map(int, input().split())))", STDIN, None, "pass"),
    ("print(5)", STDIN, None, "wrong"),
    ("import sys\nprint(sum(int(x) for x in sys.stdin.read().split()))", STDIN, None, "pass"),
    ("class Solution:\n    def f(self, xs: List[int], k: int):\n        print('noise')\n        return [x + k for x in xs]", CALL, "f", "pass"),
    ("class Solution:\n    def f(self, xs, k):\n        return xs", CALL, "f", "wrong"),
    ("class Solution:\n    def f(self, xs, k):\n        return xs[9]", CALL, "f", "error"),
    ("a, b = map(int, input().split())\nprint(pow(a + b, 1, 1000))", STDIN, None, "pass"),  # the built-in pow, not the one of math
    ("import os\nprint(5)", STDIN, None, "blocked"),
    ("open('x', 'w')", STDIN, None, "blocked"),
    ("def f(:", STDIN, None, "error"),
    ("", STDIN, None, "empty"),
])
def test_run_code(code, cases, func, want):
    assert pt.run_code(code, cases, func) == want


def test_run_code_stops_an_endless_loop():
    assert pt.run_code("while True: pass", STDIN[:1], None, seconds=1) == "timeout"


def test_numbers_compare_by_value_and_lines_by_words():
    assert pt.same_output("1.50 2\n", "1.5  2")
    assert not pt.same_output("1\n2", "1 2")


def test_sample_grows_without_changing_its_start():
    items = [{"id": str(i)} for i in range(50)]
    assert pt.sample(items, 5) == pt.sample(items, 20)[:5]
    assert pt.sample(items, 0) == pt.sample(items, 99)


def test_interval():
    low, high = pt.interval(15, 30)
    assert 0.32 < low < 0.34 and 0.66 < high < 0.68
    assert pt.interval(0, 10)[0] == 0 and pt.interval(0, 0) == (0.0, 1.0)


def test_multiple_choice_prompt_holds_the_right_letter():
    row = {"Question": "Q?", "Record ID": "r1", "Correct Answer": " yes ", **{f"Incorrect Answer {i}": f"no{i}" for i in (1, 2, 3)}}
    item = pt.gpqa_item(row)
    assert f"{item['gold']}) yes" in item["prompt"] and item == pt.gpqa_item(row)


def test_long_document_prompt_puts_the_question_after_a_border():
    row = {"document_set_id": "s1", "question_id": "7", "question": "How many?", "answer": "3", "data_source_filenames": "a.txt;b.txt"}
    item = pt.lcr_item(row, {"a.txt": "alpha", "b.txt": "beta"}.__getitem__)
    assert item["id"] == "s1-7" and item["gold"] == "3"
    before, after = item["prompt"].rsplit("</document>", 1)
    assert "alpha" in before and "beta" in before and "How many?" in after and "How many?" not in before


def test_an_answer_that_needs_a_judge_is_never_counted_as_right_without_one():
    item = {"id": "x", "gold": "The blue one.", "prompt": "q"}
    assert pt.grade("omni", item, "the blue one") == "pass"          # the same words
    assert pt.grade("omni", item, "It is blue") == "judge"
    assert pt.grade("lcr", item, "") == "empty"
    assert pt.judged("judge", "x", {"x": True}) == "pass" and pt.judged("judge", "x", {"x": False}) == "wrong"
    assert pt.judged("judge", "x", {}) == "judge" and pt.judged("empty", "x", {"x": True}) == "empty"


def test_latex_answers_pass_on_the_same_form_and_otherwise_wait_for_a_judge():
    item = {"id": "1", "gold": "-\\frac{1}{21}", "prompt": "p"}
    assert pt.grade("hmmt", item, "so \\boxed{ -\\dfrac{1}{21} }") == "pass"
    assert pt.grade("hmmt", item, "so \\boxed{-1/21}") == "judge"
    assert pt.grade("hmmt", item, "no box") == "wrong"
    assert pt.boxed("\\boxed{(3+\\sqrt{6})^{-1/3}}") == "(3+\\sqrt{6})^{-1/3}"


def test_a_label_must_be_the_final_answer():
    item = {"id": "1", "gold": "Yes", "labels": ["No", "Yes"], "prompt": "p"}
    assert pt.grade("legal", item, "No at first sight.\nAnswer: Yes") == "pass"
    assert pt.grade("legal", item, "Answer: No") == "wrong"
    assert pt.grade("legal", item, "It depends.") == "wrong"


def test_a_tool_call_needs_the_right_name_and_allowed_arguments():
    item = {"id": "s", "prompt": "p", "gold": [{"area": {"base": [10], "height": [5], "unit": ["units", ""]}}]}
    call = lambda name, **args: json.dumps([{"name": name, "arguments": args}])
    assert pt.grade("bfcl", item, call("area", base=10, height=5)) == "pass"            # an argument that may be left out
    assert pt.grade("bfcl", item, call("area", base=10, height=5.0, unit="units")) == "pass"
    assert pt.grade("bfcl", item, call("area", base=10, height=6)) == "wrong"
    assert pt.grade("bfcl", item, call("area", base=10)) == "wrong"                      # a required argument is missing
    assert pt.grade("bfcl", item, call("area", base=10, height=5, colour="red")) == "wrong"
    assert pt.grade("bfcl", item, call("other", base=10, height=5)) == "wrong"
    assert pt.grade("bfcl", item, "I would call area(10, 5)") == "wrong"


def test_tool_schema_uses_json_types_and_safe_names():
    f = {"name": "math.area", "description": "d", "parameters": {"type": "dict", "properties": {"r": {"type": "float"}, "p": {"type": "tuple", "items": {"type": "integer"}}}, "required": ["r"]}}
    tool = pt.tool_of(f)["function"]
    assert tool["name"] == "math_area" and tool["parameters"]["type"] == "object"
    assert tool["parameters"]["properties"]["r"]["type"] == "number" and tool["parameters"]["properties"]["p"]["type"] == "array"
