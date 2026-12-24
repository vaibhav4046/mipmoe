"""The `vote` and `recheck` arms. A stand-in model, no engine and no data file."""
import asyncio
import json
import sys
import threading
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import bench_public as bp  # noqa: E402

from apex_harness.agent.guard import run_python  # noqa: E402
from apex_harness.agent.recheck import check, recheck  # noqa: E402
from apex_harness.agent.vote import confirms, value_of, vote  # noqa: E402


def reply(text: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "usage": {"completion_tokens": 7, "prompt_tokens": 11}}


class Model:
    """Answers with the next text of a list and keeps every request."""

    def __init__(self, *texts: str) -> None:
        self.texts, self.sent = list(texts), []

    async def __call__(self, payload: dict) -> dict:
        self.sent.append(payload)
        return reply(self.texts.pop(0))


def program(source: str) -> str:
    return f"I compute it.\n```python\n{source}\n```"


# --- the program runner ------------------------------------------------------------------------------------------------

def test_a_calculation_returns_its_output():
    ran, output = run_python("import math, fractions, datetime\ndatetime.datetime.strptime('2026', '%Y')\nprint(math.comb(10, 3))")
    assert ran and output.strip() == "120"


def test_a_crash_returns_the_error():
    ran, output = run_python("print(1 / 0)")
    assert not ran and "ZeroDivisionError" in output


def test_an_endless_loop_stops():
    assert run_python("while True: pass", seconds=1) == (False, "stopped after 1 s")


def test_a_blocked_import_does_not_run():
    ran, output = run_python("import os\nprint(1)")
    assert not ran and output.startswith("not run")


@pytest.mark.parametrize("source", [     # each of these passes the import list
    "import random\nrandom._os.system('echo out')",
    "from sys import modules\nmodules['os'].system('echo out')",
    "import io\nio.open('new.txt', 'w').write('x')",
    "import sys, io\nio.open(sys.base_prefix + '/apex_guard_test.txt', 'w')",
    "from random import _os\n_os.remove('x')",
])
def test_the_audit_hook_stops_what_the_import_list_lets_through(source):
    ran, output = run_python(source)
    assert not ran and "PermissionError" in output and not Path(sys.base_prefix, "apex_guard_test.txt").exists()


def test_a_program_cannot_read_a_file_of_the_user(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("s3cret", "utf-8")
    ran, output = run_python(f"import io\nprint(io.open({str(secret)!r}).read())")
    assert not ran and "s3cret" not in output


def test_long_output_is_cut_to_its_end():
    ran, output = run_python("for i in range(100000): print(i)")
    assert ran and len(output) <= 4000 and output.endswith("99999\n")


# --- vote ------------------------------------------------------------------------------------------------------------

def test_the_majority_wins_and_every_attempt_has_its_own_seed():
    model = Model(r"\boxed{5}", r"\boxed{7}", r"so \boxed{7}")
    out = asyncio.run(vote(model, "How many?", candidates=3, think=0))
    assert out.answer == r"\boxed{7}" and out.votes == ["5", "7", "7"]
    assert (out.requests, out.tokens, out.prompt_tokens) == (3, 21, 33)
    assert [p["seed"] for p in model.sent] == [0, 1, 2] and all(p["messages"][0]["content"].startswith("How many?") for p in model.sent)
    assert all(len(p["messages"]) == 1 for p in model.sent)     # no attempt sees another one


def test_a_program_runs_and_its_output_goes_back():
    model = Model(program("print(6 * 7)"), r"It is \boxed{42}")
    out = asyncio.run(vote(model, "6 times 7?", candidates=1))
    assert out.answer == r"It is \boxed{42}" and out.confirmed == [True] and out.requests == 2
    assert "42" in model.sent[1]["messages"][-1]["content"] and model.sent[1]["messages"][1]["role"] == "assistant"


def test_a_tie_goes_to_the_answer_that_the_code_confirmed():
    model = Model(r"\boxed{1}", program("print(2)"), r"\boxed{2}")
    assert asyncio.run(vote(model, "q", candidates=2)).answer == r"\boxed{2}"


def test_a_tie_without_a_confirmation_goes_to_the_first():
    model = Model(r"\boxed{1}", program("print(9)"), r"\boxed{2}")
    out = asyncio.run(vote(model, "q", candidates=2))
    assert out.answer == r"\boxed{1}" and out.confirmed == [False, False]


def test_a_majority_beats_a_confirmation():
    model = Model(r"\boxed{1}", r"\boxed{1}", program("print(2)"), r"\boxed{2}")
    assert asyncio.run(vote(model, "q", candidates=3)).answer == r"\boxed{1}"


def test_an_attempt_without_a_box_has_no_vote():
    model = Model("I give up", "no idea", r"\boxed{3}")
    out = asyncio.run(vote(model, "q", candidates=3))
    assert out.answer == r"\boxed{3}" and out.votes == [None, None, "3"]
    assert asyncio.run(vote(Model("I give up"), "q", candidates=1)).answer == "I give up"


def test_one_value_written_two_ways_is_one_vote():
    assert value_of(r"\boxed{\dfrac{1}{2}}") == value_of(r"\boxed{ \frac{1}{2} }")
    assert value_of(r"\boxed{1{,}000}") == value_of(r"\boxed{1,000}") == value_of(r"\boxed{1000}") == "1000"
    assert value_of(r"\boxed{(1, 234)}") == "(1,234)" and value_of(r"\boxed{}") is None and value_of("42") is None


@pytest.mark.parametrize(("value", "output", "want"), [
    ("5", "5\n", True), ("5", "answer: 5.", True), ("5", "-5", False), ("5", "15", False), ("5", "2.5", False), ("5", "5\n8", False), ("(1,2)", "(1, 2)", True), ("5", "", False),
])
def test_the_code_confirms_only_the_value_on_its_last_line(value, output, want):
    assert confirms(value, output) is want


# --- recheck ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("rule", "text", "want"), [
    ({"kind": "words", "max": 3}, "one two don't", True),
    ({"kind": "words", "min": 4}, "one two three", False),
    ({"kind": "sentences", "min": 2, "max": 2}, "One. Two! ", True),
    ({"kind": "paragraphs", "min": 2, "max": 2}, "a\n\n***\n\nb", True),
    ({"kind": "keyword", "word": "cat", "min": 2}, "Cat, cat and concatenate", True),
    ({"kind": "keyword", "word": "cat", "max": 0}, "concatenate", True),
    ({"kind": "keyword", "word": ",", "max": 0}, "a, b", False),
    ({"kind": "bullets", "min": 2, "max": 2}, "* a\n- b\n**bold** text", True),
    ({"kind": "highlights", "min": 2}, "*a* and **b**", True),
    ({"kind": "highlights", "min": 1}, "* a\n* b", False),
    ({"kind": "json"}, '```json\n{"a": 1}\n```', True),
    ({"kind": "json"}, "no", False),
    ({"kind": "starts_with", "value": "Hello"}, '"Hello there', True),
    ({"kind": "ends_with", "value": "Bye."}, "So. Bye.\n", True),
    ({"kind": "lowercase"}, "all small", True),
    ({"kind": "uppercase"}, "Not ALL", False),
    ({"kind": "quoted"}, '"in quotes"', True),
    ({"kind": "title"}, "<<My title>>\ntext", True),
])
def test_code_checks(rule, text, want):
    assert check(rule, text)[0] is want


@pytest.mark.parametrize("rule", [
    {"kind": "other"}, {"kind": "words"}, {"kind": "words", "max": "few"}, {"kind": "keyword", "min": 1}, {"kind": "keyword", "word": "z", "min": 5}, {"kind": "starts_with"}, {},
])
def test_what_code_cannot_check_goes_to_the_judge(rule):
    assert check(rule, "some text") is None


def listing(*rules: dict) -> str:
    return "```json\n" + json.dumps(list(rules)) + "\n```"


def test_a_reply_that_keeps_everything_is_not_rewritten():
    model = Model("Short reply.", listing({"text": "at most 5 words", "kind": "words", "max": 5}))
    out = asyncio.run(recheck(model, "Say something in at most 5 words."))
    assert out.answer == "Short reply." and not out.rewritten and out.failed == [] and (out.requests, out.tokens) == (2, 14)
    assert "Short reply." not in json.dumps(model.sent[1])          # the list comes from the request alone
    assert model.sent[0]["messages"] == [{"role": "user", "content": "Say something in at most 5 words."}] and model.sent[0]["seed"] == 0


def test_a_failed_count_and_a_failed_judgement_give_one_rewrite():
    model = Model("This reply is far too long for the limit.",
                  listing({"text": "at most 3 words", "kind": "words", "max": 3}, {"text": "be polite", "kind": "other"}),
                  '[{"n": 1, "why": "rude"}]', "Thank you, friend")
    out = asyncio.run(recheck(model, "Be polite, at most 3 words."))
    assert out.answer == "Thank you, friend" and out.rewritten and out.requests == 4
    assert out.failed == ["at most 3 words (the reply has 9)", "be polite (rude)"]
    judged = model.sent[2]["messages"][0]["content"].split("these constraints:")[1]
    assert "1. be polite" in judged and "3 words" not in judged      # code has judged the count already
    assert "the reply has 9" in model.sent[3]["messages"][-1]["content"]


def test_a_rewrite_that_fails_more_counts_is_dropped():
    model = Model("one two three four", listing({"text": "at most 3 words", "kind": "words", "max": 3}, {"text": "no commas", "kind": "keyword", "word": ",", "max": 0}), "a, b, c, d, e")
    out = asyncio.run(recheck(model, "q"))
    assert out.answer == "one two three four" and not out.rewritten and out.requests == 3


def test_a_list_that_cannot_be_read_keeps_the_draft():
    out = asyncio.run(recheck(Model("draft", "I cannot."), "q"))
    assert out.answer == "draft" and out.constraints == [] and out.requests == 2


# --- the benchmark ----------------------------------------------------------------------------------------------------

class OnlyPrompt(dict):
    """A test item that fails on every read that is not the prompt or the id. The id only names the result row."""

    def __init__(self, **item) -> None:
        super().__init__(item)
        self.read: set = set()

    def __getitem__(self, key):
        self.read.add(key)
        assert key in ("prompt", "id"), f"the arm read {key!r}"
        return super().__getitem__(key)

    def _refuse(self, *a, **k):
        raise AssertionError("the arm read the whole item")

    get = items = values = keys = copy = __iter__ = __contains__ = pop = setdefault = _refuse


SECRETS = {"gold": "GOLD-SECRET", "rules": "RULE-SECRET", "labels": "LABEL-SECRET", "public": "PUBLIC-SECRET"}


@pytest.fixture
def engine():
    """A stand-in server on a free local port: the real HTTP client talks to it."""
    seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"])).decode()
            seen.append(body)
            content = ('["addition of small numbers"]' if "search queries" in body else
                       listing({"text": "at most 5 words", "kind": "words", "max": 5}) if "Do not answer" in body else r"\boxed{4}")
            data = json.dumps(reply(content)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()
    server.server_close()


def options(url: str, arm: str, *tests: str) -> Namespace:
    return Namespace(url=url, arm=arm, tests=list(tests), label="t", n=0, streams=1, candidates=2, think=0, stress=False, agent_seconds=60)


@pytest.mark.parametrize(("arm", "test"), [("vote", "aime"), ("vote", "aime26"), ("vote", "hmmt"), ("recheck", "ifbench")])
def test_the_new_arms_see_only_what_a_user_sends(engine, tmp_path, monkeypatch, arm, test):
    url, seen = engine
    item = OnlyPrompt(id="1", prompt="What is 2+2?", **SECRETS)
    monkeypatch.setattr(bp, "RAW", tmp_path)
    monkeypatch.setattr(bp.pt, "load", lambda name: [item])
    bp.run(options(url, arm, test))
    row, = bp.rows_of(bp.raw_file("t", arm, test))
    assert item.read == {"id", "prompt"} and seen and not any("SECRET" in body for body in seen)
    assert row["requests"] == len(seen) == 2 and row["tokens"] == 14 and row["prompt_tokens"] == 22 and row["answer"] == r"\boxed{4}"


def test_an_arm_refuses_a_test_it_is_not_for():
    for arm, test in (("vote", "ifbench"), ("recheck", "aime"), ("solve", "aime")):
        with pytest.raises(SystemExit):
            bp.run(options("http://127.0.0.1:1", arm, test))


def test_score_keeps_the_arms_apart_and_shows_their_cost(tmp_path, monkeypatch):
    monkeypatch.setattr(bp, "RAW", tmp_path)
    monkeypatch.setattr(bp, "OUT", tmp_path / "out.json")
    monkeypatch.setattr(bp.pt, "load", lambda name: [{"id": "1", "gold": 4}])
    for arm, answer, cost in (("model", r"\boxed{5}", {}), ("vote", r"\boxed{4}", {"requests": 5, "tokens": 900, "prompt_tokens": 100, "candidates": 3})):
        path = bp.raw_file("t", arm, "aime")
        path.parent.mkdir()
        path.write_text(json.dumps({"id": "1", "answer": answer, "finish": "stop", "think": 0, "tokens": 300, "wall_s": 1.0} | cost) + "\n", "utf-8")
    bp.score(Namespace(label="t", tests=["aime"]))
    rows = {r["arm"]: r for r in json.loads((tmp_path / "out.json").read_text("utf-8"))["rows"]}
    assert (rows["model"]["right"], rows["model"]["requests"], rows["model"]["total_tokens"]) == (0, 1, 300)
    assert (rows["vote"]["right"], rows["vote"]["requests"], rows["vote"]["total_tokens"], rows["vote"]["candidates"]) == (1, 5, 900, [3])
