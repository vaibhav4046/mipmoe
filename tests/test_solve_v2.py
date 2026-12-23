"""Trap tests for apex solve v2: syntax prefilter, extra stress check, targeted repair, verified STaR export."""
import asyncio
import json
import sys

from apex_harness.agent.solve import Limits, solve


class FakeModel:
    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.asked: list[dict] = []

    async def __call__(self, payload: dict) -> dict:
        self.asked.append(payload)
        reply = self.replies.pop(0)
        return {"choices": [{"message": {"role": "assistant", "content": reply, "reasoning_content": ""}}], "usage": {"completion_tokens": 12}}


def _block(code: str) -> str:
    return f"```python\n{code}\n```"


def test_syntax_prefilter_catches_bad_python_without_subprocess(tmp_path):
    marker = tmp_path / "ran.txt"
    check = tmp_path / "check.py"
    check.write_text(f"from pathlib import Path\nPath(r'{marker}').write_text('1')\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()

    model = FakeModel(_block("def broken(:\n    pass"), _block("def ok():\n    return 1"))
    out = asyncio.run(solve(model, "Write ok()", "a.py", f'"{sys.executable}" "{check}"', work))
    assert out.passed is True
    assert out.checks == [False, True]
    assert "SyntaxError" in model.asked[1]["messages"][-1]["content"]
    assert "Wait, trace the failing input" in model.asked[1]["messages"][-1]["content"]
    assert marker.exists()  # ran only on the second (valid) draft


def test_extra_check_rejects_sample_overfit_solution(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text("import sys; sys.path.insert(0, '.')\nimport a\nsys.exit(0 if a.double(2) == 4 else 1)\n", encoding="utf-8")
    stress = tmp_path / "stress.py"
    stress.write_text("import sys; sys.path.insert(0, '.')\nimport a\nsys.exit(0 if a.double(7) == 14 else 1)\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()

    overfit = "def double(x):\n    return 4\n"
    real = "def double(x):\n    return x * 2\n"
    model = FakeModel(_block(overfit), _block(real))
    star = tmp_path / "verified_star.jsonl"

    out = asyncio.run(solve(
        model, "Implement double(x)", "a.py", f'"{sys.executable}" "{sample}"', work,
        extra_check=f'"{sys.executable}" "{stress}"',
        star_export_path=star,
    ))
    assert out.passed is True
    assert out.checks == [False, True]
    rows = [json.loads(line) for line in star.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["verified"] is True and "x * 2" in rows[0]["code"]


def test_star_export_never_writes_failed_runs(tmp_path):
    check = tmp_path / "check.py"
    check.write_text("import sys; sys.exit(1)\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    star = tmp_path / "verified_star.jsonl"

    model = FakeModel(_block("x = 1"), _block("x = 2"))
    out = asyncio.run(solve(
        model, "Pass", "a.py", f'"{sys.executable}" "{check}"', work,
        limits=Limits(attempts=1, repairs=1),
        star_export_path=star,
    ))
    assert out.passed is False
    assert not star.exists()
