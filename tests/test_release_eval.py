"""Release-eval tests: promotion, one held-out open per candidate, empty refusal."""
from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meta_harness import mh_loop, release_eval  # noqa: E402

# Tiny harness: forwards context+question to whatever backend URL it gets.
FIXTURE_HARNESS = '''
import json
import urllib.request


class Harness:
    def __init__(self, config, backend_url=None):
        self.config = dict(config or {})
        self.backend_url = (backend_url or "http://127.0.0.1:8088").rstrip("/")

    def answer(self, task):
        prompt = "\\n\\n".join(
            part for part in (str(task.get("context") or ""), str(task.get("question") or "")) if part
        )
        payload = {
            "model": "mock",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(self.config.get("max_tokens", 16)),
            "temperature": 0.0,
            "stream": False,
        }
        request = urllib.request.Request(
            self.backend_url + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
        text = str((data.get("choices") or [{}])[0].get("message", {}).get("content") or "")
        usage = data.get("usage") or {}
        record = {
            "variant": 0,
            "url": self.backend_url + "/v1/chat/completions",
            "payload": payload,
            "status": 200,
            "response": data,
            "text": text,
            "wall_s": 0.002,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
        }
        return {"text": text, "requests": [record], "swarm_wall_s": 0.0}
'''


@pytest.fixture
def backend():
    server = mh_loop.MockBackend().start()
    try:
        yield server
    finally:
        server.stop()


def build_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Two frontier candidates and two held-out tasks the mock can solve.

    cand_high keeps max_tokens=16 and passes both tasks; cand_low truncates
    completions to 4 chars (max_tokens=1) and fails the exact_line task.
    """
    candidates = tmp_path / "candidates"
    for name, max_tokens in (("cand_high", 16), ("cand_low", 1)):
        directory = candidates / name
        directory.mkdir(parents=True)
        (directory / "harness.py").write_text(FIXTURE_HARNESS, encoding="utf-8")
        (directory / "config.json").write_text(
            json.dumps({"max_tokens": max_tokens}), encoding="utf-8"
        )

    pareto = {
        "objectives": [],
        "frontier": [
            {"candidate": "cand_low", "metrics": {"task_pass_rate": 0.5}},
            {"candidate": "cand_high", "metrics": {"task_pass_rate": 1.0}},
        ],
        "dropped": [],
    }
    pareto_path = tmp_path / "pareto.json"
    pareto_path.write_text(json.dumps(pareto), encoding="utf-8")

    tasks = [
        {
            "id": "h1_line",
            "context": (
                "SNIPPET:\nalpha = 1\nbeta = 2\ngamma = 3\ndelta = 4\nepsilon = 5\n"
                "zeta = 6\nEND SNIPPET"
            ),
            "question": "Return the 5th line. Reply with the line only.",
            "grader": {"type": "exact_line", "expected": "epsilon = 5"},
        },
        {
            "id": "h2_count",
            "context": "STRING: abab",
            "question": "Count occurrences of 'a'. Answer with a single integer.",
            "grader": {"type": "last_int", "expected": 2},
        },
    ]
    heldout = tmp_path / "tasks_heldout.jsonl"
    heldout.write_text("\n".join(json.dumps(task) for task in tasks) + "\n", encoding="utf-8")
    return pareto_path, heldout, candidates


def _args(pareto: Path, heldout: Path, candidates: Path, out: Path, backend) -> list[str]:
    return [
        "--pareto",
        str(pareto),
        "--heldout",
        str(heldout),
        "--candidates-dir",
        str(candidates),
        "--out",
        str(out),
        "--backend-url",
        backend.url,
    ]


def test_release_eval_promotes_higher_pass_rate(tmp_path, backend):
    pareto, heldout, candidates = build_fixture(tmp_path)
    out = tmp_path / "release_report.json"

    code = release_eval.main(_args(pareto, heldout, candidates, out, backend))

    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["one_shot"] is True
    assert report["verifier"] == "mock"
    assert report["winner"]["candidate"] == "cand_high"
    by_name = {row["candidate"]: row for row in report["candidates"]}
    assert by_name["cand_high"]["task_pass_rate"] == 1.0
    assert by_name["cand_low"]["task_pass_rate"] == 0.5
    assert by_name["cand_high"]["single_stream_tok_s"] is not None
    assert by_name["cand_high"]["mean_context_tokens"] is not None


def test_heldout_opened_once_per_candidate(tmp_path, backend, monkeypatch):
    pareto, heldout, candidates = build_fixture(tmp_path)
    out = tmp_path / "release_report.json"
    opened: list[Path] = []
    real_open = builtins.open

    def counting_open(file, *args, **kwargs):
        if Path(file).resolve() == heldout.resolve():
            opened.append(Path(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(release_eval, "open", counting_open, raising=False)

    assert release_eval.main(_args(pareto, heldout, candidates, out, backend)) == 0
    assert len(opened) == 2  # one open per frontier candidate, no re-reads


def test_release_eval_refuses_empty_pareto(tmp_path, capsys):
    pareto = tmp_path / "pareto.json"
    pareto.write_text(json.dumps({"objectives": [], "frontier": [], "dropped": []}), encoding="utf-8")
    out = tmp_path / "release_report.json"

    code = release_eval.main(
        ["--pareto", str(pareto), "--heldout", str(tmp_path / "missing.jsonl"), "--out", str(out)]
    )

    assert code == 2
    assert "REFUSED" in capsys.readouterr().err
    assert not out.exists()  # refused before any held-out access or report write
