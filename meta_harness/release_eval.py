"""One-shot release evaluation of the Pareto frontier on the held-out set.

W4 rule: the frontier written to pareto.json is evaluated exactly once on
tasks_heldout.jsonl. Nothing here feeds back into the search: no candidate
config or metric is written, and results are only reported.

For every frontier candidate this module opens the held-out file once, reads
it fully, runs the candidate harness once per task, grades each answer with
the same logic as the search evaluator, and records the four metrics. The
winner is the highest pass rate, then the highest single-stream tok/s.

Usage:
  python -m meta_harness.release_eval
  python -m meta_harness.release_eval --dry-run   # in-process mock backend

The real evaluation needs a running backend (MIPMOE_BACKEND_URL).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import statistics
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

HARNESS_ROOT = Path(__file__).resolve().parent
PARETO_PATH = HARNESS_ROOT / "pareto.json"
HELDOUT_PATH = HARNESS_ROOT / "eval" / "tasks_heldout.jsonl"
CANDIDATES_DIR = HARNESS_ROOT / "candidates"
REPORT_PATH = HARNESS_ROOT / "release_report.json"
DEFAULT_BACKEND_URL = "http://127.0.0.1:8088"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class EmptyFrontierError(RuntimeError):
    """pareto.json has nothing to release-evaluate."""


# --- grading -----------------------------------------------------------------
# Reuse the search evaluator's grader verbatim when the package is importable
# so the release numbers mean exactly what the search numbers meant.
try:
    from meta_harness.eval.run_eval import grade  # noqa: E402

    GRADE_SOURCE = "meta_harness.eval.run_eval.grade"
except Exception:  # pragma: no cover - only when the package layout is missing
    GRADE_SOURCE = "copied from meta_harness/eval/run_eval.py"

    def _normalize(text: str) -> str:
        return re.sub(r"\s+", " ", str(text)).strip().strip("`\"'").strip()

    def _squash(text: str) -> str:
        return re.sub(r"\s+", "", str(text)).lower()

    def grade(task: dict, text: str) -> dict:
        """Exact checking against the task grader (no model judge).

        Copied from meta_harness/eval/run_eval.py (grade, _normalize, _squash).
        """
        grader = task.get("grader") or {}
        kind = grader.get("type")
        expected = grader.get("expected")
        answer = str(text or "")
        if kind == "exact_line":
            expected_norm = _normalize(expected)
            lines = [_normalize(line) for line in answer.splitlines() if line.strip()]
            passed = _normalize(answer) == expected_norm or (bool(lines) and lines[-1] == expected_norm)
        elif kind == "last_int":
            ints = re.findall(r"-?\d+", answer)
            passed = bool(ints) and int(ints[-1]) == int(expected)
        elif kind == "contains_any":
            squashed = _squash(answer)
            passed = any(_squash(alternative) in squashed for alternative in expected)
        else:
            passed = _normalize(answer) == _normalize(expected)
        return {"type": kind, "expected": expected, "passed": bool(passed)}


# --- harness loading and backend probing -------------------------------------


def load_harness(candidate_dir: str | Path):
    """Import a candidate's harness.py by path under a unique module name."""
    path = Path(candidate_dir) / "harness.py"
    if not path.is_file():
        raise FileNotFoundError(f"harness.py not found in {candidate_dir}")
    name = f"mh_release_{abs(hash(path.resolve()))}_{os.getpid()}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def probe_verifier(backend_url: str) -> str:
    """Label the backend honestly: mock fixture, real server, or unknown."""
    try:
        with urllib.request.urlopen(backend_url.rstrip("/") + "/health", timeout=5) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))
        return "mock" if data.get("mock") else "real"
    except Exception:
        return "unknown"


# --- held-out access ---------------------------------------------------------


def read_heldout_tasks(path: str | Path) -> list[dict]:
    """Open the held-out file exactly once and parse it.

    There is deliberately no re-read and no per-task file access: one open,
    one read, then plain parsing of the text already in memory.
    """
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    tasks = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            tasks.append(json.loads(line))
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
    return tasks


# --- per-candidate run -------------------------------------------------------


def run_candidate(candidate_dir: str | Path, tasks: list[dict], backend_url: str) -> dict:
    """Run one harness over the held-out tasks and compute the metrics."""
    candidate_dir = Path(candidate_dir)
    module = load_harness(candidate_dir)
    config = json.loads((candidate_dir / "config.json").read_text(encoding="utf-8"))
    harness = module.Harness(config, backend_url=backend_url)

    per_task = []
    prompt_tokens: list[float] = []
    single_tokens = single_wall = 0.0
    swarm_tokens = swarm_wall = 0.0
    for task in tasks:
        task_id = str(task.get("id", "task"))
        public = {key: task[key] for key in ("id", "question", "context") if key in task}
        error = None
        try:
            result = harness.answer(dict(public))
        except Exception as exc:
            result = {"text": "", "requests": [], "swarm_wall_s": 0.0}
            error = f"{type(exc).__name__}: {exc}"
        requests = list(result.get("requests") or [])
        grading = grade(task, result.get("text", ""))
        per_task.append(
            {
                "id": task_id,
                "passed": grading["passed"],
                "answer": result.get("text", ""),
                "grader": grading,
                "error": error,
            }
        )
        for request in requests:
            if request.get("prompt_tokens"):
                prompt_tokens.append(float(request["prompt_tokens"]))
        first = next((request for request in requests if request.get("variant") == 0), None)
        if first:
            single_tokens += float(first.get("completion_tokens") or 0)
            single_wall += float(first.get("wall_s") or 0)
        extra = [request for request in requests if request.get("variant") not in (0, None)]
        if extra:
            swarm_tokens += sum(float(request.get("completion_tokens") or 0) for request in extra)
            swarm_wall += float(
                result.get("swarm_wall_s") or max(float(request.get("wall_s") or 0) for request in extra)
            )

    total = len(per_task)
    passed = sum(1 for item in per_task if item["passed"])
    return {
        "candidate": candidate_dir.name,
        "task_pass_rate": round(passed / total, 4) if total else None,
        "passed": passed,
        "total": total,
        "single_stream_tok_s": round(single_tokens / single_wall, 3) if single_wall > 0 else None,
        "swarm_aggregate_tok_s": round(swarm_tokens / swarm_wall, 3) if swarm_wall > 0 else None,
        "mean_context_tokens": round(statistics.fmean(prompt_tokens), 2) if prompt_tokens else None,
        "per_task": per_task,
        "error": None,
    }


# --- release run -------------------------------------------------------------


def _rank_key(row: dict) -> tuple:
    """Highest pass rate, then single-stream tok/s, then name for determinism."""
    rate = row.get("task_pass_rate")
    tok_s = row.get("single_stream_tok_s")
    return (
        -(rate if isinstance(rate, (int, float)) else -1.0),
        -(tok_s if isinstance(tok_s, (int, float)) else -1.0),
        row.get("candidate") or "",
    )


def run_release(
    pareto_path: str | Path = PARETO_PATH,
    heldout_path: str | Path = HELDOUT_PATH,
    candidates_dir: str | Path = CANDIDATES_DIR,
    out_path: str | Path = REPORT_PATH,
    backend_url: str | None = None,
) -> dict:
    """Evaluate every frontier candidate once and write the release report."""
    pareto = json.loads(Path(pareto_path).read_text(encoding="utf-8"))
    frontier = pareto.get("frontier") or []
    if not frontier:
        raise EmptyFrontierError(f"{pareto_path} has an empty frontier; nothing to release-evaluate")

    backend_url = (backend_url or os.environ.get("MIPMOE_BACKEND_URL") or DEFAULT_BACKEND_URL).rstrip("/")

    rows = []
    for item in frontier:
        name = item.get("candidate")
        # One open of the held-out file per candidate, before any harness runs.
        tasks = read_heldout_tasks(heldout_path)
        try:
            rows.append(run_candidate(Path(candidates_dir) / name, tasks, backend_url))
        except Exception as exc:
            rows.append(
                {
                    "candidate": name,
                    "task_pass_rate": None,
                    "passed": 0,
                    "total": len(tasks),
                    "single_stream_tok_s": None,
                    "swarm_aggregate_tok_s": None,
                    "mean_context_tokens": None,
                    "per_task": [],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    ranked = [row for row in rows if row.get("task_pass_rate") is not None]
    winner = min(ranked, key=_rank_key) if ranked else None
    report = {
        "generated_at": _now(),
        "one_shot": True,
        "grade_source": GRADE_SOURCE,
        "verifier": probe_verifier(backend_url),
        "backend_url": backend_url,
        "pareto": str(pareto_path),
        "heldout": str(heldout_path),
        "candidates": rows,
        "winner": {
            "candidate": winner.get("candidate"),
            "task_pass_rate": winner.get("task_pass_rate"),
            "single_stream_tok_s": winner.get("single_stream_tok_s"),
        }
        if winner
        else None,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print_table(report)
    return report


# --- display -----------------------------------------------------------------


def _fmt(value, digits: int = 3) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.{digits}f}"
    return "n/a"


def print_table(report: dict) -> None:
    print(f"verifier={report['verifier']} backend={report['backend_url']} heldout={report['heldout']}")
    header = f"{'candidate':<58} {'pass_rate':>9} {'passed':>9} {'single_tok_s':>12} {'swarm_tok_s':>11} {'mean_ctx':>9}"
    print(header)
    print("-" * len(header))
    for row in report["candidates"]:
        passed = f"{row.get('passed')}/{row.get('total')}"
        print(
            f"{str(row.get('candidate')):<58} {_fmt(row.get('task_pass_rate'), 4):>9} {passed:>9} "
            f"{_fmt(row.get('single_stream_tok_s')):>12} {_fmt(row.get('swarm_aggregate_tok_s')):>11} "
            f"{_fmt(row.get('mean_context_tokens'), 2):>9}"
        )
        if row.get("error"):
            print(f"  ERROR: {row['error']}")
    winner = report.get("winner")
    print(f"PROMOTED: {winner['candidate']}" if winner else "PROMOTED: none (no candidate produced a pass rate)")


# --- CLI ---------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="One-shot held-out release evaluation of the Pareto frontier."
    )
    parser.add_argument("--pareto", default=str(PARETO_PATH), help="frontier file")
    parser.add_argument("--heldout", default=str(HELDOUT_PATH), help="held-out task JSONL")
    parser.add_argument("--candidates-dir", default=str(CANDIDATES_DIR), help="candidate directories")
    parser.add_argument("--out", default=str(REPORT_PATH), help="release report path")
    parser.add_argument(
        "--backend-url",
        default=os.environ.get("MIPMOE_BACKEND_URL", DEFAULT_BACKEND_URL),
        help="OpenAI-compatible backend (default: MIPMOE_BACKEND_URL)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="start the in-process mock backend; never a real measurement",
    )
    args = parser.parse_args(argv)

    backend = None
    backend_url = args.backend_url
    if args.dry_run:
        from meta_harness.mh_loop import MockBackend

        backend = MockBackend().start()
        backend_url = backend.url
    try:
        run_release(
            pareto_path=args.pareto,
            heldout_path=args.heldout,
            candidates_dir=args.candidates_dir,
            out_path=args.out,
            backend_url=backend_url,
        )
    except EmptyFrontierError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if backend is not None:
            backend.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
