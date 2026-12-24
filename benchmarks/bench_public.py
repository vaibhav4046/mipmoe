"""Give a running local model the public tests of `public_tests.py`, then score them.

    python -u benchmarks/bench_public.py run   --label fast --tests gpqa aime ifbench lcb --n 40
    python -u benchmarks/bench_public.py run   --label fast --tests lcb --n 40 --arm agent
    python -u benchmarks/bench_public.py run   --label fast --tests aime aime26 hmmt --n 0 --arm vote --candidates 3
    python -u benchmarks/bench_public.py run   --label fast --tests ifbench --n 40 --arm recheck
    python -u benchmarks/bench_public.py run   --label fast --tests medx legal omni --n 40 --arm openbook
    python -u benchmarks/bench_public.py score --label fast

The openbook arm sends search queries to Wikipedia and arXiv. Its rows say "open book": it is another exam than the published one.
`run` needs an OpenAI-compatible server and continues where it stopped. `score` needs no server. Raw answers stay in
.apex_work/public, because the authors of GPQA ask people not to publish its questions; the result file holds ids and verdicts.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import httpx

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import public_tests as pt  # noqa: E402

from apex_harness.agent.client import HttpChatClient  # noqa: E402
from apex_harness.agent.openbook import openbook  # noqa: E402
from apex_harness.agent.recheck import recheck  # noqa: E402
from apex_harness.agent.solve import Limits, solve  # noqa: E402
from apex_harness.agent.vote import vote  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / ".apex_work/public"
OUT = ROOT / "benchmarks/results/public_tests.json"
TESTS = ("gpqa", "aime", "ifbench", "lcb", "lcr", "omni", "aime26", "hmmt", "medx", "legal", "bfcl")
ANSWER_TOKENS = 4096
AGENT_GOAL = ("Solve the problem below in Python. Write the solution to solution.py. `python -m pytest -q` tries the examples; fix the solution until they pass. "
              "Hidden tests check larger inputs too, so the solution must also be fast enough.")
AGENT_SETTINGS = {"permissions": {"allow": ["bash(python -m pytest*)", "bash(pytest*)"]}}
ARM_TESTS = {"model": TESTS, "agent": ("lcb",), "solve": ("lcb",), "vote": ("aime", "aime26", "hmmt"), "recheck": ("ifbench",),
             "openbook": ("medx", "legal", "omni")}      # never gpqa: its authors ask that its questions are not put online


def ask(item: dict, a: argparse.Namespace) -> dict:
    think = {"thinking_budget_tokens": a.think} if a.think else {"chat_template_kwargs": {"enable_thinking": False}}
    r = httpx.post(a.url + "/v1/chat/completions", timeout=3600, json={
        "model": "local", "temperature": 0.6, "seed": 0, "max_tokens": a.think + ANSWER_TOKENS, "messages": item.get("messages") or [{"role": "user", "content": item["prompt"]}], **think,
        **({"tools": item["tools"]} if item.get("tools") else {})})
    r.raise_for_status()
    d = r.json()
    msg = d["choices"][0]["message"]
    calls = [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"] or "{}")} for c in msg.get("tool_calls") or []]
    return {"answer": json.dumps(calls) if calls else msg.get("content") or "", "reasoning_chars": len(msg.get("reasoning_content") or ""), "finish": d["choices"][0]["finish_reason"],
            "requests": 1, "tokens": d["usage"]["completion_tokens"], "prompt_tokens": d["usage"].get("prompt_tokens"), "tok_s":d.get("timings", {}).get("predicted_per_second")}


def example_test(item: dict) -> str:
    cases = [(c["input"], c["output"]) for c in item["public"]]
    if item["func"]:
        return ("import json\n\nimport pytest\nfrom solution import Solution\n\n\n@pytest.mark.parametrize(('args', 'want'), " + repr(cases) + ")\ndef test_example(args, want):\n"
                f"    assert Solution().{item['func']}(*[json.loads(x) for x in args.split('\\n')]) == json.loads(want)\n")
    return ("import subprocess\nimport sys\n\nimport pytest\n\n\n@pytest.mark.parametrize(('given', 'want'), " + repr(cases) + ")\ndef test_example(given, want):\n"
            "    r = subprocess.run([sys.executable, 'solution.py'], input=given, capture_output=True, text=True, timeout=10)\n    assert r.stdout.split() == want.split(), r.stderr\n")


def ask_agent(item: dict, a: argparse.Namespace) -> dict:
    with tempfile.TemporaryDirectory(prefix="public_", ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        kind = f"Use this starter code:\n```python\n{item['starter']}\n```" if item["func"] else "The program reads stdin and writes stdout."
        (folder / "test_examples.py").write_text(example_test(item), "utf-8")
        (folder / ".apex").mkdir()
        (folder / ".apex/settings.json").write_text(json.dumps(AGENT_SETTINGS), "utf-8")
        cmd = [sys.executable, "-m", "apex_harness", "agent", "-p", f"{AGENT_GOAL}\n\n{kind}\n\n<problem>\n{item['question']}\n</problem>", "--workspace", tmp, "--base-url", a.url + "/v1", "--permission-mode", "acceptEdits",
               "--trust-project", "--session-id", f"public-{item['id']}", "--max-turns", "25", "--check", "python -m pytest -q", "--think", str(a.think)]
        finish, turns = "timeout", None
        try:
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=a.agent_seconds, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            log = RAW / f"{a.label}--agent" / "transcripts"
            log.mkdir(exist_ok=True)
            (log / f"{item['id']}.jsonl").write_text(r.stdout, "utf-8")
            last = next((json.loads(line) for line in reversed(r.stdout.splitlines()) if line.startswith("{") and '"result"' in line), {})
            finish, turns = last.get("subtype", "no_result"), last.get("num_turns")
        except subprocess.TimeoutExpired:
            pass
        solution = folder / "solution.py"
        code = solution.read_text("utf-8", errors="replace") if solution.exists() else ""
        return {"answer": f"```python\n{code}\n```" if code else "", "finish": finish, "turns": turns}


def ask_solve(item: dict, a: argparse.Namespace) -> dict:
    """`apex solve`: the same prompt as the bare model gets, plus the check, repairs and fresh attempts."""
    with tempfile.TemporaryDirectory(prefix="public_", ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        (folder / "test_examples.py").write_text(example_test(item), "utf-8")
        out = asyncio.run(solve(HttpChatClient(a.url + "/v1"), item["prompt"], "solution.py", f'"{sys.executable}" -m pytest -q -x -p no:cacheprovider', folder,
                                limits=Limits(think=a.think, answer=ANSWER_TOKENS, seconds=a.agent_seconds, candidates=a.candidates, stress=a.stress)))
        if out.reason.startswith("model error"):
            raise RuntimeError(out.reason)      # a broken engine is no wrong answer
        solution = folder / "solution.py"
        code = solution.read_text("utf-8", errors="replace") if solution.exists() else ""
        return {"answer": f"```python\n{code}\n```" if code else "", "finish": out.reason, "turns": out.requests, "requests": out.requests, "tokens": out.tokens, "checks": out.checks,
                "attempts": out.attempts, "rescued": out.rescued, "stress": out.stress}


def ask_vote(item: dict, a: argparse.Namespace) -> dict:
    """Gets the prompt and nothing else of the item."""
    out = asyncio.run(vote(HttpChatClient(a.url + "/v1"), item["prompt"], candidates=a.candidates, think=a.think, answer=ANSWER_TOKENS))
    return asdict(out) | {"candidates": a.candidates}


def ask_recheck(item: dict, a: argparse.Namespace) -> dict:
    """Gets the prompt and nothing else of the item. The rules that score IFBench stay with the scorer."""
    return asdict(asyncio.run(recheck(HttpChatClient(a.url + "/v1"), item["prompt"], think=a.think, answer=ANSWER_TOKENS)))


def ask_openbook(item: dict, a: argparse.Namespace) -> dict:
    """Gets the prompt and nothing else of the item. The model writes the search queries; the prompt is not sent to a search."""
    out = asyncio.run(openbook(HttpChatClient(a.url + "/v1"), item["prompt"], think=a.think, answer=ANSWER_TOKENS))
    if out.errors and not out.found:
        raise RuntimeError(f"search failed: {out.errors[0]}")      # an answer without a search is no open book answer
    return asdict(out) | {"book": "open book"}


def raw_file(label: str, arm: str, test: str) -> Path:
    return RAW / f"{label}--{arm}" / f"{test}.jsonl"


def rows_of(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text("utf-8").splitlines()] if p.exists() else []


def run(a: argparse.Namespace) -> None:
    for test in a.tests:
        if test not in ARM_TESTS[a.arm]:
            raise SystemExit(f"the {a.arm} arm is for {', '.join(ARM_TESTS[a.arm])} only")
        p = raw_file(a.label, a.arm, test)
        p.parent.mkdir(parents=True, exist_ok=True)
        done = {r["id"] for r in rows_of(p)}
        todo = [i for i in pt.sample(pt.load(test), a.n) if i["id"] not in done]
        t0 = time.perf_counter()

        def one(item: dict) -> dict:
            t = time.perf_counter()
            return {"id": item["id"], "think": a.think, "streams": a.streams, **{"model": ask, "agent": ask_agent, "solve": ask_solve, "vote": ask_vote, "recheck": ask_recheck, "openbook": ask_openbook}[a.arm](item, a), "wall_s": round(time.perf_counter() - t, 1)}

        with ThreadPoolExecutor(a.streams) as ex, p.open("a", encoding="utf-8", newline="\n") as f:
            for row in ex.map(one, todo):
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(test, row["id"][:12], row["finish"], row.get("tokens") or row.get("turns"), f"{row['wall_s']} s", flush=True)
        print(f"{test}: {len(todo)} asked in {time.perf_counter() - t0:.0f} s, {len(done)} were there already", flush=True)


def summary(label: str, arm: str, test: str, rows: list[dict], verdicts: list[str]) -> dict:
    right, n = verdicts.count("pass"), len(rows)
    low, high = pt.interval(right, n)
    asked = [r.get("requests", 1 if arm == "model" else r.get("turns") if arm == "solve" else None) for r in rows]      # older rows have no count
    used = [r["tokens"] for r in rows if r.get("tokens") is not None]
    return {"at": datetime.datetime.now().isoformat(timespec="seconds"), "label": label, "arm": arm, "test": test, "right": right, "n": n, "score": round(100 * right / n, 1),
            "range_95": [round(100 * low, 1), round(100 * high, 1)], "cut_off": sum(r["finish"] in ("length", "timeout", "out of time") for r in rows), "think_limit": sorted({r["think"] for r in rows}),
            "median_tokens": statistics.median(t) if (t := [r["tokens"] for r in rows if r.get("tokens")]) else None, "median_wall_s": statistics.median(r["wall_s"] for r in rows),
            "requests": None if None in asked else sum(asked), "total_tokens": sum(used) if len(used) == n else None,
            **({"candidates": sorted({r["candidates"] for r in rows})} if arm == "vote" else {}),
            "book": "open book" if arm == "openbook" else "closed book",
            **({"dropped_results": sum(r["dropped"] for r in rows), "refused_queries": sum(r["refused"] for r in rows), "without_pages": sum(not r["sources"] for r in rows)} if arm == "openbook" else {}),
            "median_tok_s":round(statistics.median(s), 1) if (s := [r["tok_s"] for r in rows if r.get("tok_s")]) else None,
            "verdicts": {r["id"]: v for r, v in zip(rows, verdicts, strict=True)}}


def score(a: argparse.Namespace) -> None:
    doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {"rows": []}
    for folder in sorted(RAW.glob(f"{a.label}--*")):
        arm = folder.name.rsplit("--", 1)[1]
        for test in a.tests:
            rows = rows_of(folder / f"{test}.jsonl")
            if not rows:
                continue
            items = {i["id"]: i for i in pt.load(test)}
            with ThreadPoolExecutor(4) as ex:
                verdicts = list(ex.map(lambda r, t=test, i=items: pt.grade(t, i[r["id"]], r["answer"]), rows))
            judge_file = folder / f"{test}.judge.json"      # {"judge": name, "verdicts": {id: true or false}}
            judge = json.loads(judge_file.read_text("utf-8")) if judge_file.exists() else {"judge": None, "verdicts": {}}
            verdicts = [pt.judged(v, r["id"], judge["verdicts"]) for r, v in zip(rows, verdicts, strict=True)]
            if "judge" in verdicts:
                open_ = [{"id": r["id"], "gold": items[r["id"]]["gold"], "answer": r["answer"][-2000:]} for r, v in zip(rows, verdicts, strict=True) if v == "judge"]
                (folder / f"{test}.to_judge.json").write_text(json.dumps(open_, indent=1), "utf-8")
                print(f"{test}: {len(open_)} answers wait for a judge in {folder / f'{test}.to_judge.json'}", flush=True)
                continue
            row = summary(a.label, arm, test, rows, verdicts) | ({"judge": judge["judge"]} if judge["judge"] else {})
            doc["rows"] = [r for r in doc["rows"] if (r["label"], r["arm"], r["test"]) != (a.label, arm, test)] + [row]
            print({k: v for k, v in row.items() if k not in ("verdicts", "at")}, flush=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n", "utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["run", "score"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--tests", nargs="+", choices=TESTS, default=list(TESTS))
    ap.add_argument("--n", type=int, default=40, help="questions per test, 0 = all")
    ap.add_argument("--arm", choices=list(ARM_TESTS), default="model")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--candidates", type=int, default=1, help="solve arm: drafts asked at once; vote arm: independent attempts")
    ap.add_argument("--stress", action="store_true", help="solve arm: compare with a slow solution on random inputs")
    ap.add_argument("--think", type=int, default=8192, help="reasoning limit in tokens, 0 = no reasoning")
    ap.add_argument("--agent-seconds", type=float, default=900)
    a = ap.parse_args()
    {"run": run, "score": score}[a.action](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
