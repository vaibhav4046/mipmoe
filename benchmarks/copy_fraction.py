"""How much of the coding agent's output repeats text it has already seen? A copy drafter can speed up only that part.

Reads the saved agent transcripts and counts output tokens inside a match of at least 8 tokens with the earlier session.
Tokens are words, symbols and runs of spaces, an approximation of the model's tokenizer. The transcripts do not hold the
model's hidden reasoning, which rarely copies, so the real fraction is lower. CPU only, a few seconds.
Run: python -m benchmarks.copy_fraction   Writes benchmarks/results/copy_fraction.json.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

from benchmarks.bench_agent_tasks import HARD_TASKS, TASKS

ROOT = Path(__file__).resolve().parents[1]
MIN_MATCH = 8
COPY_TOK_S, NEW_TOK_S = 150.0, 45.0   # assumed speeds of the plan; the fraction does not depend on them


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]|\s+", text)


def copied(context: list[str], out: list[str]) -> int:
    """Greedy longest match of `out` against `context` and the part of `out` that is already written."""
    text = context + out
    index: dict[tuple, list[int]] = {}
    for i in range(len(context) - MIN_MATCH + 1):
        index.setdefault(tuple(text[i:i + MIN_MATCH]), []).append(i)
    total, pos, end = 0, len(context), len(text)
    while pos + MIN_MATCH <= end:
        best = 0
        for start in index.get(tuple(text[pos:pos + MIN_MATCH]), []):
            n = MIN_MATCH
            while pos + n < end and text[start + n] == text[pos + n]:
                n += 1
            best = max(best, n)
        step = best or 1
        for i in range(pos - MIN_MATCH + 1, pos - MIN_MATCH + 1 + step):   # windows that are complete by now
            if i >= len(context) - MIN_MATCH + 1:
                index.setdefault(tuple(text[i:i + MIN_MATCH]), []).append(i)
        total, pos = total + best, pos + step
    return total


def session(task: dict) -> tuple[int, int]:
    context = tokens((TASKS | HARD_TASKS)[task["task"]]["prompt"])
    hit = out_n = 0
    for e in task["events"]:
        if e["type"] == "assistant" and e.get("text"):
            out = tokens(e["text"])
        elif e["type"] == "tool_result":
            out = tokens("\n".join(str(v) for v in e["arguments"].values()))
        else:
            continue
        hit, out_n = hit + copied(context, out), out_n + len(out)
        context += out + (tokens(e["content"]) if e["type"] == "tool_result" else [])
    return hit, out_n


def main() -> int:
    assert copied(tokens("a b c d e f g h"), tokens("a b c d e f g h z")) == 15 and copied(tokens("a b"), tokens("c d e f g h i")) == 0
    rows = json.loads((ROOT / "benchmarks/results/agent_tasks.json").read_text("utf-8"))["rows"]
    per_task: dict[str, list[float]] = {}
    hits = total = 0
    for row in rows:
        if row["label"] != "shipped-resident-full-32k":
            continue
        for task in row["tasks"]:
            h, n = session(task)
            hits, total = hits + h, total + n
            per_task.setdefault(task["task"], []).append(h / n)
    f = hits / total
    report = {
        "source": "agent_tasks.json, label shipped-resident-full-32k: 8 tasks x 3 runs, unpruned model",
        "min_match_tokens": MIN_MATCH, "output_tokens": total, "copy_fraction": round(f, 3),
        "per_task_median": {k: round(statistics.median(v), 3) for k, v in per_task.items()},
        "average_tok_s_if_copy_150_and_new_45": round(1 / (f / COPY_TOK_S + (1 - f) / NEW_TOK_S), 1),
        "fraction_needed_for_100_tok_s": round((1 / NEW_TOK_S - 1 / 100) / (1 / NEW_TOK_S - 1 / COPY_TOK_S), 3),
        "note": "upper bound: hidden reasoning is not in the transcripts. The tok/s line is an estimate, not a measurement.",
    }
    (ROOT / "benchmarks/results/copy_fraction.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
