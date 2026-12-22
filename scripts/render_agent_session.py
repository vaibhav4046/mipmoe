"""Draw one saved agent session as an SVG for the README. Every line comes from benchmarks/results/agent_tasks.json.

    python scripts/render_agent_session.py --at 2026-12-22T00:32:15 --task fix_failing_test
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import textwrap
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results/agent_tasks.json"
OUT = ROOT / "docs/assets/agent_session.svg"
WIDTH, LINE, COLUMNS, LEFT = 920, 21, 98, 28
INK, DIM, ACCENT, RED, GREEN = "#e8e6e3", "#8b8f98", "#e0a458", "#ec7a7a", "#7fc98f"


def task_prompt(name: str) -> str:
    spec = importlib.util.spec_from_file_location("bench_agent_tasks", ROOT / "benchmarks/bench_agent_tasks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TASKS[name]["prompt"]


def wrap(text: str, color: str, indent: str = "") -> list[tuple[str, str]]:
    return [(indent + line, color) for line in textwrap.wrap(text.replace("`", ""), COLUMNS - len(indent))]


def tool_lines(event: dict) -> list[tuple[str, str]]:
    args, output = event["arguments"], event["content"].strip()
    label = args.get("command") or args.get("path") or args.get("pattern") or ""
    lines = [(f"{event['tool']}  {label}", ACCENT)]
    if event["tool"] == "edit_file":
        old, new = args["old"].splitlines(), args["new"].splitlines()
        while old and new and old[0] == new[0]:
            old, new = old[1:], new[1:]
        return lines + [(f"  - {x}", RED) for x in old] + [(f"  + {x}", GREEN) for x in new]
    if event["tool"] == "bash" and "pytest" in label:
        found = [x.strip("= ") for x in output.splitlines() if x.startswith("FAILED") or (x.startswith("=") and (" passed" in x or " failed" in x))]
        return lines + [(f"  {x}", RED if "ailed" in x or "FAILED" in x else GREEN) for x in found]
    if event["is_error"]:
        return lines + [("  refused: needs approval", DIM)]
    return lines


def session_lines(task: dict) -> list[tuple[str, str]]:
    lines = wrap(f'$ mipmoe agent -p "{task_prompt(task["task"])}"', INK) + [("", INK)]
    for event in task["events"]:
        if event["type"] == "tool_result":
            lines += tool_lines(event)
        elif event["type"] == "assistant" and event["text"] and event["tool_calls"]:
            lines += [("", INK), *wrap(event["text"], INK), ("", INK)]
    return lines + [("", INK), *wrap(task["answer"].split("\n\n")[0], INK)]


def render(task: dict, title: str) -> str:
    lines = session_lines(task)
    height = 74 + LINE * len(lines)
    body = "\n".join(
        f'<text x="{LEFT}" y="{72 + i * LINE}" fill="{color}" xml:space="preserve">{escape(text)}</text>'
        for i, (text, color) in enumerate(lines) if text)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" role="img" '
            f'aria-label="{escape(title)}" font-family="ui-monospace, Consolas, Menlo, monospace" font-size="14">\n'
            f'<rect width="{WIDTH}" height="{height}" rx="8" fill="#17181c"/>\n'
            f'<text x="{LEFT}" y="30" fill="{DIM}" font-size="13">{escape(title)}</text>\n'
            f'<path d="M0 44H{WIDTH}" stroke="#2b2d34"/>\n{body}\n</svg>\n')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--at", required=True, help="the row's `at` value")
    ap.add_argument("--task", required=True)
    a = ap.parse_args()
    row = next(r for r in json.loads(RESULTS.read_text("utf-8"))["rows"] if r["at"] == a.at)
    task = next(t for t in row["tasks"] if t["task"] == a.task)
    if task["check"] != "pass":
        raise SystemExit(f"{a.task} did not pass in that row")
    OUT.write_text(render(task, f"Qwen4-35B-A3B, unpruned, on an RTX 3050 6 GB laptop. Whole task: {task['wall_s']:.0f} s."), "utf-8", newline="\n")
    print(OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
