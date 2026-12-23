"""End-to-end coding agent check: `apex agent -p` solves small repository tasks on a local model.

Each task gets a fresh temporary project. The agent may edit files there and run pytest, nothing else. When it stops, a
hidden check that it never saw runs against the project, so a model that only claims success scores nothing.

Five basic and three hard tasks (--tasks hard) written for this repo: a smoke gate for the agent and model together, not
SWE-bench. None is a Meta-Harness search or held-out task. Needs a running OpenAI-compatible server, for example `apex serve --mode resident-full --run`.
Writes benchmarks/results/agent_tasks.json.
Run: uv run --no-project --with httpx --with pytest python benchmarks/bench_agent_tasks.py --label resident-full --base-url http://127.0.0.1:8080/v1
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks/results/agent_tasks.json"
SETTINGS = {"permissions": {"allow": ["bash(python -m pytest*)", "bash(pytest*)"]}}

INVENTORY = '''class Inventory:
    def __init__(self):
        self._items = {}

    def add(self, name, qty):
        if qty <= 0:
            raise ValueError("qty must be positive")
        self._items[name] = self._items.get(name, 0) + qty

    def remove(self, name, qty):
        if self._items.get(name, 0) < qty:
            raise KeyError(name)
        self._items[name] -= qty

    def count(self, name):
        return self._items.get(name, 0)

    def names(self):
        return sorted(self._items)
'''
TASKS = {
    "fix_failing_test": {
        "files": {
            "stats.py": 'def median(xs):\n    """Median of a non-empty list."""\n    s = sorted(xs)\n    return s[len(s) // 2]\n\n\ndef mean(xs):\n    return sum(xs) / len(xs)\n',
            "test_stats.py": "from stats import mean, median\n\n\ndef test_mean():\n    assert mean([1, 2, 3]) == 2\n\n\ndef test_median_odd():\n    assert median([3, 1, 2]) == 2\n\n\ndef test_median_even():\n    assert median([1, 2, 3, 4]) == 2.5\n"},
        "prompt": "A test in this project fails. Find the bug, fix the source (not the test), and run the tests to confirm.",
        "check": "from stats import median\nassert median([4, 1, 3, 2]) == 2.5 and median([5]) == 5 and median([1, 9]) == 5 and median([3, 1, 2]) == 2"},
    "add_feature": {
        "files": {"inventory.py": INVENTORY, "test_inventory.py": "from inventory import Inventory\n\n\ndef test_add():\n    inv = Inventory()\n    inv.add('bolt', 3)\n    assert inv.count('bolt') == 3\n"},
        "prompt": "Add a method `transfer(self, other, name, qty)` to Inventory that moves qty of an item into another Inventory. If there is not enough stock it must raise KeyError and leave both inventories unchanged. Add a test for it and run the tests.",
        "check": "from inventory import Inventory\na, b = Inventory(), Inventory()\na.add('x', 5)\na.transfer(b, 'x', 2)\nassert (a.count('x'), b.count('x')) == (3, 2)\ntry:\n    a.transfer(b, 'x', 9)\nexcept KeyError:\n    pass\nelse:\n    raise AssertionError('no KeyError')\nassert (a.count('x'), b.count('x')) == (3, 2)\nassert 'transfer' in open('test_inventory.py').read()"},
    "find_across_files": {
        "files": {
            "app/__init__.py": "", "app/config.py": "DEFAULTS = {'retries': 3, 'timeout_s': 30}\n\n\ndef get(name, overrides=None):\n    return (overrides or {}).get(name) or DEFAULTS[name]\n",
            "app/client.py": "from app.config import get\n\n\ndef plan(overrides=None):\n    \"\"\"Number of attempts: the first try plus the retries.\"\"\"\n    return 1 + get('retries', overrides)\n",
            "app/report.py": "from app.client import plan\n\n\ndef line(overrides=None):\n    return f'attempts={plan(overrides)}'\n"},
        "prompt": "Users report that setting retries to 0 still retries: app.report.line({'retries': 0}) returns 'attempts=4' but should return 'attempts=1'. Find the cause and fix it.",
        "check": "from app.report import line\nfrom app.config import get\nassert line({'retries': 0}) == 'attempts=1' and line() == 'attempts=4' and line({'retries': 5}) == 'attempts=6'\nassert get('timeout_s', {'timeout_s': 0}) == 0"},
    "rename_across_files": {
        "files": {
            "shop/__init__.py": "from shop.cart import calc_total\n\n__all__ = ['calc_total']\n",
            "shop/cart.py": "def calc_total(prices, tax=0.0):\n    return round(sum(prices) * (1 + tax), 2)\n",
            "shop/invoice.py": "from shop.cart import calc_total\n\n\ndef invoice(prices):\n    return {'lines': len(prices), 'total': calc_total(prices, tax=0.2)}\n",
            "test_shop.py": "from shop import calc_total\nfrom shop.invoice import invoice\n\n\ndef test_total():\n    assert calc_total([1, 2]) == 3\n\n\ndef test_invoice():\n    assert invoice([10]) == {'lines': 1, 'total': 12.0}\n"},
        "prompt": "Rename the function `calc_total` to `cart_total` everywhere in this project, including the tests, then run the tests.",
        "check": "import pathlib\nfrom shop import cart_total\nfrom shop.invoice import invoice\nassert cart_total([1, 2]) == 3 and invoice([10])['total'] == 12.0\nassert not [p for p in pathlib.Path('.').rglob('*.py') if 'calc_total' in p.read_text()]"},
    "write_module": {
        "files": {"README.md": "# durations\n\n`durations.parse(text)` turns text like `1h30m`, `45s` or `2d` into seconds (int).\nUnits: d, h, m, s. Each unit appears at most once, in that order.\nAnything else, including an empty string, raises ValueError.\n"},
        "prompt": "Implement the durations module that README.md describes, in durations.py, with tests in test_durations.py. Run the tests.",
        "check": "from durations import parse\nassert parse('1h30m') == 5400 and parse('45s') == 45 and parse('2d') == 172800 and parse('1d1h1m1s') == 90061\nfor bad in ('', '10', 'h', '5x', '1m1h', '1h1h', '1h 30m'):\n    try:\n        parse(bad)\n    except ValueError:\n        continue\n    raise AssertionError(bad)\nassert 'def test' in open('test_durations.py').read()"},
}

SYMBOLS = (ROOT / "apex_harness/context_pager/symbols.py").read_text("utf-8")
BLOCK_STATE = "code, in_block = _strip_code_noise(lines[i], in_block)"      # appears once, in _brace_end
SYMBOLS_BUG = SYMBOLS.replace(BLOCK_STATE, "code, _ = _strip_code_noise(lines[i], False)").replace("    in_block = False\n    for i in", "    for i in")
HARD_TASKS = {
    # one planted bug in a real 524-line module of this repo, larger than one tool result in an 8K window
    "bug_in_large_file": {
        "files": {"symbols.py": SYMBOLS_BUG, "test_symbols.py": "from symbols import extract_symbols\n\n\ndef test_simple_function():\n    found = extract_symbols('a.js', 'function f() {\\n  return 1;\\n}\\n')\n    assert [(s.name, s.end_line) for s in found] == [('f', 3)]\n"},
        "prompt": "extract_symbols in symbols.py reports a wrong end_line for a JavaScript function when a multi-line /* ... */ comment inside its body contains a closing brace on its own line: the function ends too early. Find the cause, fix it, add a test for it to test_symbols.py and run the tests.",
        "check": "from symbols import extract_symbols\n"
                 "src = 'function f() {\\n  /*\\n   }\\n  */\\n  return 1;\\n}\\nfunction g() {\\n  /* { */ return 2;\\n}\\n'\n"
                 "assert [(s.name, s.end_line) for s in extract_symbols('a.js', src)] == [('f', 6), ('g', 9)]\n"
                 "assert [s.name for s in extract_symbols('a.py', 'def h():\\n    pass\\n')] == ['h']\n"
                 "assert open('test_symbols.py').read().count('def test') >= 2"},
    "three_bugs": {
        "files": {
            "text/__init__.py": "",
            "text/slug.py": "import re\n\n\ndef slugify(title):\n    \"\"\"'Hello, World!' -> 'hello-world'\"\"\"\n    return re.sub(r'[^a-z0-9]', '-', title.lower())\n",
            "text/pages.py": "def paginate(items, size):\n    \"\"\"Split items into pages of at most `size`; the last page may be shorter.\"\"\"\n    return [items[i * size:(i + 1) * size] for i in range(len(items) // size)]\n",
            "text/pairs.py": "def parse_pairs(line):\n    \"\"\"'a=1;b=x=y' -> {'a': '1', 'b': 'x=y'}; empty parts are ignored.\"\"\"\n    return dict(part.split('=') for part in line.split(';'))\n",
            "test_text.py": "from text.pages import paginate\nfrom text.pairs import parse_pairs\nfrom text.slug import slugify\n\n\ndef test_slug():\n    assert slugify('Hello, World!') == 'hello-world'\n\n\ndef test_pages():\n    assert paginate([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\n\n\ndef test_pairs():\n    assert parse_pairs('a=1;b=x=y') == {'a': '1', 'b': 'x=y'}\n"},
        "prompt": "All tests in this project fail. Fix the source so that every function does what its docstring says, not only what the tests check. Do not change the tests. Run them to confirm.",
        "check": "from text.pages import paginate\nfrom text.pairs import parse_pairs\nfrom text.slug import slugify\n"
                 "assert slugify('  A  --  b! ') == 'a-b' and slugify('Hello, World!') == 'hello-world'\n"
                 "assert paginate([1, 2, 3], 2) == [[1, 2], [3]] and paginate([1, 2], 2) == [[1, 2]] and paginate([], 3) == []\n"
                 "assert parse_pairs('a=1;;b=x=y;') == {'a': '1', 'b': 'x=y'} and parse_pairs('') == {}"},
    "feature_across_files": {
        "files": {
            "todo/__init__.py": "",
            "todo/store.py": "import json\nfrom pathlib import Path\n\n\ndef load(path):\n    p = Path(path)\n    return json.loads(p.read_text()) if p.exists() else []\n\n\ndef save(path, items):\n    Path(path).write_text(json.dumps(items))\n\n\ndef add(path, title):\n    items = load(path)\n    items.append({'title': title, 'done': False})\n    save(path, items)\n",
            "todo/render.py": "def render(items):\n    return '\\n'.join(f\"[{'x' if i['done'] else ' '}] {i['title']}\" for i in items)\n",
            "todo/cli.py": "import argparse\n\nfrom todo import store\nfrom todo.render import render\n\n\ndef main(argv=None):\n    ap = argparse.ArgumentParser(prog='todo')\n    ap.add_argument('--file', default='todo.json')\n    sub = ap.add_subparsers(dest='cmd', required=True)\n    p_add = sub.add_parser('add')\n    p_add.add_argument('title')\n    sub.add_parser('list')\n    args = ap.parse_args(argv)\n    if args.cmd == 'add':\n        store.add(args.file, args.title)\n    else:\n        print(render(store.load(args.file)))\n    return 0\n",
            "test_todo.py": "from todo.cli import main\n\n\ndef test_add_and_list(tmp_path, capsys):\n    f = str(tmp_path / 't.json')\n    main(['--file', f, 'add', 'milk'])\n    main(['--file', f, 'list'])\n    assert capsys.readouterr().out == '[ ] milk\\n'\n"},
        "prompt": "Add priorities to this todo program. `add TITLE --priority high|normal|low` stores a priority (default normal). `list --priority high` shows only items with that priority. `list` shows ` (high)` or ` (low)` after the title, and nothing for normal. Files saved by the old version have no priority field and must still load as normal. Add tests and run them.",
        "check": "import contextlib, io, json, pathlib\nfrom todo.cli import main\n"
                 "pathlib.Path('old.json').write_text(json.dumps([{'title': 'old', 'done': True}]))\n"
                 "def out(*a):\n    b = io.StringIO()\n    with contextlib.redirect_stdout(b):\n        main(['--file', 'old.json', *a])\n    return b.getvalue().strip()\n"
                 "main(['--file', 'old.json', 'add', 'tax', '--priority', 'high'])\nmain(['--file', 'old.json', 'add', 'milk'])\n"
                 "assert out('list') == '[x] old\\n[ ] tax (high)\\n[ ] milk', out('list')\n"
                 "assert out('list', '--priority', 'high') == '[ ] tax (high)' and out('list', '--priority', 'normal') == '[x] old\\n[ ] milk'"},
}


def scrub(events: list[dict], names: dict[str, str]) -> list[dict]:
    """Tool output holds absolute paths, which name the user's account; the result file is public."""
    text = json.dumps(events)
    for path, name in names.items():
        for form in (json.dumps(path)[1:-1], json.dumps(json.dumps(path)[1:-1])[1:-1], path.replace("\\", "/")):
            text = text.replace(form, name)
    return json.loads(text)


def hidden_check(project: Path, code: str) -> str:
    r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, '.')\n" + code], cwd=project, capture_output=True, text=True, timeout=30)
    return "pass" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["nonzero exit"])[-1][:200]


def run_task(name: str, a: argparse.Namespace) -> dict:
    task = (TASKS | HARD_TASKS)[name]
    with tempfile.TemporaryDirectory(prefix="apex_agent_") as tmp:
        project = Path(tmp)
        for path, text in task["files"].items():
            (project / path).parent.mkdir(parents=True, exist_ok=True)
            (project / path).write_text(text, "utf-8")
        (project / ".apex").mkdir()
        (project / ".apex/settings.json").write_text(json.dumps(SETTINGS), "utf-8")
        cmd = [sys.executable, "-m", "apex_harness", "agent", "-p", task["prompt"], "--workspace", tmp, "--base-url", a.base_url,
               "--permission-mode", "acceptEdits", "--trust-project", "--session-id", f"bench-{name}", "--max-turns", str(a.max_turns)]
        t0 = time.perf_counter()
        try:
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=a.timeout,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            stdout, stderr = r.stdout, r.stderr
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout or ""  # str or bytes, depending on the platform
            stdout, stderr = out if isinstance(out, str) else out.decode("utf-8", "replace"), "timeout"
        wall = time.perf_counter() - t0
        events = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
        events = scrub(events, {tmp: "<project>", str(ROOT): "<repo>", str(Path.home()): "<home>", Path.home().name: "<user>"})
        final = next((e for e in reversed(events) if e.get("type") == "result"), {"subtype": "no_result", "result": stderr[-300:]})
        return {"task": name, "check": hidden_check(project, task["check"]).replace(tmp, "<project>"), "agent_says": final["subtype"], "turns": final.get("num_turns"),
                "wall_s": round(wall, 1), "tools": [e["tool"] + ("!" if e["is_error"] else "") for e in events if e.get("type") == "tool_result"],
                "denials": final.get("permission_denials"), "answer": str(final.get("result"))[:600], "events": events}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--tasks", nargs="+", choices=[*TASKS, *HARD_TASKS, "hard"], default=list(TASKS))
    ap.add_argument("--max-turns", type=int, default=15)
    ap.add_argument("--timeout", type=float, default=600)
    a = ap.parse_args()
    doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {"rows": []}
    row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "label": a.label, "passed": 0, "total": 0, "tasks": []}
    doc["rows"].append(row)
    for name in list(HARD_TASKS) if a.tasks == ["hard"] else a.tasks:
        t = run_task(name, a)
        row["tasks"].append(t)
        row["passed"], row["total"] = sum(x["check"] == "pass" for x in row["tasks"]), len(row["tasks"])
        OUT.write_text(json.dumps(doc, indent=1) + "\n", "utf-8")
        print(name, "|", t["check"], "| agent:", t["agent_says"], "| turns", t["turns"], "|", t["wall_s"], "s |", " ".join(t["tools"]), flush=True)
    print(a.label, f"{row['passed']}/{row['total']}", round(sum(t["wall_s"] for t in row["tasks"])), "s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
