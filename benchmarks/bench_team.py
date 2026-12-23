"""Does a team do larger jobs better than one agent? Same jobs, same hidden checks, three set-ups.

    single        one agent, one context window
    team          planner and workers are the same model, parts run one after the other (no model swap)
    team-workers  the strong model plans and reviews, small models in VRAM do the parts at the same time

Each job has six modules with their own hidden checks, so the score is the share of modules that work. We wrote the jobs
for this comparison and nobody tuned the harness on them. Starts and stops the engine itself.
Run from the repository root: python -m benchmarks.bench_team --arms single team --runs 3
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from apex_harness.agent.client import HttpChatClient
from apex_harness.agent.entry import build_agent
from apex_harness.daemon import profiles
from apex_harness.daemon.engine import EngineSwitch
from apex_harness.swarm.team import Team

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks/results/team_tasks.json"
CHECK = "python -m pytest -q"

TOOLBOX = """# toolbox

A package `toolbox` with six modules. Each function does exactly what is written here.

- `toolbox/roman.py`: `to_roman(n)` for 1 to 3999 and `from_roman(s)`. Anything else raises ValueError, also a non-canonical form such as `IIII` or `VX`.
- `toolbox/lru.py`: class `LRU(capacity)` with `get(key, default=None)`, `put(key, value)`, `len()` and `keys()` from least to most recently used. `get` and `put` both count as use. A capacity below 1 raises ValueError.
- `toolbox/intervals.py`: `merge(pairs)` returns sorted, merged closed integer intervals as tuples; touching ones such as (1, 2) and (3, 4) merge. `gaps(pairs)` returns the closed integer intervals between them. A pair with start > end raises ValueError.
- `toolbox/table.py`: `parse(text)` reads a Markdown table into a list of dicts, with cells stripped and `\\|` as a literal pipe. `render(rows)` writes one back with columns in the order of the first row, padded to equal width, so that `parse(render(rows)) == rows`.
- `toolbox/glob.py`: `match(pattern, path)` with `?` (one character except `/`), `*` (any run except `/`), `**` (any run including `/`) and `[abc]`, `[a-z]`, `[!a]`. The whole path must match. Do not use fnmatch or glob.
- `toolbox/backoff.py`: `delays(count, base=1.0, factor=2.0, limit=60.0)` returns the list of waits, each capped at limit. `retry(call, attempts, sleep, on=(Exception,))` calls until success, sleeps `delays(...)` between tries, and raises the last error.

Write tests for every module in `tests/`.
"""
TOOLBOX_CHECKS = {
    "roman": "from toolbox.roman import *\nassert to_roman(1994)=='MCMXCIV' and to_roman(3999)=='MMMCMXCIX'\nassert all(from_roman(to_roman(n))==n for n in range(1,4000))\nfor f,a in ((to_roman,0),(to_roman,4000),(from_roman,'IIII'),(from_roman,'VX'),(from_roman,''),(from_roman,'ABC')):\n    try: f(a)\n    except ValueError: continue\n    raise AssertionError(a)",
    "lru": "from toolbox.lru import LRU\nc=LRU(2); c.put('a',1); c.put('b',2); assert c.get('a')==1; c.put('c',3)\nassert c.get('b') is None and list(c.keys())==['a','c'] and len(c)==2\nc.put('a',9); c.put('d',4); assert c.get('c','x')=='x' and c.get('a')==9\ntry: LRU(0)\nexcept ValueError: pass\nelse: raise AssertionError",
    "intervals": "from toolbox.intervals import *\nassert merge([(5,7),(1,2),(3,4),(6,9)])==[(1,9)] or merge([(5,7),(1,2),(3,4),(6,9)])==[(1,4),(5,9)] and False\nassert merge([(1,2),(4,5)])==[(1,2),(4,5)] and merge([])==[] and merge([(1,10),(2,3)])==[(1,10)]\nassert gaps([(1,2),(5,6),(10,10)])==[(3,4),(7,9)] and gaps([(1,2),(3,4)])==[]\ntry: merge([(2,1)])\nexcept ValueError: pass\nelse: raise AssertionError",
    "table": "from toolbox.table import *\nassert parse('| a | b |\\n|---|:--:|\\n| 1 | x \\\\| y |\\n|  | z |')==[{'a':'1','b':'x | y'},{'a':'','b':'z'}]\nrows=[{'name':'a|b','n':'1'},{'name':'long value','n':''}]\nassert parse(render(rows))==rows\nassert len({len(l) for l in render(rows).strip().splitlines()})==1",
    "glob": "from toolbox.glob import match\nfor p,s,w in (('*.py','a.py',1),('*.py','d/a.py',0),('**/*.py','d/e/a.py',1),('?.t','a.t',1),('?.t','/.t',0),('[!a]x','bx',1),('[!a]x','ax',0),('[a-c]1','b1',1),('a','ab',0),('a.c','abc',0),('**','x/y',1)):\n    assert bool(match(p,s))==bool(w),(p,s)",
    "backoff": "from toolbox.backoff import *\nassert delays(5,1,2,6)==[1,2,4,6,6] and delays(0)==[]\nlog=[];n=[0]\ndef f():\n    n[0]+=1\n    if n[0]<3: raise KeyError(n[0])\n    return 'ok'\nassert retry(f,5,log.append)=='ok' and log==[1.0,2.0]\nlog.clear()\ndef g(): raise OSError('x')\ntry: retry(g,3,log.append)\nexcept OSError: pass\nelse: raise AssertionError\nassert len(log)==2\ntry: retry(g,3,log.append,on=(KeyError,))\nexcept OSError: pass\nassert len(log)==2"}
TOOLBOX_CHECKS["intervals"] = TOOLBOX_CHECKS["intervals"].replace(" or merge([(5,7),(1,2),(3,4),(6,9)])==[(1,4),(5,9)] and False", "")

SHOP = {
    "shop/money.py": 'def split(total_cents, people):\n    """Split cents fairly: parts differ by at most 1 cent, larger parts first, and their sum is total_cents."""\n    return [total_cents // people] * people\n',
    "shop/stock.py": 'class Stock:\n    """Counts per item. reserve() takes items out only if all of the wanted ones are there; otherwise nothing changes and it returns False."""\n    def __init__(self, items):\n        self.items = items\n\n    def reserve(self, wanted):\n        for name, n in wanted.items():\n            if self.items.get(name, 0) < n:\n                return False\n            self.items[name] -= n\n        return True\n',
    "shop/dates.py": 'import datetime\n\n\ndef add_months(day, months):\n    """The same day of the month `months` later (or earlier when negative); the last day of the month when that day does not exist."""\n    return day.replace(month=day.month + months)\n',
    "shop/search.py": 'def rank(names, query):\n    """Names that contain query, ignoring case. Exact matches first, then prefixes, then the rest; the original order inside each group."""\n    return sorted(n for n in names if query in n)\n',
    "shop/coupon.py": 'def price(cents, coupons):\n    """Apply ("percent", p) and ("fixed", c) coupons in the given order. Round half up to whole cents after each step. Never below 0."""\n    for kind, value in coupons:\n        cents = round(cents * (100 - value) / 100) if kind == "percent" else cents - value\n    return cents\n',
    "shop/pages.py": 'def page(items, number, size=10):\n    """Page `number` counts from 1. Returns (items on the page, total pages); an empty list has 1 page. A number out of range raises IndexError."""\n    return items[number * size:(number + 1) * size], len(items) // size\n',
    "tests/test_money.py": "from shop.money import split\n\n\ndef test_even():\n    assert split(10, 2) == [5, 5]\n", "shop/__init__.py": ""}
SHOP_CHECKS = {
    "money": "from shop.money import split\nassert split(10,3)==[4,3,3] and split(2,3)==[1,1,0] and split(0,2)==[0,0]",
    "stock": "from shop.stock import Stock\ns=Stock({'a':2,'b':1})\nassert s.reserve({'a':1,'b':2}) is False and s.items=={'a':2,'b':1}\nassert s.reserve({'a':2}) and s.items['a']==0",
    "dates": "from shop.dates import add_months\nfrom datetime import date as d\nassert add_months(d(2024,1,31),1)==d(2024,2,29) and add_months(d(2023,11,30),3)==d(2024,2,29) and add_months(d(2024,1,15),-1)==d(2023,12,15) and add_months(d(2024,3,31),-13)==d(2023,2,28)",
    "search": "from shop.search import rank\nassert rank(['Redwood','Ired','red','RED x','blue'],'red')==['red','Redwood','RED x','Ired']",
    "coupon": "from shop.coupon import price\nassert price(5,[('percent',50)])==3 and price(100,[('fixed',150)])==0 and price(100,[('fixed',150),('percent',10)])==0 and price(1001,[('percent',50),('fixed',1)])==500",
    "pages": "from shop.pages import page\nassert page(list(range(25)),1)==(list(range(10)),3) and page(list(range(25)),3)==([20,21,22,23,24],3) and page([],1)==([],1) and page([1,2],1,2)==([1,2],1)\nfor n in (0,2):\n    try: page([1],n)\n    except IndexError: continue\n    raise AssertionError(n)"}

FIELDS = {"text": "a str; option `max_len`", "whole": "an int, not a bool; options `low` and `high`, both inclusive", "email": "a str with one @, text before it and a dot inside the part after it",
          "choice": "one of option `options`", "date": "a str YYYY-MM-DD that is a real date", "many": "a list in which every item is valid for the field in option `item`; an error names the index as `[2]: message`"}
FORMS = {"forms/__init__.py": "", "forms/base.py": 'class Invalid(ValueError):\n    """Raised by check() with a message for the user."""\n\n\nclass Field:\n    def __init__(self, required=True, **options):\n        self.required, self.options = required, options\n\n    def check(self, value):\n        """Return the value when it is valid, else raise Invalid. None is valid only when the field is not required."""\n        if value is None:\n            if self.required:\n                raise Invalid("required")\n            return None\n        return self.validate(value)\n\n    def validate(self, value):\n        raise NotImplementedError\n',
         "README.md": "# forms\n\nEvery field is a subclass of `Field` from `forms/base.py` in its own module and implements `validate`. Invalid values raise `Invalid`.\n\n"
         + "\n".join(f"- `forms/{n}.py`, class `{n.title()}`: valid is {d}." for n, d in FIELDS.items()) + "\n\nEach module has a test file `tests/test_<module>.py`.\n"}
_F = "from forms.base import Invalid\ndef bad(f,*vs):\n    for v in vs:\n        try: f.check(v)\n        except Invalid: continue\n        raise AssertionError(v)\n"
FORMS_CHECKS = {
    "text": _F + "from forms.text import Text\nassert Text(max_len=3).check('abc')=='abc' and Text(required=False).check(None) is None and Text().check('')==''\nbad(Text(max_len=3),'abcd',5,None)",
    "whole": _F + "from forms.whole import Whole\nassert Whole(low=1,high=3).check(3)==3 and Whole().check(-5)==-5 and Whole(low=0).check(0)==0\nbad(Whole(low=1,high=3),0,4,True,'2',2.0)",
    "email": _F + "from forms.email import Email\nassert Email().check('a@b.co')=='a@b.co'\nbad(Email(),'a@b','@b.co','a@@b.co','a@.co','a@b.','ab.co',3)",
    "choice": _F + "from forms.choice import Choice\nassert Choice(options=['a','b']).check('b')=='b'\nbad(Choice(options=['a']),'c',None)",
    "date": _F + "from forms.date import Date\nassert Date().check('2024-02-29')=='2024-02-29'\nbad(Date(),'2023-02-29','2024-2-9','24-02-29','x',20240229)",
    "many": _F + "from forms.many import Many\nfrom forms.whole import Whole\nassert Many(item=Whole(low=1)).check([1,2])==[1,2] and Many(item=Whole()).check([])==[]\nbad(Many(item=Whole()),'12',[1,'x'])\ntry: Many(item=Whole(low=1)).check([1,1,0])\nexcept Invalid as e: assert str(e).startswith('[2]: ')"}

JOBS = {
    "write_six_modules": ({"README.md": TOOLBOX}, "Implement the package that README.md describes, with its tests.", TOOLBOX_CHECKS),
    "fix_six_modules": (SHOP, "Each function in the package shop must do exactly what its docstring says, also in the edge cases. Most do not. Fix all six modules and add tests for the edge cases in tests/.", SHOP_CHECKS),
    "six_fields_one_interface": (FORMS, "Write the six field modules that README.md describes, on top of forms/base.py, with their tests. Do not change forms/base.py.", FORMS_CHECKS)}


def score(project: Path, checks: dict[str, str]) -> dict[str, str]:
    out = {}
    for name, code in checks.items():
        try:
            r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, '.')\n" + code], cwd=project, capture_output=True, text=True, timeout=30)
            out[name] = "pass" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["error"])[-1][:160]
        except subprocess.TimeoutExpired:
            out[name] = "timeout"
    return out


async def single(goal: str, project: Path, engine: EngineSwitch, planner: str) -> dict:
    engine.use(planner)
    settings = project / ".apex"
    settings.mkdir()
    (settings / "settings.json").write_text(json.dumps({"permissions": {"allow": ["bash(python -m pytest*)"]}}), "utf-8")
    agent, _ = build_agent(HttpChatClient(engine.url + "/v1"), project, mode="acceptEdits", trust_project=True, home=project / "nohome", max_turns=80,
                           session_id=f"team-bench-{time.time_ns()}", context_tokens=profiles.get(planner).ctx)
    result = await agent.run(goal + f" Run `{CHECK}` until it passes.")
    return {"ended": result["subtype"], "turns": result["num_turns"]}


async def team(goal: str, project: Path, engine: EngineSwitch, planner: str, worker: str) -> dict:
    run = Team(goal, project, run_root=ROOT / ".apex_work/team_bench", check=CHECK, planner=planner, worker=worker, engine=engine,
               on_change=lambda s: None)
    state = await run.run()
    if run.space.base.is_dir():
        run.apply()
    return {"ended": state["state"], "parts": [{k: t[k] for k in ("title", "state", "files")} for t in state["tasks"]], "check_ok": state["check_ok"], "log": state["log"], "report": state["report"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["single", "team"], choices=["single", "team", "team-workers"])
    ap.add_argument("--jobs", nargs="+", default=list(JOBS), choices=list(JOBS))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--planner", default="fast")
    ap.add_argument("--worker", default="workers")
    a = ap.parse_args()
    engine = EngineSwitch(log=ROOT / ".apex_work/team_engine.log")
    try:
        for run in range(a.runs):
            for name in a.jobs:
                files, goal, checks = JOBS[name]
                for arm in a.arms:              # alternated, so drift of the machine hits all arms
                    with tempfile.TemporaryDirectory(prefix="team_bench_", ignore_cleanup_errors=True) as tmp:
                        project = Path(tmp)
                        for path, text in files.items():
                            (project / path).parent.mkdir(parents=True, exist_ok=True)
                            (project / path).write_text(text, "utf-8", newline="\n")
                        start = time.perf_counter()
                        work = single(goal, project, engine, a.planner) if arm == "single" else team(goal, project, engine, a.planner, a.planner if arm == "team" else a.worker)
                        try:
                            info = asyncio.run(work)
                        except Exception as exc:  # noqa: BLE001 - one broken run is a result, not the end of the comparison
                            info = {"ended": f"{type(exc).__name__}: {exc}"[:300]}
                        wall, found = round(time.perf_counter() - start), score(project, checks)
                    passed = sum(v == "pass" for v in found.values())
                    row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "job": name, "arm": arm, "planner": a.planner, "worker": a.worker if arm == "team-workers" else a.planner,
                           "passed": passed, "of": len(checks), "wall_s": wall, "checks": found, **info}
                    doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {"rows": []}
                    doc["rows"].append(row)
                    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", "utf-8", newline="\n")
                    print(f"{name} | {arm} | {passed}/{len(checks)} | {wall} s | {info['ended']} | {[k for k, v in found.items() if v != 'pass']}", flush=True)
    finally:
        engine.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
