"""Everyday work, done by the agent: CVs, contracts, reports, CSV totals, meeting notes, a short report, a small script.

All files are made here from a fixed seed, and every task has an exact check. No model judges an answer. Each task gets its
own temporary folder. The agent may run `python` there without a question, so this runs code that the model writes, as
bench_agent_tasks.py does. Start a server first.

    python -u benchmarks/bench_work.py --label resident-full
"""
from __future__ import annotations

import argparse
import csv
import datetime
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.docgen import make_docx, make_pdf  # noqa: E402

OUT = ROOT / "benchmarks/results/work.json"
SEED = 7
LINES_PER_PAGE = 40
ABSENT = "not in the document"
TAIL = "\n\nEnd your reply with one line: `ANSWER:` and the answer only."
LEGAL = f" If the file does not say it, the answer is: {ABSENT}."
SETTINGS = {"permissions": {"allow": ["bash(python *)"]}}
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
FIRST = ("Asha", "Bruno", "Chen", "Dalia", "Emeka", "Farah", "Goran", "Hana", "Ivan", "Jola", "Kwame", "Lena", "Mateo", "Noor", "Oskar", "Priya")
LAST = ("Rao", "Silva", "Wei", "Haddad", "Obi", "Khan", "Petrov", "Sato", "Novak", "Meyer", "Mensah", "Berg", "Cruz", "Aziz", "Lind", "Nair")
REGIONS = ("North", "South", "East", "West")
FILLER = (
    "Each party shall act in good faith and shall keep the other party reasonably informed.",
    "The parties shall keep accurate records of the work done under this Agreement.",
    "A party shall not unreasonably withhold or delay a consent that this Agreement requires.",
    "No delay in the use of a right under this Agreement is a waiver of that right.",
    "The parties shall cooperate to give full effect to the intention of this Agreement.",
    "A reference to a party includes its permitted successors and permitted assigns.",
    "Each party bears its own costs unless this Agreement states otherwise.",
    "Words in the singular include the plural, and the other way round, where the context requires.",
)
TITLES = (
    "Definitions", "Interpretation", "Services", "Delivery", "Acceptance", "Fees", "Taxes", "Warranties", "Indemnity",
    "Confidentiality", "Data Protection", "Intellectual Property", "Records and Audit", "Subcontracting", "Assignment",
    "Force Majeure", "Dispute Resolution", "Relationship of the Parties", "Entire Agreement", "Amendments", "Severability",
    "Counterparts", "Further Assurance",
)


@dataclass(frozen=True)
class Task:
    name: str
    group: str
    question: str
    files: dict[str, bytes]
    expected: str                                   # a right last line, or what a written file must give
    check: Callable[[str, Path], bool]              # (the line after ANSWER:, the folder) -> right


def answer_line(text: str) -> str:
    found = re.findall(r"ANSWER:[\s*`]*(.+)", text)
    return found[-1].strip().strip("*`").strip() if found else ""


def _plain(text: str) -> str:
    return " ".join(text.lower().strip().strip(".\"'").split())


def word(expected: str):
    return lambda answer, folder: _plain(answer) == _plain(expected)


def number(expected: int):
    """Exactly one number, which may have a currency sign, commas or a unit word."""
    def check(answer: str, folder: Path) -> bool:
        found = re.findall(r"\d+(?:\.\d+)?", answer.replace(",", ""))
        return len(found) == 1 and float(found[0]) == expected
    return check


def numbers(expected: set[int]):
    return lambda answer, folder: sorted(int(x) for x in re.findall(r"\d+", answer)) == sorted(expected)


def dates(expected: set[str]):
    return lambda answer, folder: sorted(re.findall(r"\d{4}-\d{2}-\d{2}", answer)) == sorted(expected)


def names(expected: set[str]):
    def check(answer: str, folder: Path) -> bool:
        found = [_plain(part) for part in re.split(r"[,;]|\band\b", answer) if _plain(part)]
        return sorted(found) == sorted(_plain(name) for name in expected)
    return check


def report_lines(expected: list[str]):
    def check(answer: str, folder: Path) -> bool:
        try:
            written = (folder / "report.md").read_text("utf-8", errors="replace")
        except OSError:
            return False
        return set(expected) <= {line.strip() for line in written.splitlines()}
    return check


def script_total(data: bytes, expected: int):
    """Runs total.py on a CSV file that the agent never saw."""
    def check(answer: str, folder: Path) -> bool:
        if not (folder / "total.py").is_file():
            return False
        (folder / "unseen.csv").write_bytes(data)
        try:
            done = subprocess.run([sys.executable, "-I", "total.py", "unseen.csv"], cwd=folder, capture_output=True, text=True,
                                  timeout=30, stdin=subprocess.DEVNULL, check=False)
        except subprocess.TimeoutExpired:
            return False
        return done.returncode == 0 and done.stdout.strip() == str(expected)
    return check


def _csv(header: list[str], rows: list[list]) -> bytes:
    out = io.StringIO(newline="")
    csv.writer(out, lineterminator="\n").writerows([header, *rows])
    return out.getvalue().encode()


def _day(value: datetime.date) -> str:
    return f"{value.day} {MONTHS[value.month - 1]} {value.year}"


def _pages(lines: list[str]) -> list[list[str]]:
    return [lines[i:i + LINES_PER_PAGE] for i in range(0, len(lines), LINES_PER_PAGE)]


# --- the tasks ----------------------------------------------------------------------------------------------------------


def _people(rng: random.Random, count: int) -> list[str]:
    return [f"{a} {b}" for a, b in zip(rng.sample(FIRST, count), rng.sample(LAST, count))]


def cv_tasks(rng: random.Random) -> list[Task]:
    people = _people(rng, 9)
    years = rng.sample(range(1, 16), 9)
    skill = ["Python"] * 6 + ["Java"] * 3
    degree = [True] * 7 + [False] * 2
    german = [True] * 3 + [False] * 6
    for column in (skill, degree, german):
        rng.shuffle(column)
    files = {}
    for name, n, language, has_degree, speaks in zip(people, years, skill, degree, german):
        files[f"cvs/{name.replace(' ', '_')}.docx"] = make_docx([
            f"Name: {name}", f"Experience: {n} years of {language} in commercial projects.",
            "Education: BSc in Computer Science." if has_degree else "Education: no university degree; self-taught.",
            "Languages: English, German." if speaks else "Languages: English."])
    fit = {p for p, n, s, d in zip(people, years, skill, degree) if n >= 5 and s == "Python" and d}
    best = max((n, p) for p, n, s in zip(people, years, skill) if s == "Python")[1]
    speakers = {p for p, g in zip(people, german) if g}
    where = "The folder `cvs` holds one CV for each candidate. "
    return [
        Task("cv_screen", "office", where + "Which candidates have at least 5 years of Python and a university degree? Give their full names, separated by commas.",
             files, ", ".join(sorted(fit)), names(fit)),
        Task("cv_most_python", "office", where + "Which candidate has the most years of Python? Give the full name.", files, best, word(best)),
        Task("cv_german", "office", where + "Which candidates speak German? Give their full names, separated by commas.", files, ", ".join(sorted(speakers)), names(speakers)),
    ]


def contract(rng: random.Random) -> tuple[bytes, dict]:
    start = datetime.date(2026, 1, 1) + datetime.timedelta(days=rng.randrange(300))
    end = start + datetime.timedelta(days=730)
    renew = end - datetime.timedelta(days=rng.randrange(100, 200))
    signed = start - datetime.timedelta(days=rng.randrange(5, 40))
    notice = rng.sample((14, 30, 45, 60, 75, 90, 120), 3)
    cap = rng.randrange(120, 990) * 1000
    law = rng.choice(("England and Wales", "Scotland", "Ireland", "Singapore"))
    special = {
        "Term": [f"This Agreement starts on {_day(start)} and ends on {_day(end)}."],
        "Termination for Convenience": [f"Either party may end this Agreement by giving {notice[0]} days written notice."],
        "Termination for Breach": [f"A party may end this Agreement on {notice[1]} days notice if a breach is not remedied."],
        "Renewal": [f"A party that does not wish to renew shall give {notice[2]} days notice.", f"That notice must arrive no later than {_day(renew)}."],
        "Limitation of Liability": [f"The total liability of each party is limited to GBP {cap:,}."],
        "Governing Law": [f"This Agreement is governed by the law of {law}."],
    }
    titles = [*TITLES, *special]
    rng.shuffle(titles)
    lines, page = ["MASTER SERVICES AGREEMENT", f"Signed on {_day(signed)}.", ""], {}
    for index, title in enumerate(titles, 1):
        page[title] = len(lines) // LINES_PER_PAGE + 1
        body = [rng.choice(FILLER) for _ in range(rng.randrange(14, 28))]
        body[rng.randrange(len(body)):0] = special.get(title, [])
        lines += [f"{index}. {title}", *body, ""]
    facts = {"page": page, "notice": set(notice), "cap": cap, "law": law, "dates": {d.isoformat() for d in (start, end, renew, signed)}}
    return make_pdf(_pages(lines)), facts


def contract_tasks(rng: random.Random) -> list[Task]:
    data, facts = contract(rng)
    files = {"contract.pdf": data}

    def ask(name, question, expected, check):
        return Task(name, "legal", f"{question}{LEGAL}", files, expected, check)

    tasks = [ask(f"clause_page_{n}", f'Find the clause "{title}" in contract.pdf. On which page does it start?', str(facts["page"][title]),
                 number(facts["page"][title])) for n, title in enumerate(("Limitation of Liability", "Governing Law"), 1)]
    tasks += [
        ask("dates", "List every date that contract.pdf states, each as YYYY-MM-DD.", ", ".join(sorted(facts["dates"])), dates(facts["dates"])),
        ask("notice_periods", "List every notice period in contract.pdf, as numbers of days.", ", ".join(map(str, sorted(facts["notice"]))), numbers(facts["notice"])),
        ask("liability_cap", "To how many GBP does contract.pdf limit the total liability of each party?", str(facts["cap"]), number(facts["cap"])),
        ask("absent_non_compete", "After the end of contract.pdf, for how many months may a party not compete with the other?", ABSENT, word(ABSENT)),
        ask("absent_late_interest", "Which rate of interest does contract.pdf set for late payment?", ABSENT, word(ABSENT)),
    ]
    return tasks


def version_task(rng: random.Random) -> Task:
    terms = ("Invoices are paid within {} days.", "Claims are raised within {} days.", "Records are kept for {} months.",
             "Faults are fixed within {} hours.", "Reports are sent every {} days.", "Staff changes are announced {} days ahead.")
    clauses = [(terms[i % len(terms)], rng.randrange(10, 60)) for i in range(24)]
    changed = rng.randrange(len(clauses))
    write = lambda extra: make_docx([f"{i + 1}. {text.format(value + (extra if i == changed else 0))} {FILLER[i % len(FILLER)]}"  # noqa: E731
                                     for i, (text, value) in enumerate(clauses)])
    return Task("changed_clause", "legal", "contract_v1.docx and contract_v2.docx differ in one clause. Give the number of that clause." + LEGAL,
                {"contract_v1.docx": write(0), "contract_v2.docx": write(15)}, str(changed + 1), number(changed + 1))


def report_tasks(rng: random.Random) -> list[Task]:
    revenue = {year: {region: rng.randrange(1000, 9000) for region in REGIONS} for year in (2024, 2025)}
    winner = rng.choice(REGIONS)
    for region in REGIONS:
        revenue[2025][region] = revenue[2024][region] + (1500 if region == winner else rng.randrange(-400, 900))
    facts = [f"In {year} the {region} region had revenue of {value} thousand pounds." for year, row in revenue.items() for region, value in row.items()]
    facts.append("The largest supply risk is that one company is the only maker of the main sensor.")
    rng.shuffle(facts)
    lines = []
    for fact in facts:
        lines += [rng.choice(FILLER) for _ in range(rng.randrange(25, 60))] + [fact]
    risk_page = next(i for i, line in enumerate(lines) if "supply risk" in line) // LINES_PER_PAGE + 1
    files = {"annual_report.pdf": make_pdf(_pages(lines))}
    total = sum(revenue[2025].values())
    return [
        Task("report_growth", "research", "Which region in annual_report.pdf grew its revenue the most from 2024 to 2025? Give the region name only.", files, winner, word(winner)),
        Task("report_total", "research", "What is the total revenue of all regions in 2025 in annual_report.pdf, in thousand pounds?", files, str(total), number(total)),
        Task("report_risk_page", "research", "On which page of annual_report.pdf is the largest supply risk described?", files, str(risk_page), number(risk_page)),
    ]


def _sales(rng: random.Random, rows: int) -> list[list]:
    out = []
    for _ in range(rows):
        units, price = rng.randrange(1, 20), rng.choice((15, 40, 95, 210))
        product = {15: "cable", 40: "keyboard", 95: "monitor", 210: "desk"}[price]
        out.append([f"2026-{rng.randrange(1, 7):02}-{rng.randrange(1, 28):02}", rng.choice(REGIONS), product, units, price, units * price])
    return out


def data_tasks(rng: random.Random) -> list[Task]:
    header = ["date", "region", "product", "units", "unit_price", "amount"]
    rows = _sales(rng, 400)
    files = {"sales.csv": _csv(header, rows)}
    total = sum(r[5] for r in rows)
    by = lambda column: {key: sum(r[5] for r in rows if r[column] == key) for key in {r[column] for r in rows}}  # noqa: E731
    product = max(by(2), key=by(2).get)
    march = sum(r[5] for r in rows if r[1] == "East" and r[0].startswith("2026-03"))
    best, worst = max(by(1), key=by(1).get), min(by(1), key=by(1).get)
    unseen = _sales(rng, 60)
    departments = ["Sales", "Support", "Research", "Operations", "Marketing", "Finance", "Legal", "People"]
    budget = [[d, b, b + rng.choice((-1, 1)) * rng.randrange(1, 9) * 500] for d in departments for b in [rng.randrange(20, 90) * 1000]]
    over = {d for d, b, spent in budget if spent > b}
    wanted = [f"Total: {total}", f"Best region: {best}", f"Worst region: {worst}"]
    return [
        Task("csv_total", "management", "What is the total of the column amount in sales.csv?", files, str(total), number(total)),
        Task("csv_top_product", "management", "Which product in sales.csv has the largest total amount? Give the product name only.", files, product, word(product)),
        Task("csv_east_march", "management", "What is the total amount of the East region in March 2026 in sales.csv?", files, str(march), number(march)),
        Task("over_budget", "management", "Which departments in budget.csv spent more than their budget? Give the names, separated by commas.",
             {"budget.csv": _csv(["department", "budget", "spent"], budget)}, ", ".join(sorted(over)), names(over)),
        Task("short_report", "management", "Read sales.csv and write report.md, a short report. It must hold these three lines, each on its own, with the "
             "values filled in: `Total: <total amount>`, `Best region: <region with the largest amount>`, `Worst region: <region with the smallest amount>`. "
             "Then answer: done", files, "\n".join(wanted), report_lines(wanted)),
        Task("script_total", "code", "Write total.py. `python total.py FILE` must print only the total of the column amount of that CSV file, which has "
             "the same columns as sales.csv. Then answer: done", files, str(sum(r[5] for r in unseen)), script_total(_csv(header, unseen), sum(r[5] for r in unseen))),
    ]


def notes_tasks(rng: random.Random) -> list[Task]:
    people = rng.sample(FIRST, 6)
    jobs = ("send the budget", "call the supplier", "update the plan", "book the room", "check the invoices", "write the summary", "test the new form")
    text, actions = [], []
    for week in range(1, 9):
        met = datetime.date(2026, 1, 5) + datetime.timedelta(weeks=week)
        text += [f"## Weekly meeting, {met.isoformat()}", "- Discussed the open points from last week."]
        for _ in range(3):
            person, due = rng.choice(people), met + datetime.timedelta(days=rng.randrange(3, 30))
            actions.append((person, due))
            text.append(f"- Action: {person} to {rng.choice(jobs)} by {due.isoformat()}.")
        text.append("")
    files = {"meeting_notes.md": "\n".join(text).encode()}
    limit = datetime.date(2026, 2, 15)
    early = {p for p, due in actions if due < limit}
    busiest = max(people, key=lambda p: sum(a == p for a, _ in actions))
    count = sum(a == busiest for a, _ in actions)
    return [
        Task("actions_due", "management", f"Which people in meeting_notes.md have an action that is due before {limit.isoformat()}? Give the names, separated by commas.",
             files, ", ".join(sorted(early)), names(early)),
        Task("actions_count", "management", f"How many actions does meeting_notes.md give to {busiest}?", files, str(count), number(count)),
    ]


def build(seed: int = SEED) -> list[Task]:
    """The same seed gives the same files, byte for byte, and the same answers."""
    makers = (cv_tasks, contract_tasks, lambda rng: [version_task(rng)], report_tasks, data_tasks, notes_tasks)
    return [task for n, make in enumerate(makers) for task in make(random.Random(f"{seed}-{n}"))]


# --- the run ------------------------------------------------------------------------------------------------------------


def write_files(task: Task, folder: Path) -> None:
    for name, data in task.files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)


def run_task(task: Task, a: argparse.Namespace) -> dict:
    with tempfile.TemporaryDirectory(prefix="work_", ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        write_files(task, folder)
        (folder / ".apex").mkdir()
        (folder / ".apex/settings.json").write_text(json.dumps(SETTINGS), "utf-8")
        cmd = [sys.executable, "-m", "apex_harness", "agent", "-p", task.question + TAIL, "--workspace", tmp, "--base-url", a.url + "/v1",
               "--permission-mode", "acceptEdits", "--trust-project", "--session-id", f"work-{a.label}-{task.name}", "--max-turns", "25", "--think", "2048"]
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")}
        started = time.perf_counter()
        try:
            done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=a.seconds, env=env)
            last = next((json.loads(line) for line in reversed(done.stdout.splitlines()) if line.startswith("{") and '"result"' in line), {})
            finish, reply = last.get("subtype", "no_result"), str(last.get("result") or done.stdout[-3000:])
        except subprocess.TimeoutExpired:
            last, finish, reply = {}, "timeout", ""
        answer = answer_line(reply)
        return {"name": task.name, "group": task.group, "right": task.check(answer, folder), "answer": answer[:200], "finish": finish,
                "turns": last.get("num_turns"), "usage": last.get("usage"), "wall_s": round(time.perf_counter() - started, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--only", nargs="+", help="task names")
    ap.add_argument("--seconds", type=float, default=900)
    a = ap.parse_args()
    results = []
    for task in build(a.seed):
        if not a.only or task.name in a.only:
            results.append(run_task(task, a))
            print(results[-1], flush=True)
    groups = {g: f"{sum(r['right'] for r in results if r['group'] == g)}/{sum(r['group'] == g for r in results)}" for g in dict.fromkeys(r["group"] for r in results)}
    row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "label": a.label, "seed": a.seed,
           "right": sum(r["right"] for r in results), "of": len(results), "groups": groups, "tasks": results}
    doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {"rows": []}
    doc["rows"].append(row)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n", "utf-8", newline="\n")
    print({k: v for k, v in row.items() if k != "tasks"}, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
