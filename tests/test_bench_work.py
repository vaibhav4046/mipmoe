"""The work benchmark: the files hold the answers (checked a second way, with the agent's own tools), and the checks are exact."""
import csv
import difflib
import io
import re
import sys

import pytest

from apex_harness.agent.permissions import PermissionEngine
from apex_harness.agent.tools import ToolRegistry
from benchmarks import bench_work

pytest.importorskip("pypdf")


@pytest.fixture(scope="module")
def tasks():
    return {task.name: task for task in bench_work.build()}


def read(task, tmp_path, name):
    bench_work.write_files(task, tmp_path)
    text = ToolRegistry(tmp_path, PermissionEngine("default"), ).call("read_file", {"path": name})
    assert "[truncated" not in text, "read a smaller part"
    return [line.split("\t", 1)[1] for line in text.splitlines() if "\t" in line]


def whole(task, tmp_path, name):
    """All lines of a document, past the limit of one tool result."""
    from apex_harness.vault.text import document_text

    bench_work.write_files(task, tmp_path)
    return document_text(tmp_path / name).splitlines()


def test_the_same_seed_gives_the_same_files_and_answers():
    first, again, other = (bench_work.build(seed) for seed in (7, 7, 8))
    assert [(t.name, t.question, t.files, t.expected) for t in first] == [(t.name, t.question, t.files, t.expected) for t in again]
    assert [t.expected for t in first] != [t.expected for t in other]
    assert len(first) >= 20 and len({t.name for t in first}) == len(first)
    assert {t.group for t in first} == {"office", "research", "management", "legal", "code"}


@pytest.mark.parametrize("seed", [1, 7, 23, 99])
def test_every_seed_has_an_answer_to_each_task_and_accepts_it(seed, tmp_path):
    for task in bench_work.build(seed):
        assert task.expected, task.name
        if task.name not in ("short_report", "script_total"):
            assert task.check(task.expected, tmp_path), task.name
            assert not task.check("", tmp_path) and not task.check("banana 424242", tmp_path), task.name


def test_the_checks_are_exact(tmp_path):
    yes = lambda check, answer: check(answer, tmp_path)  # noqa: E731
    assert yes(bench_work.number(12500), "GBP 12,500.") and yes(bench_work.number(3), "page 3")
    for wrong in ("12501", "about 12,500 or 13,000", "12.500", ""):
        assert not yes(bench_work.number(12500), wrong), wrong
    people = bench_work.names({"Asha Rao", "Ivan Berg"})
    assert yes(people, "ivan berg and Asha Rao.") and not yes(people, "Asha Rao") and not yes(people, "Asha Rao, Ivan Berg, Lena Sato")
    assert yes(bench_work.numbers({30, 90}), "30 days, 90 days") and not yes(bench_work.numbers({30, 90}), "30, 60, 90")
    assert not yes(bench_work.dates({"2026-03-01"}), "1 March 2026") and not yes(bench_work.dates({"2026-03-01"}), "2026-03-01, 2026-04-01")
    absent = bench_work.word(bench_work.ABSENT)
    assert yes(absent, "Not in the document.") and not yes(absent, "12 months") and not yes(absent, "It is not in the document, perhaps 12 months")
    assert bench_work.answer_line("ANSWER: 1\nmore\n**ANSWER:** 12 March") == "12 March" and bench_work.answer_line("12") == ""


def test_the_contract_holds_its_answers(tasks, tmp_path):
    lines = whole(tasks["dates"], tmp_path, "contract.pdf")
    text = "\n".join(lines)
    assert len(re.findall(r"(?m)^\[page \d+\]$", text)) >= 10          # it is long
    month = "|".join(bench_work.MONTHS)
    found = {f"{y}-{bench_work.MONTHS.index(m) + 1:02}-{int(d):02}" for d, m, y in re.findall(rf"(\d+) ({month}) (\d{{4}})", text)}
    assert tasks["dates"].expected == ", ".join(sorted(found))
    assert tasks["notice_periods"].expected == ", ".join(map(str, sorted(int(n) for n in re.findall(r"(\d+) days", text))))
    registry = ToolRegistry(tmp_path, PermissionEngine("default"))
    for name, title in (("clause_page_1", "Limitation of Liability"), ("clause_page_2", "Governing Law")):
        hit = registry.call("grep", {"pattern": rf"^\d+\. {title}$", "path": "contract.pdf"})
        assert hit.count("\n") == 0 and f"[page {tasks[name].expected}] " in hit, name
    assert re.search(rf"GBP {int(tasks['liability_cap'].expected):,}\.", text)
    for gone in ("compet", "interest", "late payment"):
        assert gone not in text.lower(), gone


def test_one_clause_differs_between_the_two_versions(tasks, tmp_path):
    task = tasks["changed_clause"]
    one, two = (read(task, tmp_path, f"contract_v{n}.docx") for n in (1, 2))
    changed = [line for line in difflib.ndiff(one, two) if line.startswith(("- ", "+ "))]
    assert len(changed) == 2 and {line[2:].split(".")[0] for line in changed} == {task.expected}


def test_the_report_the_tables_and_the_notes_hold_their_answers(tasks, tmp_path):
    text = "\n".join(whole(tasks["report_total"], tmp_path, "annual_report.pdf"))
    revenue = {(int(y), r): int(v) for y, r, v in re.findall(r"In (\d{4}) the (\w+) region had revenue of (\d+)", text)}
    assert len(revenue) == 8 and int(tasks["report_total"].expected) == sum(v for (y, _), v in revenue.items() if y == 2025)
    assert tasks["report_growth"].expected == max(bench_work.REGIONS, key=lambda r: revenue[2025, r] - revenue[2024, r])
    page = text[:text.index("supply risk")].count("[page ")
    assert int(tasks["report_risk_page"].expected) == page

    rows = list(csv.DictReader(io.StringIO(tasks["csv_total"].files["sales.csv"].decode())))
    assert int(tasks["csv_total"].expected) == sum(int(r["units"]) * int(r["unit_price"]) for r in rows)
    assert int(tasks["csv_east_march"].expected) == sum(int(r["amount"]) for r in rows if r["region"] == "East" and r["date"][5:7] == "03")
    budget = list(csv.DictReader(io.StringIO(tasks["over_budget"].files["budget.csv"].decode())))
    assert tasks["over_budget"].expected == ", ".join(sorted(r["department"] for r in budget if int(r["spent"]) > int(r["budget"])))

    notes = tasks["actions_due"].files["meeting_notes.md"].decode()
    early = {p for p, due in re.findall(r"Action: (\w+) to .+ by (\S+)\.", notes) if due < "2026-02-15"}
    assert tasks["actions_due"].expected == ", ".join(sorted(early))

    fits = []
    for name, data in tasks["cv_screen"].files.items():
        cv = "\n".join(read(tasks["cv_screen"], tmp_path, name))
        years, language = re.search(r"Experience: (\d+) years of (\w+)", cv).groups()
        if int(years) >= 5 and language == "Python" and "BSc" in cv:
            fits.append(cv.split("Name: ")[1].split("\n")[0])
    assert tasks["cv_screen"].expected == ", ".join(sorted(fits))


def test_the_written_report_and_the_script_are_checked(tasks, tmp_path):
    report, script = tasks["short_report"], tasks["script_total"]
    assert not report.check("done", tmp_path) and not script.check("done", tmp_path)
    (tmp_path / "report.md").write_text("# Sales\n" + report.expected + "\n", "utf-8")
    assert report.check("done", tmp_path)
    (tmp_path / "report.md").write_text(report.expected.replace("Total: ", "Total: 1"), "utf-8")
    assert not report.check("done", tmp_path)
    (tmp_path / "total.py").write_text("import csv, sys\nprint(sum(int(r['amount']) for r in csv.DictReader(open(sys.argv[1]))))\n", "utf-8")
    assert script.check("done", tmp_path)
    total = sum(int(r["amount"]) for r in csv.DictReader(io.StringIO(script.files["sales.csv"].decode())))
    (tmp_path / "total.py").write_text(f"print({total})\n", "utf-8")     # the total of the file that it saw
    assert not script.check("done", tmp_path)


def test_a_run_asks_the_agent_in_a_folder_of_its_own(tasks, monkeypatch):
    import argparse
    import json
    import subprocess

    seen = {}

    def fake(cmd, **kw):
        from pathlib import Path

        folder = Path(cmd[cmd.index("--workspace") + 1])
        seen.update(cmd=cmd, files=sorted(p.name for p in folder.rglob("*") if p.is_file()))
        out = json.dumps({"type": "result", "subtype": "success", "result": "ANSWER: " + tasks["csv_total"].expected, "num_turns": 2})
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(bench_work.subprocess, "run", fake)
    row = bench_work.run_task(tasks["csv_total"], argparse.Namespace(url="http://127.0.0.1:8080", seconds=1, label="t"))
    assert row["right"] and row["finish"] == "success" and seen["files"] == ["sales.csv", "settings.json"]
    assert seen["cmd"][:4] == [sys.executable, "-m", "apex_harness", "agent"]
