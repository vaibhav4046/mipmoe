"""Five public long-context sets, answered by the agent: the text goes into files, and the agent searches and reads what it needs.

    uv run --no-project --with httpx --with psutil --with pyarrow python -u benchmarks/bench_long.py run   --label fast-64k
    uv run --no-project --with httpx --with psutil --with pyarrow python -u benchmarks/bench_long.py score --label fast-64k

Sets: LongCodeQA (1M), RULER (1M), BABILong qa1-qa3 (1M), OOLONG synth (256K and up), LongMemEval-V2 small (25M) and medium (115M
tokens). Every set is a sample, and the screenshots of LongMemEval-V2 are not used. Answers that no rule can check wait for a judge:
put {"judge": name, "verdicts": {id: true or false}} into <set>.judge.json next to <set>.to_judge.json and score again.
These are not the official evaluators, so the scores do not compare with published ones.
"""
from __future__ import annotations

import argparse
import ast
import datetime
import json
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
import public_tests as pt  # noqa: E402

DATA = ROOT / "tools/bench_data/long"
RAW = ROOT / ".apex_work/long"
OUT = ROOT / "benchmarks/results/long_context.json"
SETS = {"lcb": 20, "ruler": 15, "babilong": 15, "oolong": 15, "lme-small": 20, "lme-medium": 10}      # set: questions
PART = 60_000       # characters in one file
RECORDS = "The folder holds records of earlier sessions of a web agent, one file for each session.\n\n"


def lines(text: str, width: int = 400) -> str:
    """Break long lines at sentence ends, so that a search returns a sentence and not a whole book."""
    return "\n".join(piece for line in text.split("\n") for piece in (re.split(r"(?<=[.!?]) ", line) if len(line) > width else [line]))


def parts(name: str, text: str) -> dict[str, str]:
    """The text as files of at most about PART characters, cut at line ends."""
    out, block, size = {}, [], 0
    for line in lines(text).split("\n"):
        block.append(line)
        size += len(line) + 1
        if size >= PART:
            out[f"{name}_{len(out):03}.txt"], block, size = "\n".join(block), [], 0
    if block:
        out[f"{name}_{len(out):03}.txt"] = "\n".join(block)
    return out


def repository(text: str) -> dict[str, str]:
    """The files of a repository that LongCodeQA marks with [start of path] and [end of path]."""
    found = {m[1]: m[2] for m in re.finditer(r"\[start of (.+?)\]\n(.*?)\n?\[end of \1\]", text, re.S)}
    return {path: body for path, body in found.items() if not path.startswith(("/", "\\")) and ".." not in Path(path).parts} or parts("repository", text)


def phrases(value: str, separators: str) -> list[str]:
    return [" ".join(re.sub(r"[^\w ]", "", p.lower().replace("-", " ")).split()) for p in re.split(f"[{re.escape(separators)}]", value) if p.strip()]


def grade(item: dict, text: str) -> float | None:
    """1 for right, 0 for wrong, a share for a partly right list or a near number, None when a judge must decide."""
    kind, gold = item["kind"], item["gold"]
    if kind == "judge":
        return None
    found = pt.boxed(text) or (re.findall(r"ANSWER:\W*?([^\s*`].*)", text) or [""])[-1].strip().strip("*` ")
    if kind == "letter":
        got = re.findall(r"\b[A-H]\b", found)
        return float(bool(got) and got[0] == gold)
    if kind == "letters":
        return float(set(re.findall(r"\b[A-H]\b", found)) == set(re.findall(r"[A-H]", gold)))
    if kind == "all":
        return sum(g in found for g in gold) / len(gold)
    if kind == "any":
        return float(any(g.lower() in found.lower() for g in gold))
    if kind == "word":
        words = re.findall(r"\w+", found.lower())
        return float(gold.lower() in words and len(words) <= 4)
    if kind == "number":
        number = re.search(r"-?\d+(\.\d+)?", found.replace(",", ""))
        return 0.75 ** abs(float(number[0]) - float(gold)) if number else 0.0
    if kind in ("phrases", "phrases_ordered"):
        got, want = phrases(found, item["separators"]), phrases(gold, item["separators"])
        return float(got == want if kind == "phrases_ordered" else sorted(got) == sorted(want))
    return float(re.sub(r"[\W_]", "", found.lower()) == re.sub(r"[\W_]", "", str(gold).lower()))


def load_lcb(n: int) -> list[dict]:
    with zipfile.ZipFile(DATA / "LCB/LongCodeQA.zip") as z:
        rows = json.loads(z.read("LQA/1M.json"))
    return [{"id": f"lcb-{i}", "key": r["repo"] + str(len(r["repo_text"])), "files": lambda r=r: repository(r["repo_text"]), "question": r["question"], "kind": "letter", "gold": r["correct_letter"]}
            for i, r in pt.sample(list(enumerate(rows)), n)]


def load_ruler(n: int) -> list[dict]:
    import pyarrow.parquet as pq

    items = []
    for name, kind in (("niah_single_1_1M", "all"), ("niah_multivalue_1M", "all"), ("qa_1_1M", "any")):
        shard = sorted((DATA / "RULER-llama3-1M" / name).glob("*.parquet"))[0]
        rows = next(pq.ParquetFile(shard).iter_batches(batch_size=n // 3)).to_pylist()
        for r in rows:
            body = r["input"].split("<|eot_id|><|start_header_id|>assistant")[0].split("<|start_header_id|>user<|end_header_id|>")[-1].rstrip()
            context, question = body.rsplit("\n", 1)
            answers = r["answers"] if isinstance(r["answers"], list) else ast.literal_eval(r["answers"])
            items.append({"id": f"{name}-{r['index']}", "key": f"{name}-{r['index']}", "files": lambda c=context: parts("text", c), "question": question, "kind": kind, "gold": [str(a) for a in answers]})
    return items


def load_babilong(n: int) -> list[dict]:
    items = []
    for task in ("qa1", "qa2", "qa3"):
        rows = json.loads((DATA / f"babilong/data/{task}/1M.json").read_text("utf-8"))
        items += [{"id": f"{task}-{i}", "key": f"{task}-{i}", "files": lambda r=r: parts("text", r["input"]), "question": f"{r['question']} Answer with one word.", "kind": "word", "gold": r["target"].strip()}
                  for i, r in pt.sample(list(enumerate(rows)), n // 3)]
    return items


def load_oolong(n: int) -> list[dict]:
    import pyarrow.parquet as pq

    rows = [r for p in sorted((DATA / "oolong-synth/data").glob("*.parquet")) for r in pq.read_table(p).to_pylist() if int(r["context_len"]) >= 262144]
    items = []
    for r in pt.sample(rows, n):
        gold = re.sub(r"datetime\.date\((\d+), (\d+), (\d+)\)", lambda m: f"'{int(m[1])}-{int(m[2]):02}-{int(m[3]):02}'", r["answer"])
        gold = ast.literal_eval(gold)
        gold = gold[0] if isinstance(gold, list) else gold
        items.append({"id": f"oolong-{r['id']}", "key": f"oolong-{r['context_window_id']}", "files": lambda r=r: parts("data", r["context_window_text"]), "question": r["question"],
                      "kind": "number" if r["answer_type"] == "ANSWER_TYPE.NUMERIC" else "exact", "gold": str(gold), "tokens": int(r["context_len"])})
    return items


def session_text(row: dict) -> str:
    head = f"goal: {row.get('goal')}\noutcome: {row.get('outcome')}\nstart url: {row.get('start_url')}\n"
    return head + "\n".join(f"--- state {s.get('state_index')} url: {s.get('url')}\naction: {s.get('action')}\nthought: {s.get('thought')}\n{s.get('accessibility_tree')}" for s in row.get("states") or [])


def load_lme(size: str, n: int) -> list[dict]:
    questions = [json.loads(line) for line in (DATA / "longmemeval-v2/questions.jsonl").read_text("utf-8").splitlines()]
    stacks = json.loads((DATA / f"longmemeval-v2/haystacks/lme_v2_{size}.json").read_text("utf-8"))
    picked = pt.sample([q for q in questions if q.get("image") in (None, "None", "")], n)

    def files(ids: list[str]) -> dict[str, str]:
        wanted, out = set(ids), {}
        with (DATA / "longmemeval-v2/trajectories.jsonl").open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["id"] in wanted:
                    out[f"session_{re.sub(r'[^A-Za-z0-9_-]', '_', row['id'])}.txt"] = session_text(row)
        return out

    items = []
    for q in picked:
        rule, ids = q["eval_function"], stacks[q["id"]]
        name = rule.split("|")[0]
        kind = {"mc_choice_match": "letter", "mc_choice_set_match": "letters", "norm_phrase_set_match": "phrases", "norm_phrase_set_match_ordered": "phrases_ordered"}.get(name, "judge")
        separators = re.search(r"separators=([^|]+)", rule)
        items.append({"id": f"lme-{q['id']}", "key": f"{size}-{hash(tuple(sorted(ids)))}", "files": lambda ids=ids: files(ids), "question": RECORDS + q["question"], "kind": kind,
                      "gold": q["answer"], "separators": separators[1] if separators else ",;", "rule": name})
    return items


def load(name: str, n: int) -> list[dict]:
    if name.startswith("lme-"):
        return load_lme(name[4:], n)
    return {"lcb": load_lcb, "ruler": load_ruler, "babilong": load_babilong, "oolong": load_oolong}[name](n)


def rows_of(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text("utf-8").splitlines()] if p.exists() else []


def run(a: argparse.Namespace) -> None:
    import bench_big_project as big

    for name in a.sets:
        out = RAW / a.label / f"{name}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        done = {r["id"] for r in rows_of(out)}
        todo = [i for i in load(name, a.n or SETS[name]) if i["id"] not in done]
        with tempfile.TemporaryDirectory(prefix="long_", ignore_cleanup_errors=True) as tmp:
            folders: dict[str, Path] = {}
            for item in todo:
                if item["key"] not in folders:
                    folder = folders[item["key"]] = Path(tmp) / f"f{len(folders)}"
                    for path, text in item["files"]().items():
                        (folder / path).parent.mkdir(parents=True, exist_ok=True)
                        (folder / path).write_text(text, "utf-8", newline="\n", errors="replace")
                folder, t0 = folders[item["key"]], time.perf_counter()
                got = big.ask_agent(item["question"], folder, a)
                row = {"id": item["id"], "wall_s": round(time.perf_counter() - t0, 1), "files_mib": round(sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 2**20, 1), **got,
                       "text": got["text"][-3000:]}
                with out.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(row) + "\n")
                print(name, item["id"], row["finish"], f"{row['wall_s']} s", "score", grade(item, row["text"]), flush=True)
        print(f"{name}: {len(todo)} asked, {len(done)} were there already", flush=True)


def score(a: argparse.Namespace) -> None:
    doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {"rows": []}
    for name in a.sets:
        rows = rows_of(RAW / a.label / f"{name}.jsonl")
        if not rows:
            continue
        items = {i["id"]: i for i in load(name, a.n or SETS[name])}
        judge_file = RAW / a.label / f"{name}.judge.json"
        judge = json.loads(judge_file.read_text("utf-8")) if judge_file.exists() else {"judge": None, "verdicts": {}}
        scores, open_ = {}, []
        for r in rows:
            item, value = items[r["id"]], grade(items[r["id"]], r["text"])
            if value is None and r["id"] in judge["verdicts"]:
                value = float(judge["verdicts"][r["id"]])
            if value is None:
                open_.append({"id": r["id"], "rule": item.get("rule"), "question": item["question"], "reference": item["gold"], "answer": r["text"][-2000:]})
            else:
                scores[r["id"]] = value
        if open_:
            (RAW / a.label / f"{name}.to_judge.json").write_text(json.dumps(open_, indent=1), "utf-8")
        row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "label": a.label, "set": name, "arm": "agent", "asked": len(rows), "graded": len(scores), "waiting_for_judge": len(open_),
               "score": round(100 * sum(scores.values()) / len(scores), 1) if scores else None, "judge": judge["judge"], "median_wall_s": sorted(r["wall_s"] for r in rows)[len(rows) // 2],
               "median_files_mib": sorted(r["files_mib"] for r in rows)[len(rows) // 2], "scores": scores}
        doc["rows"] = [r for r in doc["rows"] if (r["label"], r["set"]) != (a.label, name)] + [row]
        print({k: v for k, v in row.items() if k not in ("scores", "at")}, flush=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n", "utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["run", "score"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    ap.add_argument("--n", type=int, default=0, help="questions per set, 0 = the number in SETS")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--seconds", type=float, default=900)
    a = ap.parse_args()
    {"run": run, "score": score}[a.action](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
