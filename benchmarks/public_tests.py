"""Four public tests with published scores: load the questions, build the prompts, score the answers. Needs no model.

Prompts and answer rules follow the Artificial Analysis methodology page (v5.1, read 2026-12-22). Generated code passes an
import list and runs in a child interpreter with a time limit: a guard rail for local model output, not a sandbox.
"""
from __future__ import annotations

import ast
import base64
import csv
import difflib
import hashlib
import io
import json
import math
import pickle
import random
import re
import subprocess
import sys
import tempfile
import zipfile
import zlib
from decimal import Decimal, InvalidOperation
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "tools/bench_data"
FILES = {  # path: (first 16 digits of the SHA-256, source)
    "gpqa/gpqa_diamond.csv": ("41d1213cd7a49986", "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"),
    "aime/aime2025-I.jsonl": ("b91b3c96f05d9635", "https://huggingface.co/datasets/opencompass/AIME2025/resolve/main/aime2025-I.jsonl"),
    "aime/aime2025-II.jsonl": ("16a2dcfbbf9db1b1", "https://huggingface.co/datasets/opencompass/AIME2025/resolve/main/aime2025-II.jsonl"),
    "ifbench/test.parquet": ("80037e4d99c39a55", "https://huggingface.co/datasets/allenai/IFBench_test/resolve/main/data/train-00000-of-00001.parquet"),
    "aa-lcr/AA-LCR_Dataset.csv": ("aea5198982436fa7", "https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/resolve/main/AA-LCR_Dataset.csv"),
    "aa-lcr/extracted-text.zip": ("5e839249826f6b9b", "https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/resolve/main/extracted_text/AA-LCR_extracted-text.zip"),
    "aa-omniscience/public.csv": ("f4fbdd1ddf906d16", "https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1/resolve/main/AA-Omniscience_dataset_public.csv"),
    "aime2026/data/train-00000-of-00001.parquet": ("ae72853349a46c5f", "https://huggingface.co/datasets/MathArena/aime_2026"),
    "hmmt2026/data/train-00000-of-00001.parquet": ("0b66a6f02933030b", "https://huggingface.co/datasets/MathArena/hmmt_feb_2026"),
    "medxpert/Text/test.jsonl": ("07ea977f7e326909", "https://huggingface.co/datasets/TsinghuaC3I/MedXpertQA"),
    "bfcl/BFCL_v3_simple.json": ("fbc37b2ad252bf9a", "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard"),
    "bfcl/BFCL_v3_multiple.json": ("aef168155ebd74b7", "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard"),
    "bfcl/possible_answer/BFCL_v3_simple.json": ("2911a2bc00df82c4", "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard"),
    "bfcl/possible_answer/BFCL_v3_multiple.json": ("244e00ce9395df94", "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard"),
    "lcb/test6.jsonl": ("bb4c364f71921c44", "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"),
}
ALLOWED_IMPORTS = {"abc", "array", "bisect", "cmath", "collections", "copy", "dataclasses", "datetime", "decimal", "enum", "fractions", "functools",
                   "heapq", "io", "itertools", "math", "operator", "queue", "random", "re", "statistics", "string", "sys", "time", "typing"}
BANNED_NAMES = {"open", "exec", "eval", "__import__", "compile", "breakpoint", "globals", "getattr", "setattr", "vars"}
PREAMBLE = ("import sys, re, math, heapq, bisect, random, string, itertools, functools, collections, operator\nfrom typing import *\nfrom collections import *\n"
            "from itertools import *\nfrom functools import *\nfrom heapq import *\nfrom bisect import *\nfrom math import *\nfrom builtins import *\nsys.setrecursionlimit(50000)\n")
CALLER = ("import json, sys\np = json.load(sys.stdin)\nns = {'__name__': 'solution'}\nexec(p['code'], ns)\nf = getattr(ns['Solution'](), p['func'])\n"
          "for args, want in p['cases']:\n    got = f(*[json.loads(x) for x in args.split('\\n')])\n"
          "    got = list(got) if isinstance(got, tuple) else got\n    if got != json.loads(want):\n        sys.exit(3)\n")


def path(name: str) -> Path:
    """A data file whose content is the one the scores were made with."""
    p, (digest, url) = DATA / name, FILES[name]
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing. Download it from {url}")
    if not hashlib.sha256(p.read_bytes()).hexdigest().startswith(digest):
        raise ValueError(f"{p} differs from the file these tests were written for")
    return p


def sample(items: list[dict], n: int) -> list[dict]:
    """The first n of a fixed shuffle, so a larger run contains the smaller one. 0 = all."""
    mixed = random.Random(0).sample(items, len(items))
    return mixed[:n] if n else mixed


def interval(right: int, n: int) -> tuple[float, float]:
    """95% Wilson interval of a share."""
    if not n:
        return 0.0, 1.0
    z, p = 1.96, right / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (mid - half) / (1 + z * z / n)), min(1.0, (mid + half) / (1 + z * z / n))


# --- loading ---------------------------------------------------------------------------------------------------------

def gpqa_item(row: dict) -> dict:
    options = [row["Correct Answer"].strip(), *(row[f"Incorrect Answer {i}"].strip() for i in (1, 2, 3))]
    order = random.Random(row["Record ID"]).sample(range(4), 4)
    lines = "\n".join(f"{letter}) {options[i]}" for letter, i in zip("ABCD", order, strict=True))
    return {"id": row["Record ID"], "gold": "ABCD"[order.index(0)],
            "prompt": "Answer the following multiple choice question. The last line of your response should be in the following format: "
                      f"'Answer: A/B/C/D' (e.g. 'Answer: A').\n\n{row['Question'].strip()}\n\n{lines}"}


def private_cases(packed: str) -> list[dict]:
    """The hidden cases are JSON, or JSON in a compressed pickle. The pickle may hold text only."""
    if packed.lstrip().startswith("["):
        return json.loads(packed)

    class TextOnly(pickle.Unpickler):
        def find_class(self, module, name):
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed")
    return json.loads(TextOnly(io.BytesIO(zlib.decompress(base64.b64decode(packed)))).load())


def lcb_item(row: dict) -> dict:
    func = json.loads(row["metadata"] or "{}").get("func_name")
    how = (f"You will use the following starter code to write the solution to the problem and enclose your code within delimiters.\n```python\n{row['starter_code']}\n```" if func else
           "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
           "Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```")
    return {"id": row["question_id"], "level": row["difficulty"], "func": func, "public": json.loads(row["public_test_cases"]), "packed": row["private_test_cases"],
            "question": row["question_content"], "starter": row["starter_code"],
            "prompt": f"### Question:\n{row['question_content']}\n\n### Format: {how}\n\n### Answer: (use the provided format with backticks)\n\n"}


def plain(name: str) -> str:
    """A file name as letters and digits: the zip and the table spell quotes and dashes differently."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def nearest(name: str, names) -> str:
    """The name itself, or the only close one: letters with accents differ between the zip and the table."""
    if name in names:
        return name
    close = difflib.get_close_matches(name, list(names), n=2, cutoff=0.85)
    if len(close) != 1:
        raise ValueError(f"no single document matches {name}")
    return close[0]


def lcr_item(row: dict, text_of) -> dict:
    """A long-document question of AA-LCR: the documents first, then a border, then the question."""
    documents = "\n".join(f'<document name="{name}">\n{text_of(name)}\n</document>' for name in row["data_source_filenames"].split(";"))
    return {"id": f"{row['document_set_id']}-{row['question_id']}", "gold": row["answer"],
            "prompt": f"{documents}\n\nAnswer the question from the documents above. End with your final answer.\n\n{row['question']}"}


def judged(verdict: str, key: str, judge: dict) -> str:
    """The verdict of an answer that a judge has seen. Without a judge it stays open."""
    return ("pass" if judge[key] else "wrong") if verdict == "judge" and key in judge else verdict


# LegalBench: four yes/no and label tasks. The instructions are ours, not the official prompts.
LEGAL = {"hearsay": "Is the evidence in the text hearsay? Hearsay is an out-of-court statement offered to prove the truth of what it asserts.",
         "personal_jurisdiction": "Does a court in the forum state have personal jurisdiction over the defendant under United States law?",
         "contract_nli_confidentiality_of_agreement": "Does the clause say that the receiving party must keep the existence or terms of the agreement confidential?",
         "abercrombie": "How distinctive is the mark for the product, on the Abercrombie scale?"}
JSON_TYPES = {"dict": "object", "float": "number", "tuple": "array", "list": "array", "any": "string"}


def tool_of(function: dict) -> dict:
    """A BFCL function description as an OpenAI tool: JSON type names, and no dot in the tool name."""
    def fix(node):
        if isinstance(node, dict):
            return {k: JSON_TYPES.get(v, v) if k == "type" and isinstance(v, str) else fix(v) for k, v in node.items()}
        return [fix(v) for v in node] if isinstance(node, list) else node
    return {"type": "function", "function": {"name": function["name"].replace(".", "_"), "description": function.get("description", ""), "parameters": fix(function["parameters"])}}


def _jsonl(name: str) -> list[dict]:
    return [json.loads(line) for line in path(name).read_text("utf-8").splitlines() if line.strip()]


def load(test: str) -> list[dict]:
    if test in ("aime26", "hmmt"):
        import pyarrow.parquet as pq
        rows = pq.read_table(path(f"{'aime2026' if test == 'aime26' else 'hmmt2026'}/data/train-00000-of-00001.parquet")).to_pylist()
        return [{"id": str(r["problem_idx"]), "gold": int(r["answer"]) if test == "aime26" else str(r["answer"]),
                 "prompt": f"Solve the following math problem step by step. Put your answer inside \\boxed{{}}.\n\n{r['problem']}"} for r in rows]
    if test == "medx":
        return [{"id": r["id"], "gold": r["label"],
                 "prompt": f"{r['question']}\n\n" + "\n".join(f"{k}) {v}" for k, v in r["options"].items()) + "\n\nThe last line of your response should be 'Answer: X' with one letter."}
                for r in _jsonl("medxpert/Text/test.jsonl")]
    if test == "legal":
        items = []
        for task, question in LEGAL.items():
            with (DATA / "legalbench/data" / task / "test.tsv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            labels = sorted({r["answer"] for r in rows})
            items += [{"id": f"{task}-{r['index']}", "gold": r["answer"], "labels": labels,
                       "prompt": f"{question}\n\nText: {r['text']}\n\nThe last line of your response should be 'Answer: ' and one of: {', '.join(labels)}."} for r in rows]
        return items
    if test == "bfcl":
        items = []
        for part in ("simple", "multiple"):
            gold = {r["id"]: r["ground_truth"] for r in _jsonl(f"bfcl/possible_answer/BFCL_v3_{part}.json")}
            items += [{"id": r["id"], "gold": [{k.replace(".", "_"): v for k, v in call.items()} for call in gold[r["id"]]], "tools": [tool_of(f) for f in r["function"]],
                       "messages": r["question"][0], "prompt": r["question"][0][-1]["content"]} for r in _jsonl(f"bfcl/BFCL_v3_{part}.json")]
        return items
    if test == "omni":
        with path("aa-omniscience/public.csv").open(encoding="utf-8-sig", newline="") as f:
            return [{"id": r["question_id"], "gold": r["answer"], "prompt": f"{r['question']}\n\nAnswer briefly. If you do not know, say that you do not know."} for r in csv.DictReader(f)]
    if test == "lcr":
        with zipfile.ZipFile(path("aa-lcr/extracted-text.zip")) as z:
            found: dict = {}
            for n in z.namelist():
                if not n.endswith("/"):
                    found.setdefault(n.split("/")[-2], {})[plain(n.split("/")[-1])] = n
            with path("aa-lcr/AA-LCR_Dataset.csv").open(encoding="utf-8-sig", newline="") as f:
                return [lcr_item(r, lambda name, r=r: z.read(found[r["document_set_id"]][nearest(plain(name), found[r["document_set_id"]])]).decode("utf-8", "replace")) for r in csv.DictReader(f)]
    if test == "gpqa":
        with path("gpqa/gpqa_diamond.csv").open(encoding="utf-8", newline="") as f:
            return [gpqa_item(r) for r in csv.DictReader(f)]
    if test == "aime":
        rows = [json.loads(line) for part in ("I", "II") for line in path(f"aime/aime2025-{part}.jsonl").read_text("utf-8").splitlines()]
        return [{"id": str(i), "gold": int(re.match(r"\d+", r["answer"])[0]),
                 "prompt": f"Solve the following math problem step by step. Put your answer inside \\boxed{{}}.\n\n{r['question']}"} for i, r in enumerate(rows, 1)]
    if test == "ifbench":
        import pyarrow.parquet as pq  # only this test needs it
        return [{"id": r["key"], "prompt": r["prompt"], "rules": list(zip(r["instruction_id_list"], r["kwargs"], strict=True))} for r in pq.read_table(path("ifbench/test.parquet")).to_pylist()]
    if test == "lcb":
        return [lcb_item(json.loads(line)) for line in path("lcb/test6.jsonl").read_text("utf-8").splitlines()]
    raise ValueError(f"unknown test: {test}")


# --- scoring ---------------------------------------------------------------------------------------------------------

def choice(text: str) -> str | None:
    for pattern in (r"(?i)[*_]{0,2}Answer[*_]{0,2}\s*:[\s*_]{0,2}\s*([A-Z])(?![a-zA-Z0-9])", r"\\boxed\{[^}]*?([A-Z])[^}a-zA-Z]*\}", r"(?i)answer is\s*\(?([A-Z])(?![a-zA-Z0-9])"):
        if found := re.findall(pattern, text):
            return found[-1].upper()
    return None


def boxed_integer(text: str) -> int | None:
    found = re.findall(r"\\boxed\{([^{}]*)", text)
    m = re.match(r"\s*\$?\s*(\d[\d,]*)", found[-1]) if found else None
    return int(m[1].replace(",", "")) if m else None


def boxed(text: str) -> str | None:
    """The content of the last \\boxed{...}, with its inner braces."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth = 1
    for i in range(start + 7, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if not depth:
            return text[start + 7:i]
    return None


def _latex(value: str) -> str:
    return re.sub(r"\s|\\left|\\right|\\!|\\,|\$", "", value.replace("dfrac", "frac").replace("tfrac", "frac"))


def calls_match(answer: str, gold: list) -> bool:
    """BFCL-style, simplified: the same calls in order, every argument among the allowed values, none extra, none required missing."""
    try:
        calls = json.loads(answer)
        if len(calls) != len(gold):
            return False
        for call, want in zip(calls, gold, strict=True):
            (name, allowed), = want.items()
            args = call["arguments"]
            if call["name"] != name or set(args) - set(allowed) or any(k not in args and "" not in v for k, v in allowed.items()):
                return False
            if any(all(v != a for a in allowed[k]) for k, v in args.items()):
                return False
    except (ValueError, TypeError, KeyError, AttributeError):
        return False
    return True


def code_block(text: str) -> str:
    found = re.findall(r"```python[ \t]*\r?\n(.*?)\n?```", text, re.S)
    return found[-1].strip() if found else ""


def follows_rules(prompt: str, rules: list, answer: str) -> bool:
    """Loose mode of IFBench: a rule counts as kept if one of eight variants of the answer keeps it."""
    if str(DATA / "ifbench") not in sys.path:
        sys.path.insert(0, str(DATA / "ifbench"))
    from ifbench.instructions_registry import INSTRUCTION_DICT
    lines = answer.split("\n")
    texts = [answer, *("\n".join(part).strip() for part in (lines[1:], lines[:-1], lines[1:-1]))]
    texts = [t for t in [*texts, *(t.replace("*", "") for t in texts)] if t.strip()]
    for name, kwargs in rules:
        rule = INSTRUCTION_DICT[name](name)
        rule.build_description(**{k: int(v) if isinstance(v, float) and v.is_integer() else v for k, v in kwargs.items() if v is not None})
        if "prompt" in (rule.get_instruction_args() or {}):
            rule.build_description(prompt=prompt)
        if not any(rule.check_following(t) for t in texts):
            return False
    return True


def same_output(got: str, want: str) -> bool:
    a, b = ([line.split() for line in s.strip().splitlines()] for s in (got, want))
    if a == b:
        return True
    try:
        return [[Decimal(x) for x in line] for line in a] == [[Decimal(x) for x in line] for line in b]
    except InvalidOperation:
        return False


def blocked(code: str) -> bool:
    """Raises SyntaxError when the code cannot be read."""
    for node in ast.walk(ast.parse(code)):
        mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        if any(m.split(".")[0] not in ALLOWED_IMPORTS for m in mods) or isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return True
        if isinstance(node, ast.Attribute) and (node.attr.startswith("__") and node.attr != "__init__" or node.attr == "modules"):
            return True
    return False


def run_code(code: str, cases: list[dict], func: str | None, seconds: float = 6) -> str:
    """'pass', 'wrong', 'error', 'timeout', 'blocked' or 'empty'."""
    if not code:
        return "empty"
    try:
        if blocked(code):
            return "blocked"
    except (SyntaxError, ValueError, RecursionError):
        return "error"
    if func:  # one process for all cases, because each case is a call
        jobs = [(CALLER, json.dumps({"code": PREAMBLE + code, "func": func, "cases": [(c["input"], c["output"]) for c in cases]}), None, min(60, seconds * len(cases)))]
    else:
        jobs = [(PREAMBLE + code, c["input"], c["output"], seconds) for c in cases]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        script = Path(tmp) / "solution.py"
        for source, stdin, want, limit in jobs:
            script.write_text(source, "utf-8")
            try:  # ponytail: no memory limit; score after the engine has stopped
                r = subprocess.run([sys.executable, "-I", str(script)], input=stdin, cwd=tmp, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=limit)
            except subprocess.TimeoutExpired:
                return "timeout"
            if r.returncode == 3 and func:
                return "wrong"
            if r.returncode:
                return "error"
            if want is not None and not same_output(r.stdout, want):
                return "wrong"
    return "pass"


def grade(test: str, item: dict, answer: str) -> str:
    if not answer.strip():
        return "empty"
    if test in ("lcr", "omni"):     # the same words pass; anything else waits for a judge
        return "pass" if re.findall(r"\w+", answer.lower()) == re.findall(r"\w+", item["gold"].lower()) else "judge"
    if test == "gpqa":
        return "pass" if choice(answer) == item["gold"] else "wrong"
    if test in ("aime", "aime26"):
        return "pass" if boxed_integer(answer) == item["gold"] else "wrong"
    if test == "medx":
        return "pass" if choice(answer) == item["gold"] else "wrong"
    if test == "legal":
        found = re.findall(r"(?i)answer\**\s*:\s*\**\s*(" + "|".join(map(re.escape, item["labels"])) + r")\b", answer)
        return "pass" if found and found[-1].lower() == item["gold"].lower() else "wrong"
    if test == "hmmt":
        given = boxed(answer)
        if given is None:
            return "wrong"
        return "pass" if _latex(given) == _latex(item["gold"]) else "judge"
    if test == "bfcl":
        return "pass" if calls_match(answer, item["gold"]) else "wrong"
    if test == "ifbench":
        return "pass" if follows_rules(item["prompt"], item["rules"], answer) else "wrong"
    return run_code(code_block(answer), item["public"] + private_cases(item["packed"]), item["func"])
