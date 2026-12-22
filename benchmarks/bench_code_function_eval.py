"""Functional coding check: the model writes 24 small Python functions and each one is executed against asserts.

A 24-item smoke gate that separates a usable coding profile from a broken one. It is not HumanEval and must not be
quoted as such. Problems are written for this repo; none is a Meta-Harness search or held-out task.

Generated code runs in a child interpreter (python -I, empty temp dir, 10 s timeout) after an import allowlist check.
That is a guardrail for local model output, not a sandbox.

Writes benchmarks/results/code_function_eval.json (one row per model and flag set).
"""
from __future__ import annotations

import argparse
import ast
import datetime
import json
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_reap_vram import ROOT, TelemetryMonitor  # noqa: E402
from bench_resident_swarm import URL, WORK, launch  # noqa: E402

OUT = ROOT / "benchmarks/results/code_function_eval.json"
SAFE_IMPORTS = {"re", "math", "collections", "itertools", "functools", "string", "typing", "heapq", "bisect", "json", "operator"}
BANNED_NAMES = {"open", "exec", "eval", "__import__", "compile", "input"}
PROBLEMS = [
    ("is_palindrome(s)", "True if s reads the same backwards, ignoring case and non-alphanumerics", "f('A man, a plan, a canal: Panama') and not f('ab') and f('')"),
    ("sum_even(xs)", "the sum of the even integers in the list xs", "f([1,2,3,4])==6 and f([])==0 and f([-2,5])==-2"),
    ("fib(n)", "the n-th Fibonacci number with fib(0)=0 and fib(1)=1", "[f(i) for i in range(8)]==[0,1,1,2,3,5,8,13]"),
    ("flatten(xs)", "a flat list from an arbitrarily nested list xs", "f([1,[2,[3,[]],4]])==[1,2,3,4]"),
    ("word_count(s)", "a dict mapping each lowercase whitespace-separated word to its count", "f('A a b')=={'a':2,'b':1} and f('')=={}"),
    ("rotate(xs, k)", "the list xs rotated right by k positions (k may exceed len(xs), xs may be empty)", "f([1,2,3],1)==[3,1,2] and f([1,2,3],4)==[3,1,2] and f([],3)==[]"),
    ("binary_search(xs, t)", "the index of t in the sorted list xs, or -1", "f([1,3,5,7],5)==2 and f([1,3],2)==-1 and f([],1)==-1"),
    ("merge_intervals(iv)", "the list of merged overlapping [start, end] intervals, sorted by start", "[list(x) for x in f([[8,10],[1,3],[2,6]])]==[[1,6],[8,10]] and f([])==[]"),
    ("is_balanced(s)", "True if the brackets ()[]{} in s are balanced; ignore other characters", "f('a(b[c]{d})') and not f('(]') and not f('(') and f('')"),
    ("primes_below(n)", "the list of primes strictly less than n", "f(12)==[2,3,5,7,11] and f(2)==[]"),
    ("gcd(a, b)", "the greatest common divisor of two non-negative integers", "f(12,18)==6 and f(7,0)==7"),
    ("roman_to_int(s)", "the integer value of the Roman numeral s", "f('MCMXCIV')==1994 and f('III')==3"),
    ("int_to_roman(n)", "the Roman numeral for the integer n (1 to 3999)", "f(1994)=='MCMXCIV' and f(4)=='IV'"),
    ("transpose(m)", "the transpose of a rectangular matrix given as a list of row lists, as a list of lists", "f([[1,2,3],[4,5,6]])==[[1,4],[2,5],[3,6]]"),
    ("dedupe(xs)", "xs without duplicates, keeping first occurrences in order", "f([3,1,3,2,1])==[3,1,2]"),
    ("two_sum(xs, t)", "a pair (i, j) with i < j and xs[i] + xs[j] == t, or None", "tuple(f([2,7,11],18))==(1,2) and f([1],2) is None"),
    ("longest_unique(s)", "the length of the longest substring of s without repeated characters", "f('abcabcbb')==3 and f('')==0 and f('bbb')==1"),
    ("levenshtein(a, b)", "the edit distance between strings a and b", "f('kitten','sitting')==3 and f('','ab')==2"),
    ("run_length(s)", "the run-length encoding of s as a list of (char, count) tuples", "[tuple(x) for x in f('aabccc')]==[('a',2),('b',1),('c',3)] and f('')==[]"),
    ("chunk(xs, n)", "xs split into consecutive lists of length n; the last may be shorter", "f([1,2,3,4,5],2)==[[1,2],[3,4],[5]] and f([],3)==[]"),
    ("parse_kv(s)", "a dict of strings from text like 'a=1;b=2', ignoring empty segments and trimming spaces", "f('a=1; b=2;')=={'a':'1','b':'2'} and f('')=={}"),
    ("title_case(s)", "s with the first letter of each space-separated word upper-cased and the rest lower-cased", "f('hELLO wORLD')=='Hello World'"),
    ("max_subarray(xs)", "the largest sum of a non-empty contiguous subarray of xs", "f([-2,1,-3,4,-1,2,1,-5,4])==6 and f([-3,-1])==-1"),
    ("to_base(n, b)", "the non-negative integer n written in base b (2 to 16) with lowercase digits", "f(255,16)=='ff' and f(5,2)=='101' and f(0,2)=='0'"),
]


def extract(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return (max(blocks, key=len) if blocks else text).strip()


def check(code: str, name: str, test: str) -> str:
    """'pass', or the reason it failed."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg}"
    for node in ast.walk(tree):
        mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        if any(m.split(".")[0] not in SAFE_IMPORTS for m in mods):
            return f"import not allowed: {mods}"
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"builtin not allowed: {node.id}"
    with tempfile.TemporaryDirectory() as tmp:
        try:
            r = subprocess.run([sys.executable, "-I", "-c", f"{code}\nf = {name}\nassert ({test}), 'wrong answer'"],
                               cwd=tmp, capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            return "timeout"
    return "pass" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["nonzero exit"])[-1][:160]


def solve(url: str, sig: str, desc: str, test: str) -> dict:
    r = httpx.post(url + "/v1/chat/completions", timeout=300, json={
        "model": "local", "temperature": 0.0, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": f"Write a Python function `{sig}` that returns {desc}. Reply with one python code block containing only the function and any imports."}]})
    r.raise_for_status()
    d = r.json()
    code = extract(d["choices"][0]["message"].get("content") or "")
    name = sig.split("(")[0]
    return {"problem": name, "result": check(code, name, test), "tokens": d["usage"]["completion_tokens"], "code": code}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, help="GGUF to launch with llama-server")
    ap.add_argument("--url", help="use an already running OpenAI-compatible server instead of launching one")
    ap.add_argument("--label", required=True)
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra llama-server flags (last)")
    a = ap.parse_args()
    WORK.mkdir(exist_ok=True)
    mon, proc = TelemetryMonitor(), None
    mon.start()
    try:
        if a.model:
            proc = launch(a.model, a.streams, 2048, 512, a.extra, WORK / "code_function_eval.log")
        t0 = time.perf_counter()
        with ThreadPoolExecutor(a.streams) as ex:
            res = list(ex.map(lambda p: solve(a.url or URL, *p), PROBLEMS))
        wall = time.perf_counter() - t0
    finally:
        tele = mon.stop()
        if proc:
            proc.kill()
            proc.wait(10)
    n_pass, toks = sum(r["result"] == "pass" for r in res), sum(r["tokens"] for r in res)
    row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "label": a.label, "model": a.model.name if a.model else a.url,
           "flags": a.extra, "streams": a.streams, "passed": n_pass, "total": len(res), "tokens": toks, "wall_s": round(wall, 1),
           "swarm_aggregate_wall_tok_s": round(toks / wall, 1), "telemetry": tele, "results": res}
    doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {"rows": []}
    doc["rows"].append(row)
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(a.label, f"{n_pass}/{len(res)}", toks, "tok", row["wall_s"], "s", row["swarm_aggregate_wall_tok_s"], "tok/s | vram",
          tele["peak_dedicated_vram_mib"], "spill", tele["shared_gpu_memory_growth_mb"], "min_ram_gb", tele["min_ram_avail_gb"])
    for r in res:
        if r["result"] != "pass":
            print("  FAIL", r["problem"], "-", r["result"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
