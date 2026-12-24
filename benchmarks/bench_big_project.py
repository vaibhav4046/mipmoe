"""Questions about more than 1M tokens of files, answered by the agent, which searches and reads only what it needs.

Folder `text` holds the same tokens and the same three hidden facts as the full 1M window of bench_filled_context.py. Folder `engine` holds
llama.cpp sources with this project's patch; the ten questions about it cannot be answered from training. The `bare` arm asks the model
without the files, to show how many answers are guesses. Start a server first.

    uv run --no-project --with httpx python -u benchmarks/bench_big_project.py --label fast-64k --arms agent bare
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
import bench_filled_context as window  # noqa: E402

OUT = ROOT / "benchmarks/results/big_project.json"
ENGINE = ("src", "common", "ggml/src/ggml-cpu", "ggml/src/ggml-cuda")
CHUNK = 60_000      # characters in one text file
QUESTIONS = {
    "facts": ("Three lines in the folder `text` give a storage code: for the harbour, the orchard and the lighthouse. Give the three codes in this order.", r"7319\D+2864\D+5507"),
    "active": ("The engine can keep the K/V cache in host memory, with a raw active window. How many MiB does that window get when the user sets no size?", r"\b256\b"),
    "block": ("In the host K/V tier, how many rows does one compressed block hold?", r"\b16\b"),
    "cold": ("In which ggml tensor type does the host K/V tier store rows outside the active window?", r"(?i)q3_k"),
    "arch": ("The host K/V tier works for one model architecture only. Which one?", r"(?i)qwen4_?exp"),
    "shortlist": ("The LM head has a shortlist of the active vocabulary. How many entries does it have by default?", r"\b16[ ,]?384\b"),
    "repack": ("CPU experts can be repacked into a bounded cache for AVX2/VNNI. What is the default budget of that cache in MiB?", r"\b1[ ,]?024\b"),
    "prefetch": ("CPU attention over the host K/V tier fetches rows ahead of use. How many rows ahead?", r"\b12\b"),
    "verify": ("An expert cap applies only to small batches that verify draft tokens. What is the largest number of tokens in such a batch?", r"\b8\b"),
    "sketch": ("The mixture-of-experts cache can skip experts with the help of a sketched residual. How many dimensions does the sketch have?", r"\b64\b"),
    "slots": ("What is the largest number of parallel sequences that the host K/V tier accepts?", r"(?i)\b(1|one)\b"),
}
TAIL = "\n\nEnd your reply with one line: `ANSWER:` and the answer only."


def answer_line(text: str) -> str:
    found = re.findall(r"ANSWER:\W*(.+)", text)
    return found[-1] if found else ""


def right(name: str, text: str) -> bool:
    return re.search(QUESTIONS[name][1], answer_line(text)) is not None


def build(folder: Path, tokens: int) -> int:
    """Writes the files and returns their token count."""
    whole = window.filled_prompt(tokens).removesuffix(window.QUESTION)
    # The text is made of the files of this repository. A file about this test, or with the planted codes, holds answers.
    text = whole
    for file in [*(ROOT / "tests").glob("*.py"), *(ROOT / "benchmarks").glob("*.py")]:
        source = file.read_text("utf-8", errors="replace")
        if "big_project" in source or "7319" in source or "ANSWER:" in source:
            text = text.replace(source, "")
    left = [sign for sign in ("big_project", "QUESTIONS = {", '"7319"', "ANSWER:") if sign in text]
    if left:
        raise SystemExit(f"answers can still be in the folder: {left}")
    (folder / "text").mkdir()
    for n, start in enumerate(range(0, len(text), CHUNK)):
        (folder / f"text/part_{n:03}.txt").write_text(text[start:start + CHUNK], "utf-8", newline="\n")
    for part in ENGINE:
        shutil.copytree(ROOT / "tools/llama_src" / part, folder / "engine" / part, ignore=lambda d, names: [n for n in names if not (Path(d) / n).is_dir() and Path(n).suffix not in (".c", ".h", ".cpp", ".cu", ".cuh")])
    return sum(len(httpx.post(window.URL + "/tokenize", json={"content": f.read_text("utf-8", errors="replace")}, timeout=300).json()["tokens"]) for f in folder.rglob("*") if f.is_file())


def ask_agent(question: str, folder: Path, a: argparse.Namespace) -> dict:
    cmd = [sys.executable, "-m", "apex_harness", "agent", "-p", f"Answer a question about the files in this folder. Search first, then read only the lines you need. Change nothing.\n\n{question}{TAIL}",
           "--workspace", str(folder), "--base-url", a.url + "/v1", "--max-turns", "25", "--think", "24576"]
    try:
        r = subprocess.run(cmd, cwd=a.harness, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=a.seconds, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    except subprocess.TimeoutExpired:
        return {"text": "", "finish": "timeout"}
    last = next((json.loads(line) for line in reversed(r.stdout.splitlines()) if line.startswith("{") and '"result"' in line), {})
    return {"text": str(last.get("result") or r.stdout[-3000:]), "finish": last.get("subtype", "no_result"), "turns": last.get("num_turns"), "usage": last.get("usage")}


def ask_bare(question: str, folder: Path, a: argparse.Namespace) -> dict:
    r = httpx.post(a.url + "/v1/chat/completions", timeout=a.seconds, json={"messages": [{"role": "user", "content": f"This is about a patched copy of llama.cpp. If you do not know, guess.\n\n{question}{TAIL}"}],
                                                                            "temperature": 0, "max_tokens": 28672, "thinking_budget_tokens": 24576})
    r.raise_for_status()
    choice = r.json()["choices"][0]
    return {"text": choice["message"].get("content") or "", "finish": choice["finish_reason"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--arms", nargs="+", choices=["agent", "bare"], default=["agent"])
    ap.add_argument("--tokens", type=int, default=1_040_000, help="size of the folder `text`")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--seconds", type=float, default=1800)
    ap.add_argument("--harness", type=Path, default=ROOT, help="folder with the apex_harness to test")
    a = ap.parse_args()
    window.URL = a.url
    doc = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {"rows": []}
    with tempfile.TemporaryDirectory(prefix="big_", ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        tokens = build(folder, a.tokens)
        print(f"{tokens} tokens of files", flush=True)
        for arm in a.arms:
            answers = []
            for name, (question, _) in QUESTIONS.items():
                t0 = time.perf_counter()
                got = {"agent": ask_agent, "bare": ask_bare}[arm](question, folder, a)
                answers.append({"name": name, "right": right(name, got["text"]), "answer": answer_line(got.pop("text"))[:200], "wall_s": round(time.perf_counter() - t0, 1), **got})
                print(arm, answers[-1], flush=True)
            row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "label": a.label, "arm": arm, "file_tokens": tokens, "right": sum(x["right"] for x in answers), "of": len(answers), "answers": answers}
            doc["rows"].append(row)
            OUT.write_text(json.dumps(doc, indent=1) + "\n", "utf-8", newline="\n")
            print({k: v for k, v in row.items() if k != "answers"}, "BIGDONE" if arm == a.arms[-1] else "", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
