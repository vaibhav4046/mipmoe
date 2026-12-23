"""``apex research``: a cited Markdown report from a local folder, Wikipedia and arXiv, or both.

Web pages are read first and saved as text in a temporary folder. The same
pipeline (``apex_harness.agent.research``) then works on the folder and on the pages.
A claim is kept only when its quote is in the passage it cites, and the source
list is built from passages that were really read, never from the model's text.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
import tempfile
from itertools import zip_longest
from pathlib import Path

from apex_harness.agent.client import ChatClient, ChatError, HttpChatClient, ask, find_local_server
from apex_harness.agent.research import MAX_SUB_QUESTIONS, deep_research, parse_sub_questions

MAX_QUERIES = 3
MAX_PAGES = 6
SECTION_CHARS = 1500
QUERY_SYSTEM = (
    f"Write up to {MAX_QUERIES} short keyword queries that find encyclopedia articles and papers for the question. "
    "Reply with one query per line and nothing else."
)


def _as_markdown(title: str, text: str) -> str:
    """Page text in short sections, so that one passage fits the retrieval budget."""
    sections, size = [[]], 0
    for line in re.sub(r"(?m)^(\s*)(?=#|```|~~~)", r"\1. ", text).splitlines():
        for piece in re.findall(r".{1,1500}(?:\s|$)|\S{1,1500}", line):
            if size + len(piece) > SECTION_CHARS and sections[-1]:
                sections.append([])
                size = 0
            sections[-1].append(piece.strip())
            size += len(piece)
    name = " ".join(title.split()) or "Page"
    return "\n\n".join(f"# {name} ({number})\n" + "\n".join(lines) for number, lines in enumerate(sections, 1)) + "\n"


async def _read_web(client: ChatClient, question: str, folder: Path) -> tuple[dict[str, str], list[str]]:
    """Search, read and save pages. Returns {file name: source line} and the problems."""
    from apex_harness.agent import web

    reply = await ask(client, [{"role": "system", "content": QUERY_SYSTEM}, {"role": "user", "content": question}])
    sources, errors, seen = {}, [], set()
    for query in parse_sub_questions(reply, MAX_QUERIES) or [question]:
        hits, problems = await asyncio.to_thread(web.search, query)
        errors += problems
        pages, papers = [h for h in hits if not h.complete], [h for h in hits if h.complete]
        for hit in [h for pair in zip_longest(pages[:2], papers[:2]) for h in pair if h]:
            if hit.url in seen or len(sources) >= MAX_PAGES:
                continue
            seen.add(hit.url)
            text, note = hit.text, " (abstract)"
            if not hit.complete:
                try:
                    text, note = (await asyncio.to_thread(web.fetch, hit.url)).text, ""
                except web.WebError as exc:
                    errors.append(f"{hit.url}: {exc}")
                    continue
            name = f"page{len(sources) + 1}.md"
            (folder / name).write_text(_as_markdown(hit.title, text), encoding="utf-8")
            sources[name] = f"{hit.title}{note}, {hit.url}"
    return sources, errors


def _claim_text(text: str) -> str:
    """The claim without links or reference marks that the model invented."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\(?(?:see\s+)?(?:https?://|www\.)[^\s)]+\)?", "", text)
    return _plain(re.sub(r"\[\s*S?\d+(?:\s*[,;-]\s*S?\d+)*\s*\]", "", text))


def _plain(text: str) -> str:
    """One line of text in which Markdown and HTML make no link, image or tag."""
    return re.sub(r"([\\\[\]])", r"\\\1", " ".join(text.split())).replace("<", "&lt;").replace(">", "&gt;")


def _render(question: str, parts: list[tuple[dict, dict[str, str] | None]], problems: list[str]) -> dict:
    lines, sources, kept, dropped = [f"# {_plain(question)}", ""], {}, 0, 0
    for result, pages in parts:
        passages = {p["id"]: p for p in result["passages"]}
        dropped += result["citations_failed"]
        for heading in result["sub_questions"]:
            claims = []
            for claim in result["claims"]:
                text = _claim_text(claim["claim"])
                if claim["sub_question"] != heading or not claim["verified"] or not text:
                    continue
                passage = passages[claim["source"]]
                where = pages[passage["path"]] if pages else f"{passage['path']}:{passage['start_line']}-{passage['end_line']}"
                claims.append(f"- {text} [{sources.setdefault(where, len(sources) + 1)}]")
            if claims:
                lines += [f"## {_claim_text(heading) or 'Findings'}", "", *claims, ""]
                kept += len(claims)
    if not kept:
        lines += ["No supported answer was found in the sources that were read.", ""]
    if sources:
        lines += ["## Sources", "", *(f"[{number}] {_plain(where)}  " for where, number in sources.items()), ""]
    lines += ["## Notes", "", "- Each claim has a quote that was found in the cited source. This does not prove that the source is right or that it supports the claim.",
              f"- {dropped} claims were left out because their quote was not found.", *(f"- Problem: {_plain(p[:300])}" for p in problems), ""]
    return {"report": "\n".join(lines), "claims_kept": kept, "claims_dropped": dropped, "problems": problems}


async def run_research(client: ChatClient, question: str, *, corpus: str | Path | None = None, web: bool = False,
                       max_sub_questions: int = 4) -> dict:
    """Research a question; returns the Markdown ``report`` and counts."""
    if not question.strip():
        raise ValueError("the question is empty")
    if corpus is None and not web:
        raise ValueError("nothing to read: give --folder, --web, or both")
    parts: list[tuple[dict, dict[str, str] | None]] = []
    problems: list[str] = []
    if corpus is not None:
        parts.append((await deep_research(client, corpus, question, max_sub_questions=max_sub_questions), None))
    if web:
        with tempfile.TemporaryDirectory(prefix="apex-research-") as folder:
            pages, problems = await _read_web(client, question, Path(folder))
            if pages:
                parts.append((await deep_research(client, folder, question, max_sub_questions=max_sub_questions), pages))
            else:
                problems.append("no web page could be read")
    for result, _ in parts:
        problems += result["errors"]
    return _render(question, parts, problems)


def local_client(base_url: str | None) -> ChatClient | None:
    url = base_url or os.environ.get("APEX_GATEWAY_URL") or find_local_server()
    return HttpChatClient(url) if url else None


def _command(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.exists():
        print(f"error: {out} exists; choose another file with --out", file=sys.stderr)
        return 1
    client = local_client(args.base_url)
    if client is None:
        print('error: no model server is running on this machine. Start one and wait for "ready":\n'
              "  apex serve --mode resident-full --run", file=sys.stderr)
        return 1
    try:
        result = asyncio.run(run_research(client, args.question, corpus=args.folder, web=args.web, max_sub_questions=args.max_sub_questions))
        with out.open("x", encoding="utf-8") as file:
            file.write(result["report"])
    except (ChatError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {out}: {result['claims_kept']} cited claims, {result['claims_dropped']} left out")
    for problem in result["problems"]:
        print(f"problem: {problem}", file=sys.stderr)
    return 0 if result["claims_kept"] else 1


def add_parser(subparsers) -> None:
    parser = subparsers.add_parser("research", help="write a cited Markdown report from a folder, Wikipedia and arXiv")
    parser.add_argument("question")
    parser.add_argument("--folder", default=None, help="read source code and Markdown files in this folder")
    parser.add_argument("--web", action="store_true", help="search Wikipedia and arXiv; your queries are sent to them")
    parser.add_argument("--out", default="research.md", help="report file to create (default research.md)")
    parser.add_argument("--max-sub-questions", type=int, choices=range(1, MAX_SUB_QUESTIONS + 1), default=4)
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (default: the local gateway, else the engine)")
    parser.set_defaults(func=_command)
