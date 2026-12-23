"""Deep research over a local corpus with verified citations.

Pipeline: plan sub-questions -> retrieve passages through the context pager
-> ask for claims, each with a source id and a quote -> verify every quote
against the cited passage -> assemble the answer from the claims.

"Verified" means the quote was found in the cited passage (whitespace runs
are compared as single spaces, everything else exactly). It does not prove
that the quote entails the claim. The final answer is assembled from the
model's claims without another model call, so it contains no text that
skipped verification.
"""
from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from pathlib import Path

from apex_harness.context_pager import index_repository, select_with_graph

from .client import ChatClient, ChatError, ask, delegate, extract_json

MAX_SUB_QUESTIONS = 8
MIN_QUOTE_CHARS = 8
DEFAULT_PASSAGE_TOKENS = 4096
UNSUPPORTED_POLICIES = ("remove", "mark")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")

PLAN_SYSTEM = (
    "Break the research question into the few sub-questions needed to answer it. "
    "Reply with one sub-question per line and nothing else."
)
ANSWER_SYSTEM = (
    "Answer the question using only the numbered passages. Reply with a JSON array and "
    'nothing else. Each item is {"claim": "one factual statement", "source": "S<n>", '
    '"quote": "text copied exactly from that passage that supports the claim"}. '
    "If the passages do not answer the question, reply with []."
)


def _squash(text: str) -> str:
    return " ".join(text.split())


def parse_sub_questions(reply: str, limit: int) -> list[str]:
    questions: list[str] = []
    for line in reply.splitlines():
        question = _BULLET_RE.sub("", line).strip()
        if question and question not in questions:
            questions.append(question)
    return questions[:limit]


def retrieve(corpus_root: Path, index: dict, query: str, budget_tokens: int) -> list[dict]:
    """Passages for one query, selected by the pager within the token budget."""
    passages = []
    cache: dict[str, list[str]] = {}
    for entry in select_with_graph(index, query, budget_tokens, root=corpus_root):
        path = entry["path"]
        if path not in cache:
            try:
                cache[path] = (corpus_root / path).read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
            except OSError:
                cache[path] = []
        text = "\n".join(cache[path][entry["start_line"] - 1: entry["end_line"]])
        if text.strip():
            passages.append(
                {
                    "path": path,
                    "start_line": entry["start_line"],
                    "end_line": entry["end_line"],
                    "reason": entry["reason"],
                    "text": text,
                }
            )
    return passages


def verify_claim(claim: object, passages: dict[str, dict]) -> dict:
    """Check one model claim against the passages it was allowed to cite."""
    if not isinstance(claim, dict):
        return {"claim": str(claim), "source": "", "quote": "", "verified": False,
                "reason": "claim is not an object"}
    text = _squash(str(claim.get("claim") or ""))
    source = str(claim.get("source") or "").strip().strip("[]")
    quote = str(claim.get("quote") or "")
    record = {"claim": text, "source": source, "quote": quote, "verified": False}
    if not text:
        reason = "empty claim"
    elif source not in passages:
        reason = "cited source was not among the provided passages"
    elif len(_squash(quote)) < MIN_QUOTE_CHARS:
        reason = f"quote is shorter than {MIN_QUOTE_CHARS} characters"
    elif _squash(quote) not in _squash(passages[source]["text"]):
        reason = "quote not found in the cited passage"
    else:
        record["verified"] = True
        reason = "quote found in the cited passage"
    return {**record, "reason": reason}


def _answer_prompt(question: str, passages: list[dict]) -> str:
    blocks = [
        f"[{p['id']}] {p['path']}:{p['start_line']}-{p['end_line']}\n{p['text']}"
        for p in passages
    ]
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def assemble_answer(sections: list[dict], passages: dict[str, dict], unsupported: str) -> str:
    """Markdown answer built only from the model's claims and real source locations."""
    lines: list[str] = []
    cited: list[str] = []
    for section in sections:
        kept = []
        for claim in section["claims"]:
            if claim["verified"]:
                kept.append(f"- {claim['claim']} [{claim['source']}]")
                if claim["source"] not in cited:
                    cited.append(claim["source"])
            elif unsupported == "mark" and claim["claim"]:
                kept.append(f"- [unverified] {claim['claim']}")
        if kept:
            lines += [f"### {section['sub_question']}", *kept, ""]
    if cited:
        lines.append("Sources:")
        for source in sorted(cited, key=lambda s: int(s[1:])):
            p = passages[source]
            lines.append(f"- {source}: {p['path']}:{p['start_line']}-{p['end_line']}")
    return "\n".join(lines).strip()


async def deep_research(
    client: ChatClient,
    corpus_root: str | Path,
    question: str,
    *,
    max_sub_questions: int = 4,
    passage_budget_tokens: int = DEFAULT_PASSAGE_TOKENS,
    unsupported: str = "remove",
    run_many: Callable[[list[str]], Awaitable[list]] | None = None,
    skills_text: str = "",
) -> dict:
    """Research ``question`` over ``corpus_root`` and report verified citations.

    With ``run_many`` the per-sub-question answers are delegated in parallel;
    otherwise they are asked one at a time through ``client``.
    """
    if unsupported not in UNSUPPORTED_POLICIES:
        raise ValueError(f"unsupported must be one of {UNSUPPORTED_POLICIES}")
    question = question.strip()
    if not question:
        raise ValueError("question is empty")
    limit = max(1, min(int(max_sub_questions), MAX_SUB_QUESTIONS))
    corpus_root = Path(corpus_root)

    planned = parse_sub_questions(
        await ask(
            client,
            [{"role": "system", "content": PLAN_SYSTEM}, {"role": "user", "content": question}],
        ),
        limit,
    )
    sub_questions = planned or [question]

    index = index_repository(corpus_root)
    passages: dict[str, dict] = {}
    by_location: dict[tuple, str] = {}
    sections: list[dict] = []
    for sub_question in sub_questions:
        ids = []
        for passage in retrieve(corpus_root, index, sub_question, passage_budget_tokens):
            location = (passage["path"], passage["start_line"], passage["end_line"])
            if location not in by_location:
                by_location[location] = f"S{len(passages) + 1}"
                passages[by_location[location]] = {**passage, "id": by_location[location]}
            ids.append(by_location[location])
        sections.append({"sub_question": sub_question, "passage_ids": ids, "claims": []})

    system = ANSWER_SYSTEM + (f"\n\n{skills_text}" if skills_text else "")
    askable = [section for section in sections if section["passage_ids"]]
    prompts = [
        _answer_prompt(s["sub_question"], [passages[i] for i in s["passage_ids"]]) for s in askable
    ]
    errors: list[str] = []
    if run_many is not None and prompts:
        outcomes = await delegate(run_many, [f"{system}\n\n{prompt}" for prompt in prompts])
        replies = [outcome["text"] for outcome in outcomes]
        errors += [f"sub-agent {o['index']}: {o['error']}" for o in outcomes if o["error"]]
    else:
        replies = []
        for prompt in prompts:
            try:
                replies.append(
                    await ask(
                        client,
                        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    )
                )
            except ChatError as exc:
                replies.append("")
                errors.append(str(exc))

    for section, reply in zip(askable, replies):
        claims = extract_json(reply)
        if not isinstance(claims, list):
            if reply.strip():
                errors.append(f"{section['sub_question']}: reply was not a JSON array of claims")
            continue
        allowed = {i: passages[i] for i in section["passage_ids"]}
        section["claims"] = [verify_claim(claim, allowed) for claim in claims]

    claims = [
        {"sub_question": s["sub_question"], **claim} for s in sections for claim in s["claims"]
    ]
    failed = sum(1 for claim in claims if not claim["verified"])
    return {
        "mode": "research",
        "question": question,
        "sub_questions": sub_questions,
        "plan_fallback": not planned,
        "passages": [
            {key: p[key] for key in ("id", "path", "start_line", "end_line", "reason")}
            for p in passages.values()
        ],
        "claims": claims,
        "answer": assemble_answer(sections, passages, unsupported),
        "unsupported": unsupported,
        "citations_checked": len(claims),
        "citations_failed": failed,
        "verified": bool(claims) and failed == 0,
        "delegated": run_many is not None and bool(prompts),
        "errors": errors,
    }
