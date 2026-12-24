"""Answer a request, check the reply against the constraints of the request, and rewrite once if one fails.

The model lists the constraints from the request alone, before it sees a reply in that conversation. Code checks the counts and the
formats. The model judges the rest.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .client import ChatClient, extract_json
from .vote import Reply, request

LIST_TASK = """Below is a request that another assistant will answer. Do not answer it. List each constraint that the reply must keep, as a JSON array.
Each item is {"text": "<the constraint in your words>", "kind": "<kind>"} and the fields of its kind:
- "words", "sentences", "paragraphs", "bullets", "highlights" (*marked text*): "min" and/or "max" for the whole reply. For an exact number give both.
- "keyword": "word" (a word, phrase or punctuation mark) and "min" and/or "max" occurrences in the whole reply. "max": 0 means that it must not occur.
- "starts_with", "ends_with": "value", the exact text.
- "lowercase", "uppercase", "json", "quoted" (the whole reply is in double quotation marks), "title" (a title in <<double angle brackets>>): no field.
- "other": everything else, such as a limit for one section, a count of letters, or a rule about style or content.

<request>
"""
JUDGE_TASK = ("<request>\n{prompt}\n</request>\n\n<reply>\n{reply}\n</reply>\n\nCheck the reply against these constraints:\n{constraints}\n\n"
              'Output a JSON array of the broken ones only, as {{"n": <number>, "why": "<short reason>"}}. Output [] if the reply keeps them all.')
REWRITE_TASK = ("Your reply does not keep these constraints:\n{failures}\n\nRewrite the whole reply so that it keeps every constraint of my first message. "
                "Output only the new reply.")

_WORD = re.compile(r"\w+(?:['’-]\w+)*")


def _keyword(rule: dict, text: str) -> int | None:
    word = str(rule["word"])
    if len(word) == 1 and word.isalpha():      # a count of letters or a count of the word "a": the judge decides
        return None
    pattern = (r"\b" if word[0].isalnum() else "") + re.escape(word) + (r"\b" if word[-1].isalnum() else "")
    return len(re.findall(pattern, text, re.I))


def _is_json(rule: dict, text: str) -> bool:
    try:
        json.loads(re.sub(r"^```\w*\s*|\s*```$", "", text))
        return True
    except ValueError:
        return False


COUNTS = {
    "words": lambda rule, text: len(_WORD.findall(text)),
    "sentences": lambda rule, text: sum(bool(_WORD.search(s)) for s in re.split(r"(?<=[.!?])[\"')\]*]*\s+", text)),
    "paragraphs": lambda rule, text: sum(bool(_WORD.search(p)) for p in re.split(r"\n\s*\n", text)),
    "bullets": lambda rule, text: len(re.findall(r"(?m)^\s*(?:[-•]|\*(?!\*))\s+\S", text)),
    "highlights": lambda rule, text: len(re.findall(r"(?<![*\w])(\*{1,2})(?![\s*])[^*\n]+?(?<!\s)\1(?!\*)", text)),
    "keyword": _keyword,
}
FORMATS = {
    "starts_with": lambda rule, text: text.lstrip('"\'*# ').startswith(rule["value"].strip('"')),
    "ends_with": lambda rule, text: text.rstrip('"\'* ').endswith(rule["value"].strip('"').rstrip('"\'* ')),
    "lowercase": lambda rule, text: text == text.lower(),
    "uppercase": lambda rule, text: text == text.upper(),
    "quoted": lambda rule, text: len(text) > 1 and text.startswith('"') and text.endswith('"'),
    "title": lambda rule, text: re.search(r"<<[^<>\n]+>>", text) is not None,
    "json": _is_json,
}


def check(rule: dict, text: str) -> tuple[bool, str] | None:
    """(kept, what the reply has), or None when code cannot check the rule. The rule comes from the model, so every field may be wrong."""
    text = text.strip()
    try:
        kind = rule.get("kind")
        if kind in FORMATS:
            return FORMATS[kind](rule, text), "the reply does not"
        if kind not in COUNTS:
            return None
        low, high = rule.get("min"), rule.get("max")
        if low is None and high is None:
            return None
        count = COUNTS[kind](rule, text)
        if count is None:
            return None
        return (low is None or count >= int(low)) and (high is None or count <= int(high)), f"the reply has {count}"
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None


def _objects(text: str) -> list[dict]:
    found = extract_json(text)
    return [x for x in found if isinstance(x, dict)] if isinstance(found, list) else []


@dataclass
class Checked(Reply):
    constraints: list[dict] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)       # constraints that the first reply broke
    rewritten: bool = False


async def recheck(client: ChatClient, prompt: str, *, think: int = 8192, answer: int = 4096) -> Checked:
    """``answer`` of the result is the first reply, or its one rewrite when a constraint failed."""
    out = Checked()
    first = [{"role": "user", "content": prompt}]
    draft, out.finish = await request(client, out, first, think, answer)
    out.answer = draft
    listed, _ = await request(client, out, [{"role": "user", "content": f"{LIST_TASK}{prompt}\n</request>"}], think // 4, answer)
    out.constraints = _objects(listed)
    results = [(str(rule.get("text") or rule), check(rule, draft)) for rule in out.constraints]
    out.failed = [f"{name} ({result[1]})" for name, result in results if result and not result[0]]
    if judged := [name for name, result in results if result is None]:
        numbered = "\n".join(f"{i}. {name}" for i, name in enumerate(judged, 1))
        verdict, _ = await request(client, out, [{"role": "user", "content": JUDGE_TASK.format(prompt=prompt, reply=draft, constraints=numbered)}], think // 4, answer)
        out.failed += [f"{judged[n - 1]} ({x.get('why', 'broken')})" for x in _objects(verdict) if isinstance(n := x.get("n"), int) and 0 < n <= len(judged)]
    if not out.failed:
        return out
    again = [*first, {"role": "assistant", "content": draft}, {"role": "user", "content": REWRITE_TASK.format(failures="\n".join(f"- {f}" for f in out.failed))}]
    text, finish = await request(client, out, again, think // 2, answer)

    def broken(reply: str) -> int:
        return sum(not result[0] for rule in out.constraints if (result := check(rule, reply)))

    if text and broken(text) <= broken(draft):      # a rewrite that code can see is worse is dropped; this costs no request
        out.answer, out.finish, out.rewritten = text, finish, True
    return out
