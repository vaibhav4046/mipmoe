"""Several independent answers to one question with an exact answer, then the majority.

Each attempt has its own seed and sees only the question. In an attempt the model may write one Python program to compute or check
its answer: `guard.run_python` runs it, the output goes back, and the model gives its boxed answer. The majority wins. On a tie the
answer that a program confirmed wins, else the first one.

The program runs with the rights of the user behind a guard rail that is not a sandbox. See `guard`.
"""
from __future__ import annotations

import asyncio
import re
from collections import Counter
from dataclasses import dataclass, field

from .client import ChatClient, reply_text
from .guard import ALLOWED_IMPORTS, run_python

PROGRAM_NOTE = ("\n\nYou may write one Python program to compute or check your answer. To do so, put it in one ```python block and end your reply there: you then get its output. "
                "The program can import only these modules: {modules}. It cannot use files and it has {seconds:g} seconds. Print the result alone on the last line. "
                "Without a program, give the final answer inside \\boxed{{}}.")
AFTER_RUN = "Output of your program:\n\n<output>\n{output}\n</output>\n\nGive your final answer inside \\boxed{{}}."
_PROGRAM = re.compile(r"```(?:python|py)[ \t]*\r?\n(.*?)```", re.S | re.I)


@dataclass
class Reply:
    """An answer and what it cost."""
    answer: str = ""
    finish: str = ""
    requests: int = 0
    tokens: int = 0             # completion tokens, the reasoning included
    prompt_tokens: int = 0


@dataclass
class Voted(Reply):
    votes: list[str | None] = field(default_factory=list)
    confirmed: list[bool] = field(default_factory=list)


async def request(client: ChatClient, cost: Reply, messages: list[dict], think: int, answer: int, seed: int = 0, temperature: float = 0.6) -> tuple[str, str]:
    """(reply text without reasoning, finish reason). Adds the request to ``cost``."""
    mode = {"thinking_budget_tokens": think} if think else {"chat_template_kwargs": {"enable_thinking": False}}
    response = await client({"messages": messages, "max_tokens": think + answer, "temperature": temperature, "seed": seed, **mode})
    text = reply_text(response)
    usage = response.get("usage") or {}
    cost.requests += 1
    cost.tokens += usage.get("completion_tokens") or 0
    cost.prompt_tokens += usage.get("prompt_tokens") or 0
    return text, response["choices"][0].get("finish_reason") or ""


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


def value_of(text: str) -> str | None:
    """The boxed answer in one spelling, so that equal answers vote together."""
    value = boxed(text)
    if value is None:
        return None
    value = re.sub(r"\\left|\\right|\\[!,; ]|\{,\}|\^\{?\\circ\}?|[\s$]", "", value.replace("dfrac", "frac").replace("tfrac", "frac"))
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+", value):
        value = value.replace(",", "")
    return value or None


def confirms(value: str, output: str) -> bool:
    """The last line of the output holds the value, not as a part of another number."""
    lines = output.strip().splitlines()
    return bool(lines) and re.search(rf"(?<![\w.\-/]){re.escape(value)}(?![\w/]|\.\d)", lines[-1].replace(", ", ",")) is not None


async def vote(client: ChatClient, prompt: str, *, candidates: int = 3, think: int = 8192, answer: int = 4096, code_seconds: float = 10) -> Voted:
    """``answer`` of the result is the full final reply of an attempt that gave the winning value."""
    out = Voted()
    note = PROGRAM_NOTE.format(modules=", ".join(sorted(ALLOWED_IMPORTS)), seconds=code_seconds)
    replies: list[tuple[str, str]] = []
    # ponytail: one attempt after the other, so a server with one slot gets no queue; use asyncio.gather when it has more
    for seed in range(max(1, candidates)):
        messages = [{"role": "user", "content": prompt + note}]
        text, finish = await request(client, out, messages, think, answer, seed)
        output = None
        if programs := _PROGRAM.findall(text):
            ran, output = await asyncio.to_thread(run_python, programs[-1], code_seconds)
            messages += [{"role": "assistant", "content": text}, {"role": "user", "content": AFTER_RUN.format(output=output)}]
            text, finish = await request(client, out, messages, think // 2, answer, seed)
            output = output if ran else None
        value = value_of(text)
        replies.append((text, finish))
        out.votes.append(value)
        out.confirmed.append(value is not None and output is not None and confirms(value, output))
    count = Counter(v for v in out.votes if v is not None)
    tied = [i for i, v in enumerate(out.votes) if v is not None and count[v] == max(count.values())]
    best = next((i for i in tied if out.confirmed[i]), tied[0] if tied else 0)
    out.answer, out.finish = replies[best]
    return out
