"""MipMoE meta-harness candidate (baseline).

A single-file harness around a local llama-server OpenAI chat API. Every knob
is read from config.json so the outer loop can mutate it without touching this
code:

  backend             engine label sent as the request "model"
  max_tokens          completion cap per request
  pager_budget_tokens context budget (4 chars per token)
  swarm_slots         number of prompt variants fanned out (1 = no swarm)
  routing             "none" (head page) or "psr" (query-relevant page)

The harness only ever sees id, question and context: run_eval never passes the
expected answer or the grader into a prompt.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DEFAULT_BACKEND_URL = "http://127.0.0.1:8088"
CHARS_PER_TOKEN = 4
DEFAULT_TIMEOUT = 180.0

# Variant 0 is always run alone (single stream); later variants form the swarm.
# Each slot changes the instruction (format, verification, or reasoning stance),
# so a swarm of N slots sends N different prompts rather than N copies.
VARIANTS = (
    "",
    "\nAnswer with only the final value, no explanation.",
    "\nDouble-check the answer against the input before replying.",
    "\nQuote the exact input line that supports your answer, then give the final value.",
    "\nWork through the input step by step, then state the final value on its own line.",
    "\nBefore answering, list any distractor values in the input and rule them out.",
    "\nAnswer, then re-read the question and confirm the answer matches what was asked.",
    "\nIf the input does not contain the answer, reply exactly 'not found'; otherwise give only the value.",
)


def _select_relevant(context: str, question: str, limit: int) -> str:
    """Page the context by query overlap, keeping the original line order."""
    terms = {word for word in re.findall(r"[A-Za-z0-9_]+", question.lower()) if len(word) > 2}
    lines = context.splitlines()
    scored = []
    for index, line in enumerate(lines):
        words = set(re.findall(r"[A-Za-z0-9_]+", line.lower()))
        scored.append((len(words & terms), index, line))
    keep = []
    used = 0
    for _score, index, line in sorted(scored, key=lambda item: (-item[0], item[1])):
        cost = len(line) + 1
        if used + cost > limit:
            continue
        keep.append(index)
        used += cost
    return "\n".join(lines[index] for index in sorted(keep))


def _vote(texts: list[str]) -> str:
    """Majority vote over normalized answers; ties keep the earliest variant."""
    if not texts:
        return ""
    order: list[str] = []
    counts: dict[str, int] = {}
    for text in texts:
        key = " ".join(text.split()).strip().lower()
        if key not in counts:
            counts[key] = 0
            order.append(key)
        counts[key] += 1
    best = max(order, key=lambda key: (counts[key], -order.index(key)))
    for text in texts:
        if " ".join(text.split()).strip().lower() == best:
            return text.strip()
    return texts[0].strip()


class Harness:
    """Configurable prompt/context/swarm wrapper around one OpenAI backend."""

    def __init__(self, config: dict, backend_url: str | None = None) -> None:
        self.config = dict(config or {})
        self.backend_url = (
            backend_url or os.environ.get("MIPMOE_BACKEND_URL") or DEFAULT_BACKEND_URL
        ).rstrip("/")
        self.timeout = float(os.environ.get("MIPMOE_HARNESS_TIMEOUT", DEFAULT_TIMEOUT))

    def _page(self, context: str, question: str) -> str:
        budget = int(self.config.get("pager_budget_tokens", 8192))
        limit = max(256, budget * CHARS_PER_TOKEN)
        if len(context) <= limit:
            return context
        if self.config.get("routing") == "psr":
            return _select_relevant(context, question, limit)
        return context[:limit]

    def _prompt(self, task: dict) -> str:
        context = str(task.get("context") or "")
        question = str(task.get("question") or "")
        if context:
            return f"{self._page(context, question)}\n\n{question}"
        return question

    def _post(self, prompt: str, variant: int) -> dict:
        payload = {
            "model": str(self.config.get("backend", "llama")),
            "messages": [{"role": "user", "content": prompt + VARIANTS[variant]}],
            "max_tokens": int(self.config.get("max_tokens", 128)),
            "temperature": 0.0,
            "stream": False,
        }
        record = {
            "variant": variant,
            "url": f"{self.backend_url}/v1/chat/completions",
            "payload": payload,
        }
        started = time.perf_counter()
        try:
            request = urllib.request.Request(
                record["url"],
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8", "replace")
                record["status"] = response.status
            data = json.loads(raw)
            choice = (data.get("choices") or [{}])[0]
            usage = data.get("usage") or {}
            record.update(
                {
                    "response": data,
                    "text": str((choice.get("message") or {}).get("content") or ""),
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                }
            )
        except Exception as exc:  # a failed request is evidence, not a crash
            record.update(
                {
                    "status": None,
                    "error": f"{type(exc).__name__}: {exc}",
                    "text": "",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                }
            )
        record["wall_s"] = round(time.perf_counter() - started, 6)
        return record

    def answer(self, task: dict) -> dict:
        prompt = self._prompt(task)
        slots = max(1, int(self.config.get("swarm_slots", 1)))
        variants = min(slots, len(VARIANTS))
        requests = [self._post(prompt, 0)]
        swarm_wall = 0.0
        if variants > 1:
            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=variants - 1) as pool:
                requests.extend(pool.map(lambda index: self._post(prompt, index), range(1, variants)))
            swarm_wall = time.perf_counter() - started
        texts = [request["text"] for request in requests if request.get("text")]
        return {
            "text": _vote(texts),
            "requests": requests,
            "swarm_wall_s": round(swarm_wall, 6),
        }
