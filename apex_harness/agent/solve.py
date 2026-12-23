"""Write one file until a check passes. The model only reasons and writes; Apex saves the file, runs the check and reports.

Small models lose their way when they must also drive tools. Here each request asks for one complete file. Three things raise the score:

  * a reply that ran out of tokens while reasoning is not lost: its notes go into a second request that asks for the code at once
  * a failed check goes back to the model with the end of its output
  * an attempt that does not get better is dropped, and the next one starts from the task alone with another seed

The check runs code that the model wrote, with the rights of the user. It comes from the caller and never from the model.
"""
from __future__ import annotations

import ast
import asyncio
import datetime
import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path


from .check import run_check, without_times
from .client import ENGINE_URL, ChatClient, ChatError, HttpChatClient, find_local_server, reply_message
from .paths import resolve_inside

NOTES_CHARS = 30_000        # about 8K tokens of the model's own reasoning
FAILURE_CHARS = 3_000
FAILURE_MAX_LINES = 40
_BLOCK = re.compile(r"^```[^\n`]*\n(.*?)^```[ \t]*$", re.S | re.M)


def _tail_lines(text: str, max_lines: int = FAILURE_MAX_LINES) -> str:
    lines = text[-FAILURE_CHARS:].splitlines()
    return "\n".join(lines[-max_lines:])


def _append_star_trace(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


@dataclass(frozen=True)
class Limits:
    think: int = 8192           # reasoning tokens of a first draft; a repair gets half
    answer: int = 4096          # tokens for the file
    attempts: int = 3
    repairs: int = 2            # per attempt
    seconds: float | None = None


@dataclass
class Outcome:
    passed: bool = False
    reason: str = ""
    attempts: int = 0
    requests: int = 0
    rescued: int = 0            # drafts that came from the notes of a cut-off reply
    tokens: int = 0
    seconds: float = 0.0
    checks: list[bool] = field(default_factory=list)


def file_in(text: str) -> str | None:
    """The last complete code block. A block without an end was cut off and does not count."""
    found = _BLOCK.findall(text)
    return found[-1] if found and found[-1].strip() else None


class _Run:
    def __init__(self, client: ChatClient, limits: Limits, emit: Callable[[dict], None]) -> None:
        self.client, self.limits, self.emit = client, limits, emit
        self.out, self.started = Outcome(), time.monotonic()

    def out_of_time(self) -> bool:
        return self.limits.seconds is not None and time.monotonic() - self.started > self.limits.seconds

    async def ask(self, messages: list[dict], think: int, attempt: int) -> tuple[str, str]:
        """(answer, reasoning)"""
        mode = {"thinking_budget_tokens": think} if think else {"chat_template_kwargs": {"enable_thinking": False}}
        response = await self.client({"messages": messages, "max_tokens": think + self.limits.answer, "temperature": 0.6 if attempt == 1 else 0.8, "seed": attempt, **mode})
        message = reply_message(response)
        self.out.requests += 1
        self.out.tokens += (response.get("usage") or {}).get("completion_tokens") or 0
        return message.get("content") or "", message.get("reasoning_content") or ""

    async def draft(self, messages: list[dict], think: int, attempt: int) -> str | None:
        answer, reasoning = await self.ask(messages, think, attempt)
        text = file_in(answer)
        if text is not None or self.out_of_time():
            return text
        notes = f"{reasoning}\n\n{answer}"[-NOTES_CHARS:]
        last = messages[-1]["content"]
        rescue = [*messages[:-1], {"role": "user", "content": f"{last}\n\n<notes>\n{notes}\n</notes>\n\nThe notes above are your own reasoning so far. The time to reason is over. "
                                   "Decide for the best idea in the notes and write the complete file now, in one code block, without analysis in comments."}]
        text = file_in((await self.ask(rescue, 0, attempt))[0])
        self.out.rescued += text is not None
        return text


async def solve(
    client: ChatClient,
    task: str,
    file: str,
    check: str,
    folder: str | Path = ".",
    *,
    limits: Limits | None = None,
    emit: Callable[[dict], None] | None = None,
    extra_check: str | None = None,
    star_export_path: str | Path | None = None,
    syntax_prefilter: bool = True,
) -> Outcome:
    """Leaves the version that passes. When none passes, a file that existed before is restored and a new file keeps the last version."""
    limits, emit = limits or Limits(), emit or (lambda event: None)
    path = resolve_inside(folder, file, protect=True)
    before = path.read_bytes() if path.exists() else None
    current = f"\n\nThe file has this content now:\n\n<file>\n{before.decode('utf-8', 'replace')}\n</file>" if before else ""
    prompt = f"{task}{current}\n\nYour code block is saved as `{file}`, so it must hold the complete file."
    run = _Run(client, limits, emit)
    out = run.out
    winning_text = ""
    try:
        for attempt in range(1, limits.attempts + 1):
            out.attempts, messages, failure, think = attempt, [{"role": "user", "content": prompt}], None, limits.think
            for _ in range(limits.repairs + 1):
                if run.out_of_time():
                    out.reason = "out of time"
                    return out
                text = await run.draft(messages, think, attempt)
                if text is None:
                    emit({"type": "draft", "attempt": attempt, "file": False})
                    break
                syntax_err: str | None = None
                if syntax_prefilter and path.suffix.lower() == ".py":
                    try:
                        ast.parse(text, filename=file)
                    except SyntaxError as exc:
                        syntax_err = f"SyntaxError in {file} line {exc.lineno}: {exc.msg}"
                if syntax_err is not None:
                    passed, output, failed_cmd = False, syntax_err, "ast.parse"
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text, "utf-8", newline="\n")
                    passed, output = await asyncio.to_thread(run_check, check, folder)
                    failed_cmd = check
                    if passed and extra_check:
                        passed, output = await asyncio.to_thread(run_check, extra_check, folder)
                        failed_cmd = extra_check
                out.passed = passed
                out.checks.append(out.passed)
                trimmed = _tail_lines(output)
                emit({"type": "check", "attempt": attempt, "passed": out.passed, "output": trimmed})
                if out.passed:
                    winning_text = text
                    out.reason = "the check passes"
                    if star_export_path is not None:
                        _append_star_trace(Path(star_export_path), {
                            "at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                            "task": task,
                            "file": file,
                            "attempts": out.attempts,
                            "requests": out.requests,
                            "tokens": out.tokens,
                            "checks": out.checks,
                            "verified": True,
                            "code": winning_text,
                        })
                    return out
                if without_times(output) == failure:       # the repair changed nothing that the check can see
                    break
                failure, think = without_times(output), limits.think // 2
                messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": f"```\n{text}```"},
                            {"role": "user", "content": f"The check `{failed_cmd}` fails:\n\n<output>\n{trimmed}\n</output>\n\nWait, trace the failing input step by step before rewriting. "
                                                        "Then write the complete corrected file in one code block."}]
        out.reason = "the check still fails"
        return out
    except ChatError as exc:
        out.reason = f"model error: {exc}"
        return out
    finally:
        out.seconds = round(time.monotonic() - run.started, 1)
        if before is not None and not out.passed:
            path.write_bytes(before)


def register(subparsers) -> None:
    parser = subparsers.add_parser("solve", help="write one file until a check passes")
    parser.add_argument("task")
    parser.add_argument("--file", required=True, help="the file to write, relative to --folder")
    parser.add_argument("--check", required=True, metavar="COMMAND", help='runs the new code with your rights, for example "python -m pytest -q"')
    parser.add_argument("--extra-check", default=None, metavar="COMMAND", help="optional stress/edge check that must also pass")
    parser.add_argument("--star-export", default=None, metavar="PATH", help="append verified passing traces as JSONL")
    parser.add_argument("--folder", default=".")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--attempts", type=int, default=Limits.attempts)
    parser.add_argument("--think", type=int, default=Limits.think, metavar="TOKENS")

    def _run(args) -> int:
        url = args.base_url or find_local_server() or ENGINE_URL
        out = asyncio.run(solve(
            HttpChatClient(url),
            args.task,
            args.file,
            args.check,
            args.folder,
            limits=Limits(think=args.think, attempts=args.attempts),
            extra_check=args.extra_check,
            star_export_path=args.star_export,
            emit=lambda event: print(json.dumps(event, ensure_ascii=True), flush=True),
        ))
        print(json.dumps({"type": "result", **asdict(out)}))
        return 0 if out.passed else 1

    parser.set_defaults(func=_run)
