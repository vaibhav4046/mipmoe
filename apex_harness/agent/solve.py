"""Write one file until a check passes. The model only reasons and writes; Apex saves the file, runs the check and reports.

Small models lose their way when they must also drive tools. Here each request asks for one complete file. Three things raise the score:

  * a reply that ran out of tokens while reasoning is not lost: its notes go into a second request that asks for the code at once
  * a failed check goes back to the model with the end of its output
  * an attempt that does not get better is dropped, and the next one starts from the task alone with another seed

With ``stress`` a draft that passes the check must also agree with a slow, simple solution on random small inputs. The model writes that solution
and the comparison. They count only when the slow solution passes the check and the comparison finds no difference between it and itself.

The check runs code that the model wrote, with the rights of the user. The check command comes from the caller and never from the model.
"""
from __future__ import annotations

import ast
import asyncio
import datetime
import json
import re
import sys
import tempfile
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
SLOW_TASK = ("\n\nWrite a second solution that is only used to test a fast one. Use the most direct brute force that follows the task word for word. "
             "It must be right for small inputs and it may be very slow. It has the same interface as the real solution.")
COMPARE_TASK = ("\n\nTwo files in the current folder solve this task with the same interface: `{file}` (fast, perhaps wrong) and `{slow}` (slow, right for small inputs). "
                "Do not solve the task. Write `compare.py`, a script that makes 150 different random valid inputs, all very small, with a fixed seed, and the smallest edge cases first. "
                "It runs both files on each input: with `sys.executable` and `subprocess.run` if they read standard input, or with an import if the task asks for a function or class. "
                "At the first difference or crash it prints the input, the result of `{file}` and the result of `{slow}`, and exits with code 1. Without a difference it exits with code 0.")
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
    candidates: int = 1         # first drafts asked at once (a swarm): the first that passes the check wins
    stress: bool = False        # compare a draft that passes with a slow solution on random inputs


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
    stress: str = ""            # "agrees", "disagrees" or "none" (no comparison that can be trusted)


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

    async def ask(self, messages: list[dict], think: int, attempt: int, seed: int | None = None) -> tuple[str, str]:
        """(answer, reasoning)"""
        mode = {"thinking_budget_tokens": think} if think else {"chat_template_kwargs": {"enable_thinking": False}}
        response = await self.client({"messages": messages, "max_tokens": think + self.limits.answer, "temperature": 0.6 if attempt == 1 else 0.8, "seed": attempt if seed is None else seed, **mode})
        message = reply_message(response)
        self.out.requests += 1
        self.out.tokens += (response.get("usage") or {}).get("completion_tokens") or 0
        return message.get("content") or "", message.get("reasoning_content") or ""

    async def draft(self, messages: list[dict], think: int, attempt: int, seed: int | None = None) -> str | None:
        answer, reasoning = await self.ask(messages, think, attempt, seed)
        text = file_in(answer)
        if text is not None or self.out_of_time():
            return text
        notes = f"{reasoning}\n\n{answer}"[-NOTES_CHARS:]
        last = messages[-1]["content"]
        rescue = [*messages[:-1], {"role": "user", "content": f"{last}\n\n<notes>\n{notes}\n</notes>\n\nThe notes above are your own reasoning so far. The time to reason is over. "
                                   "Decide for the best idea in the notes and write the complete file now, in one code block, without analysis in comments."}]
        text = file_in((await self.ask(rescue, 0, attempt, seed))[0])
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
    kept: str | None = None                 # the first draft that passed the check but not the comparison
    oracle: tuple[str, str] | None = None   # (slow solution, comparison)
    slow_name = f"slow_{path.name}"

    def compare(text: str, slow: str, script: str) -> tuple[bool, str]:
        with tempfile.TemporaryDirectory(prefix="apex_stress_", ignore_cleanup_errors=True) as tmp:
            for name, content in ((path.name, text), (slow_name, slow), ("compare.py", script)):
                (Path(tmp) / name).write_text(content, "utf-8", newline="\n")
            return run_check(f'"{sys.executable}" compare.py', tmp)

    async def make_oracle() -> tuple[str, str] | None:
        for seed in (901, 902):
            if run.out_of_time():
                return None
            slow = await run.draft([{"role": "user", "content": prompt + SLOW_TASK}], limits.think // 2, 1, seed)
            if slow is None:
                continue
            path.write_text(slow, "utf-8", newline="\n")
            if not (await asyncio.to_thread(run_check, check, folder))[0]:
                continue
            script = await run.draft([{"role": "user", "content": task + COMPARE_TASK.format(file=path.name, slow=slow_name)}], limits.think // 4, 1, seed)
            if script is not None and (await asyncio.to_thread(compare, slow, slow, script))[0]:
                return slow, script
        return None

    async def stress(text: str) -> tuple[bool, str]:
        nonlocal oracle, kept
        if not out.stress:
            oracle = await make_oracle()
            path.write_text(text, "utf-8", newline="\n")
        if oracle is None:
            out.stress = "none"
            return True, ""
        agrees, output = await asyncio.to_thread(compare, text, *oracle)
        out.stress = "agrees" if agrees else "disagrees"
        if not agrees and kept is None:
            kept = text
        return agrees, output

    async def judge(text: str) -> tuple[bool, str, str]:
        """(passed, output, the command that failed) for one draft, which is left in the file."""
        if syntax_prefilter and path.suffix.lower() == ".py":
            try:
                ast.parse(text, filename=file)
            except SyntaxError as exc:
                return False, f"SyntaxError in {file} line {exc.lineno}: {exc.msg}", "ast.parse"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8", newline="\n")
        passed, output = await asyncio.to_thread(run_check, check, folder)
        if passed and extra_check:
            passed, output = await asyncio.to_thread(run_check, extra_check, folder)
            if not passed:
                return passed, output, extra_check
        if passed and limits.stress:
            agrees, difference = await stress(text)
            if not agrees:
                return False, difference, f"compare.py, random small inputs, {path.name} against a slow solution that is right"
        return passed, output, check

    async def swarm(messages: list[dict], think: int, attempt: int) -> str | None:
        """Several drafts at once. The first that passes is returned; without one, the first draft goes on to repair."""
        drafts = await asyncio.gather(*(run.draft(messages, think, attempt, attempt * 100 + i) for i in range(limits.candidates)))
        found = [d for d in drafts if d is not None]
        for text in found[1:]:          # the first is checked by the caller, last, so its output feeds the repair
            if (await judge(text))[0]:
                return text
            out.checks.append(False)
        return found[0] if found else None

    try:
        for attempt in range(1, limits.attempts + 1):
            out.attempts, messages, failure, think = attempt, [{"role": "user", "content": prompt}], None, limits.think
            for _ in range(limits.repairs + 1):
                if run.out_of_time():
                    out.reason = "out of time"
                    return out
                wide = limits.candidates > 1 and len(messages) == 1
                text = await (swarm if wide else run.draft)(messages, think, attempt)
                if text is None:
                    emit({"type": "draft", "attempt": attempt, "file": False})
                    break
                passed, output, failed_cmd = await judge(text)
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
        if not out.passed and kept is not None:
            path.write_text(kept, "utf-8", newline="\n")
            out.passed, out.stress, out.reason = True, "disagrees", f"the check passes, random inputs disagree ({out.reason})"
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
    parser.add_argument("--candidates", type=int, default=1, help="first drafts asked at once (a swarm); the server needs that many slots")
    parser.add_argument("--stress", action="store_true", help="also compare with a slow solution on random inputs; runs a test script that the model writes")
    parser.add_argument("--think", type=int, default=Limits.think, metavar="TOKENS")

    def _run(args) -> int:
        url = args.base_url or find_local_server() or ENGINE_URL
        out = asyncio.run(solve(
            HttpChatClient(url),
            args.task,
            args.file,
            args.check,
            args.folder,
            limits=Limits(think=args.think, attempts=args.attempts, candidates=args.candidates, stress=args.stress),
            extra_check=args.extra_check,
            star_export_path=args.star_export,
            emit=lambda event: print(json.dumps(event, ensure_ascii=True), flush=True),
        ))
        print(json.dumps({"type": "result", **asdict(out)}))
        return 0 if out.passed else 1

    parser.set_defaults(func=_run)
