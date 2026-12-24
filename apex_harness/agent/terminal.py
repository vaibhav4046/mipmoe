"""The interactive terminal: streams the model's words, shows each tool call on one line, and asks for approval."""
from __future__ import annotations

import json
import os
import re
import sys
from typing import TextIO

from .permissions import ApprovalRequest

SHOWN_LINES = 20
DIM, RED, GREEN, YELLOW, RESET = "\033[2m", "\033[31m", "\033[32m", "\033[33m", "\033[0m"


# Control characters, text direction marks and invisible characters: with them a text can hide or repaint what is on screen.
_HIDDEN = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\xad\u061c\u200b\u200e\u200f\u2028-\u202e\u2060-\u206f\ufeff\u200c\u200d\ufe0f\u3164\u180e\U000e0000-\U000e007f]")


def printable(text: str) -> str:
    """Text with hidden characters written as escapes, for example ``\\x1b``. Tabs and newlines stay."""
    return _HIDDEN.sub(lambda m: m.group().encode("unicode_escape").decode("ascii"), text)


def _lines(text: object) -> list[str]:
    return str(text).replace("\r\n", "\n").removesuffix("\n").split("\n")


def describe_call(tool: str, args: object) -> str:
    """`read_file src/a.py`: the tool and the one argument that identifies the call."""
    if not isinstance(args, dict):
        return tool
    main = next((args[k] for k in ("command", "path", "pattern", "name", "prompt") if args.get(k)), "")
    return f"{tool} {str(main).splitlines()[0][:120]}" if main else tool


def change_lines(tool: str, args: dict) -> list[str]:
    """What an approval would do, one line each: +/- for edits, the whole command for a shell call."""
    if tool == "edit_file" and {"old", "new"} <= args.keys():
        return [str(args.get("path", "")), *(f"- {x}" for x in _lines(args["old"])), *(f"+ {x}" for x in _lines(args["new"]))]
    if tool == "write_file" and "content" in args:
        lines = _lines(args["content"])
        rest = [f"... {len(lines) - SHOWN_LINES} more lines"] if len(lines) > SHOWN_LINES else []
        return [f"{args.get('path', '')} ({len(lines)} lines)", *(f"+ {x}" for x in lines[:SHOWN_LINES]), *rest]
    if tool == "bash":
        return [f"$ {x}" for x in _lines(args.get("command", ""))]
    return json.dumps(args, ensure_ascii=False, indent=1).split("\n")


class Terminal:
    def __init__(self, out: TextIO | None = None) -> None:
        self.read = None        # set when another thread owns the keyboard
        self.out = out or sys.stdout
        self.color = self.out.isatty() and "NO_COLOR" not in os.environ
        self._open_line = self._streamed = False

    def _paint(self, text: str, code: str) -> str:
        return f"{code}{text}{RESET}" if self.color else text

    def close_line(self) -> None:
        if self._open_line:
            self.out.write("\n")
            self._open_line = False

    def line(self, text: str = "", code: str = "") -> None:
        self.close_line()
        text = printable(text)
        print(self._paint(text, code) if code else text, file=self.out, flush=True)

    def stream(self, kind: str, text: str) -> None:
        """Live output of the reply in progress: its text, or the name of a tool whose arguments are being written."""
        if kind == "think":      # long, and not the answer
            return
        if kind == "tool":
            self.line(f"  {text} ...", DIM)
            return
        self.out.write(printable(text))
        self.out.flush()
        self._streamed, self._open_line = True, not text.endswith("\n")

    def show(self, event: dict) -> None:
        kind = event["type"]
        if kind == "assistant":
            if event["text"] and not self._streamed:
                self.line(event["text"])
            self._streamed = False
        elif kind == "tool_result":
            self.line(f"  {describe_call(event['tool'], event.get('arguments'))}", RED if event["is_error"] else GREEN)
            if event["is_error"] or event["tool"] == "bash":
                for text in event["content"].strip().splitlines()[-4:]:
                    self.line(f"    {text[:160]}", DIM)
        elif kind in ("compaction", "outputs_dropped"):
            self.line("  (freed context)", DIM)

    def approve(self, request: ApprovalRequest) -> bool:
        """Anything but an explicit y or yes is a refusal."""
        self.line(f"{request.tool}: {request.reason}".replace("\n", "\\n"), YELLOW)
        for text in change_lines(request.tool, request.arguments):
            text = text.replace("\n", "\\n")        # a path with a newline must not look like two lines
            self.line(f"  {text}", {"-": RED, "+": GREEN}.get(text[:1], "") if text[1:2] == " " else "")
        self.out.write("approve? [y/N] ")
        self.out.flush()
        try:
            return (self.read or input)().strip().lower() in ("y", "yes")
        except EOFError:
            return False
