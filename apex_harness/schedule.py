"""Tasks that send a prompt to the agent at a time, while Apex runs.

Times are the local time of the computer, without a time zone. So 09:00 stays 09:00 when the clocks change, a time
that the clocks jump over runs right after the jump, and a time that comes twice runs once. A task that was missed
runs once at the next start: after a run, ``next`` is the first time after now, not after the missed time.
"""
from __future__ import annotations

import secrets
import threading
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from pathlib import Path

from . import sealed

EVERY = ("once", "daily", "weekdays", "weekly")
DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
MAX_TASKS, MAX_PROMPT = 50, 8000


def _text(moment: datetime) -> str:
    return moment.isoformat(timespec="minutes")


def next_run(every: str, at: str, day: str, after: datetime) -> datetime:
    """The first time after ``after``. ``day`` is a name from DAYS for weekly, and a date or "" for once."""
    hour, minute = at.split(":")
    clock = time(int(hour), int(minute))
    if every == "once" and day:
        return datetime.combine(date.fromisoformat(day), clock)
    for ahead in range(8):
        moment = datetime.combine(after.date() + timedelta(days=ahead), clock)
        if moment > after and not (every == "weekdays" and moment.weekday() > 4) and not (every == "weekly" and DAYS[moment.weekday()] != day):
            return moment
    raise ValueError("no such day")


class Schedule:
    """The tasks in one sealed file. Each call reads it again, so a file that cannot be opened is never written over."""

    def __init__(self, path: Callable[[], Path], clock: Callable[[], datetime] = datetime.now) -> None:
        self._path, self._clock, self._lock = path, clock, threading.Lock()

    def _load(self) -> list[dict]:
        try:
            return sealed.load(self._path())
        except FileNotFoundError:
            return []

    def tasks(self, folder: str) -> list[dict]:
        with self._lock:
            return [t for t in self._load() if t["folder"] == folder]

    def add(self, folder: str, title: str, prompt: str, every: str, at: str, day: str = "") -> dict:
        """ValueError has a text for the person."""
        title, prompt, day = " ".join(title.split())[:80], prompt.strip(), day.strip().lower()
        if not prompt or len(prompt) > MAX_PROMPT:
            raise ValueError(f"Write what the agent must do, in at most {MAX_PROMPT} characters.")
        if every not in EVERY:
            raise ValueError("Choose once, daily, weekdays or weekly.")
        if every == "weekly" and day not in DAYS:
            raise ValueError("Choose a day: mon, tue, wed, thu, fri, sat or sun.")
        day = day if every in ("once", "weekly") else ""
        now = self._clock()
        try:
            if len(at) != 5 or at[2] != ":":
                raise ValueError
            first = next_run(every, at, day, now)
        except ValueError:
            raise ValueError("Write the time as HH:MM, for example 09:30, and a date as YYYY-MM-DD.") from None
        if first <= now:
            raise ValueError("That time has passed. Choose a later one.")
        task = {"id": secrets.token_hex(6), "folder": folder, "title": title or " ".join(prompt.split())[:80], "prompt": prompt,
                "every": every, "at": at, "day": day, "next": _text(first), "last": "", "paused": False, "wanted": False}
        with self._lock:
            tasks = self._load()
            if len(tasks) >= MAX_TASKS:
                raise ValueError(f"There are {MAX_TASKS} tasks already. Delete one first.")
            sealed.store(self._path(), [*tasks, task])
        return task

    def change(self, folder: str, ident: str, action: str) -> bool:
        """pause, resume, delete or run (as soon as no other run is active). False when there is no such task."""
        with self._lock:
            tasks = self._load()
            task = next((t for t in tasks if t["id"] == ident and t["folder"] == folder), None)
            if task is None:
                return False
            if action == "delete":
                tasks.remove(task)
            elif action == "run":
                task["wanted"] = True
            elif action == "pause":
                task.update(paused=True, wanted=False)
            else:      # resume: the times that passed during the pause are not missed runs
                if task["paused"] and task["every"] != "once":
                    task["next"] = _text(next_run(task["every"], task["at"], task["day"], self._clock()))
                task["paused"] = False
            sealed.store(self._path(), tasks)
            return True

    def tick(self, folder: str, start: Callable[[dict], bool]) -> bool:
        """Start at most one task that is due. ``start`` gives False while another run is active: the task then waits."""
        with self._lock:
            now = self._clock()
            tasks = self._load()
            for task in tasks:
                timed = bool(task["next"]) and not task["paused"] and task["next"] <= _text(now)
                if task["folder"] != folder or not (timed or task["wanted"]):
                    continue
                before = dict(task)
                task.update(last=_text(now), wanted=False)
                if timed:
                    task["next"] = "" if task["every"] == "once" else _text(next_run(task["every"], task["at"], task["day"], now))
                sealed.store(self._path(), tasks)      # first: a task that cannot be marked must not run again and again
                started = False
                try:
                    started = start(before)
                finally:
                    if not started:      # busy, or it did not start at all: the task stays due
                        task.update(before)
                        sealed.store(self._path(), tasks)
                if started:
                    return True
                break
            return False
