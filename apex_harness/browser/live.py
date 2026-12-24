"""The browser of the app: one ``BrowserTool`` in a thread of its own, with a picture of the page for the person.

The pictures are small JPEGs, in memory only, one at a time and at most two each second. They are made only while the
page changes after a step and while somebody looks. While the person acts in the window (``take``), there is no picture
and the agent waits: a password that a person types is seen by nobody else.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as StillWaiting        # not the built-in class before Python 3.11
from urllib.parse import urlsplit

from .tool import BrowserTool

PICTURE_S = 0.5
PICTURES = 40               # after one step; a picture without a change counts ten times
LOOKED_S = 4.0              # the page asked for the state this short time ago, so somebody looks
IDLE_S = 600.0              # an unused browser closes: it needs memory that the model can use
PERSON_WAIT_S = 1800.0
TURN_MS = 100
STEPS = {"navigate": "Opens a page", "read": "Reads the page", "snapshot": "Looks at the buttons and links", "find": "Looks for a button or link",
         "click": "Presses a button or link", "type_text": "Types in a field", "tabs": "Changes the tab", "download": "Asks to save a file",
         "search": "Searches the web"}
log = logging.getLogger(__name__)


class LiveBrowser:
    def __init__(self, approve: Callable[[str], bool], make: Callable[[], BrowserTool] | None = None) -> None:
        self._approve = approve
        self._make = make or (lambda: BrowserTool(open_web=True, downloads_enabled=True))
        self._jobs: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._start = threading.Lock()
        self._closing = self._wanted = False
        self._looked = self._shot = self._used = 0.0
        self._left = 0
        self.open = self.person = self.busy = False
        self.doing = self.address = self.title = self.note = ""
        self.picture, self.number = b"", 0

    # -- for the agent, in its thread ------------------------------------------------

    def run(self, step: str, *args, cancelled: Callable[[], bool] = lambda: False, **kwargs) -> dict:
        """One step of ``BrowserTool``. It waits while the person acts in the window."""
        done: Future = Future()
        with self._start:
            if self._closing:
                raise RuntimeError("the browser is closed")
            self._jobs.put((done, step, args, kwargs))
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, name="browser", daemon=True)
                self._thread.start()
        end = time.monotonic() + PERSON_WAIT_S
        while not done.done():
            if (cancelled() or time.monotonic() > end) and done.cancel():
                raise RuntimeError("stopped before this step")
            if not self._thread.is_alive() and not done.done():
                raise RuntimeError("the browser is closed")
            try:
                done.exception(timeout=0.2)
            except StillWaiting:
                continue
        return done.result()

    # -- for the page ------------------------------------------------------------------

    def state(self, after: int = -1) -> dict:
        self._looked = time.monotonic()
        number, picture = self.number, self.picture
        return {"open": self.open, "person": self._wanted, "busy": self.busy, "doing": self.doing, "address": self.address, "title": self.title,
                "note": self.note, "number": number, "picture": picture if number != after else b""}

    def take(self) -> bool:
        """The person wants to act in the window. False when no page is open."""
        if self.open:
            self.note, self._wanted = "", True
            self.picture, self.number = b"", self.number + 1
        return self.open

    def give_back(self) -> None:
        self._wanted = False

    def close(self, wait: float = 0.0) -> None:
        with self._start:
            self._closing, self._wanted = True, False
        if self._thread and wait:
            self._thread.join(wait)

    # -- the thread of the browser: Playwright objects are used only here -----------------

    def _work(self) -> None:
        tool = self._make()
        tool.approver = lambda why, details: self._ask(tool, f"{why} {json.dumps(details, ensure_ascii=False)}")
        try:
            while not self._closing:
                if self._wanted != self.person:
                    self._hand_over(tool)
                job = None if self.person else self._next(wait=not self.open)
                if job:
                    self._step(tool, *job)
                self._turn(tool)
        finally:
            self.open = self.person = self.busy = False
            self.picture = b""
            self._shut(tool)
            while job := self._next(wait=False):
                job[0].cancel()

    def _next(self, wait: bool) -> tuple | None:
        try:
            return self._jobs.get(timeout=0.2) if wait else self._jobs.get_nowait()
        except queue.Empty:
            return None

    def _step(self, tool: BrowserTool, done: Future, step: str, args: tuple, kwargs: dict) -> None:
        if not done.set_running_or_notify_cancel():
            return
        self.busy, self.doing, self.note = True, STEPS.get(step, step), ""
        host = urlsplit(args[0]).hostname if step == "navigate" and args else ""
        self.doing += f" on {host}" if host else ""
        try:
            done.set_result(getattr(tool, step)(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001 - the agent's thread must get it, and this thread must go on
            done.set_exception(exc)
        self.busy, self._left, self._used = False, PICTURES, time.monotonic()
        self.open = tool.is_open
        if self.open:
            self.address = tool.driver.url()

    def _ask(self, tool: BrowserTool, question: str) -> bool:
        self._snap(tool)        # the person decides about the page as it is now
        return self._approve(question)

    def _hand_over(self, tool: BrowserTool) -> None:
        self.person = self._wanted
        self._left, self._used = PICTURES, time.monotonic()
        if not self.person or not self.open:
            return
        self.doing = "You act in the browser window"
        try:
            tool.driver.show()
        except Exception as exc:  # noqa: BLE001 - the page says why
            self.note = f"The window did not open. ({str(exc).splitlines()[0][:200]})"
            self._wanted = False

    def _turn(self, tool: BrowserTool) -> None:
        if not self.open:
            return
        idle = not self.person and time.monotonic() - self._used > IDLE_S
        try:
            if idle or not tool.driver.alive():
                raise ConnectionError
            tool.driver.idle(TURN_MS)
            self.address = tool.driver.url()
            now = time.monotonic()
            if not self.person and self._left > 0 and now - self._looked < LOOKED_S and now - self._shot >= PICTURE_S:
                self._snap(tool)
        except Exception:  # noqa: BLE001 - the person closed the window, or the browser ended
            self.note = "The browser closed." if not idle else "The browser closed, because nothing used it."
            self.open = self._wanted = self.person = False
            self.picture, self.number = b"", self.number + 1
            self._shut(tool)

    @staticmethod
    def _shut(tool: BrowserTool) -> None:
        try:
            tool.close()
        except Exception:  # noqa: BLE001 - it ended by itself already
            log.debug("the browser was closed already", exc_info=True)

    def _snap(self, tool: BrowserTool) -> None:
        if self.person:
            return
        self._shot = time.monotonic()
        try:
            picture = tool.driver.picture()
        except Exception:  # noqa: BLE001 - the page moves now; the next picture shows it
            self._left -= 1
            return
        self.title = tool.driver.title()[:200]
        same = picture == self.picture
        self._left -= 10 if same else 1
        if not same and not self._wanted:
            self.picture, self.number = picture, self.number + 1
