"""Driver interface, a scriptable fake for tests, and a lazy Playwright backend.

``playwright_available()`` only *detects* the package; nothing is installed or
downloaded. The Playwright driver blocks every request whose origin is not on
the allowlist, so a page cannot pull in or navigate to a disallowed origin.
"""
from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Element:
    ref: str
    role: str
    name: str = ""
    text: str = ""
    input_type: str = ""
    autocomplete: str = ""
    in_payment_form: bool = False

    def to_dict(self) -> dict:
        return {"ref": self.ref, "role": self.role, "name": self.name, "input_type": self.input_type}


class BrowserDriver(ABC):
    @abstractmethod
    def goto(self, url: str) -> None: ...
    @abstractmethod
    def url(self) -> str: ...
    @abstractmethod
    def title(self) -> str: ...
    @abstractmethod
    def text(self) -> str: ...
    @abstractmethod
    def elements(self) -> list[Element]: ...
    @abstractmethod
    def click(self, ref: str) -> None: ...
    @abstractmethod
    def type_text(self, ref: str, text: str) -> None: ...
    @abstractmethod
    def screenshot(self) -> bytes: ...
    @abstractmethod
    def tabs(self) -> list[dict]: ...
    @abstractmethod
    def new_tab(self, url: str | None = None) -> str: ...
    @abstractmethod
    def select_tab(self, tab_id: str) -> None: ...
    @abstractmethod
    def close_tab(self, tab_id: str) -> None: ...
    @abstractmethod
    def download(self, url: str, dest: Path) -> Path: ...
    @abstractmethod
    def close(self) -> None: ...


@dataclass
class FakePage:
    url: str
    title: str = ""
    text: str = ""
    elements: tuple[Element, ...] = ()
    redirect_to: str | None = None  # simulates a server-side redirect after goto


@dataclass
class FakeDriver(BrowserDriver):
    """In-memory driver. ``calls`` records every side-effecting call for assertions."""

    pages: dict[str, FakePage] = field(default_factory=dict)
    calls: list[tuple] = field(default_factory=list)
    _tabs: list[dict] = field(default_factory=lambda: [{"id": "t1", "url": "about:blank"}])
    _active: str = "t1"
    _next: int = 2

    def _tab(self) -> dict:
        return next(t for t in self._tabs if t["id"] == self._active)

    def _page(self) -> FakePage:
        return self.pages.get(self._tab()["url"]) or FakePage(self._tab()["url"], "", "")

    def goto(self, url: str) -> None:
        self.calls.append(("goto", url))
        page = self.pages.get(url)
        self._tab()["url"] = page.redirect_to if page and page.redirect_to else url

    def url(self) -> str:
        return self._tab()["url"]

    def title(self) -> str:
        return self._page().title

    def text(self) -> str:
        return self._page().text

    def elements(self) -> list[Element]:
        return list(self._page().elements)

    def click(self, ref: str) -> None:
        self.calls.append(("click", ref))

    def type_text(self, ref: str, text: str) -> None:
        self.calls.append(("type", ref, text))

    def screenshot(self) -> bytes:
        self.calls.append(("screenshot",))
        return b"\x89PNG\r\n\x1a\nfake"

    def tabs(self) -> list[dict]:
        return [{**t, "active": t["id"] == self._active} for t in self._tabs]

    def new_tab(self, url: str | None = None) -> str:
        tab_id = f"t{self._next}"
        self._next += 1
        self._tabs.append({"id": tab_id, "url": "about:blank"})
        self._active = tab_id
        if url:
            self.goto(url)
        return tab_id

    def select_tab(self, tab_id: str) -> None:
        if tab_id not in {t["id"] for t in self._tabs}:
            raise KeyError(f"no tab {tab_id}")
        self._active = tab_id

    def close_tab(self, tab_id: str) -> None:
        self._tabs = [t for t in self._tabs if t["id"] != tab_id] or [{"id": "t1", "url": "about:blank"}]
        if self._active not in {t["id"] for t in self._tabs}:
            self._active = self._tabs[0]["id"]

    def download(self, url: str, dest: Path) -> Path:
        self.calls.append(("download", url))
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / "download.bin"
        path.write_bytes(b"fake")
        return path

    def close(self) -> None:
        self.calls.append(("close",))


def playwright_available() -> bool:
    return importlib.util.find_spec("playwright") is not None


_COLLECT_JS = """() => {
  const sel = 'a,button,input,select,textarea,summary,[role=button],[role=link],[role=textbox],h1,h2,h3';
  const pay = /card|cc-?(num|number|csc|exp)|cvv|cvc|security.?code|iban|routing/i;
  let n = 0;
  return [...document.querySelectorAll(sel)].slice(0, 400).map(el => {
    if (!el.dataset.mmRef) el.dataset.mmRef = 'e' + (++n) + Math.random().toString(36).slice(2, 6);
    const form = el.closest('form');
    const inPay = !!form && [...form.querySelectorAll('input')].some(i =>
      (i.autocomplete || '').startsWith('cc-') || pay.test(i.name + ' ' + i.id + ' ' + (i.autocomplete || '')));
    const role = el.getAttribute('role') || ({A:'link', BUTTON:'button', INPUT:(['submit','button'].includes(el.type)?'button':'textbox'),
      SELECT:'combobox', TEXTAREA:'textbox'}[el.tagName] || el.tagName.toLowerCase());
    return {ref: el.dataset.mmRef, role, name: (el.getAttribute('aria-label') || el.innerText || el.value || el.placeholder || el.name || '').trim().slice(0, 120),
      input_type: el.type || '', autocomplete: el.autocomplete || '', in_payment_form: inPay,
      text: (el.innerText || '').trim().slice(0, 200)};
  });
}"""


class PlaywrightDriver(BrowserDriver):
    """Headless Chromium via Playwright (sync API). Downloads are disabled in the context."""

    def __init__(self, allow: Callable[[str], bool], headless: bool = True) -> None:
        from playwright.sync_api import sync_playwright  # raises ImportError if absent; never installed here

        self._pw = sync_playwright().start()
        try:
            self._browser = self._pw.chromium.launch(headless=headless)
        except Exception:      # no browser installed: a driver left running keeps an event loop open in this thread
            self._pw.stop()
            raise
        self._context = self._browser.new_context(accept_downloads=False)
        self._allow = allow
        self._context.route("**/*", self._route)
        self._pages = {"t1": self._context.new_page()}
        self._active = "t1"
        self._next = 2

    def _route(self, route) -> None:
        url = route.request.url
        scheme = urlsplit(url).scheme
        if scheme in {"data", "blob", "about"} or self._allow(url):
            route.continue_()
        else:
            route.abort()

    @property
    def _page(self):
        return self._pages[self._active]

    def goto(self, url: str) -> None:
        self._page.goto(url, wait_until="domcontentloaded", timeout=15000)

    def url(self) -> str:
        return self._page.url

    def title(self) -> str:
        return self._page.title()

    def text(self) -> str:
        return self._page.inner_text("body")

    def elements(self) -> list[Element]:
        return [Element(**{k: v for k, v in item.items()}) for item in self._page.evaluate(_COLLECT_JS)]

    def click(self, ref: str) -> None:
        self._page.click(f'[data-mm-ref="{ref}"]', timeout=5000)

    def type_text(self, ref: str, text: str) -> None:
        self._page.fill(f'[data-mm-ref="{ref}"]', text, timeout=5000)

    def screenshot(self) -> bytes:
        return self._page.screenshot()

    def tabs(self) -> list[dict]:
        return [{"id": i, "url": p.url, "title": p.title(), "active": i == self._active} for i, p in self._pages.items()]

    def new_tab(self, url: str | None = None) -> str:
        tab_id = f"t{self._next}"
        self._next += 1
        self._pages[tab_id] = self._context.new_page()
        self._active = tab_id
        if url:
            self.goto(url)
        return tab_id

    def select_tab(self, tab_id: str) -> None:
        if tab_id not in self._pages:
            raise KeyError(f"no tab {tab_id}")
        self._active = tab_id

    def close_tab(self, tab_id: str) -> None:
        page = self._pages.pop(tab_id)
        page.close()
        if not self._pages:
            self._pages["t1"] = self._context.new_page()
        if self._active not in self._pages:
            self._active = next(iter(self._pages))

    def download(self, url: str, dest: Path) -> Path:
        response = self._context.request.get(url, timeout=15000)
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / (Path(urlsplit(url).path).name or "download.bin")
        path.write_bytes(response.body())
        return path

    def close(self) -> None:
        self._context.close()
        self._browser.close()
        self._pw.stop()


__all__ = ["BrowserDriver", "Element", "FakeDriver", "FakePage", "PlaywrightDriver", "playwright_available"]
