"""Driver interface, a scriptable fake for tests, and a lazy Playwright backend.

``playwright_available()`` only *detects* the package; nothing is installed or
downloaded. The Playwright driver blocks every request whose origin is not on
the allowlist, so a page cannot pull in or navigate to a disallowed origin.
Chromium does not report the later hops of a redirect, so the driver follows
redirects itself and checks each address.
"""
from __future__ import annotations

import importlib.util
import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlsplit

from .. import offline
from .proxy import CheckedProxy
from .safety import WEBRTC_BLOCK_ARGS, WEBRTC_DISABLE_JS, SafetyRefusal, is_loopback

INSTALL_HINT = "run: pip install -e .[browser]   and then, without Edge or Chrome: playwright install chromium"
CHANNELS = ("msedge", "chrome", None)       # a browser that is here already, then Playwright's own Chromium
MAX_TABS = 8
VIEW = {"width": 1100, "height": 720}
PROBLEM = "x-apex-problem"
MAX_REDIRECTS = 10
PAGE_TIMEOUT_MS = 15000


@dataclass(frozen=True)
class Element:
    ref: str
    role: str
    name: str = ""
    text: str = ""
    input_type: str = ""
    autocomplete: str = ""
    in_payment_form: bool = False
    href: str = ""
    submits: bool = False       # a click sends the form this control belongs to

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
    def picture(self) -> bytes:
        """A small JPEG of the visible part, for the live view."""
    @abstractmethod
    def idle(self, ms: int) -> None:
        """Let the page run for a moment."""
    @abstractmethod
    def show(self) -> None:
        """Go on in a window that a person can see and use."""
    @abstractmethod
    def alive(self) -> bool:
        """False after the person closed the window."""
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
    click_to: dict[str, str] = field(default_factory=dict)  # ref -> address a click navigates to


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
        self._tab()["url"] = self._page().click_to.get(ref, self._tab()["url"])

    def type_text(self, ref: str, text: str) -> None:
        self.calls.append(("type", ref, text))

    def screenshot(self) -> bytes:
        self.calls.append(("screenshot",))
        return b"\x89PNG\r\n\x1a\nfake"

    def picture(self) -> bytes:
        return b"\xff\xd8" + self.url().encode()

    def idle(self, ms: int) -> None:
        time.sleep(ms / 1000)

    def show(self) -> None:
        self.calls.append(("show",))

    def alive(self) -> bool:
        return True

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


# A Playwright selector engine that runs in an isolated world: it shares the page's elements but not its scripts, so a
# page can neither set a ref nor fake a description by changing innerText or querySelectorAll for everybody.
#   mm=all      a loose element whose text is the JSON list of the page's controls
#   mm=<ref>    that element, only while it is still what the last list said
_ENGINE_JS = """(() => {
  const sel = 'a,button,input,select,textarea,summary,[role=button],[role=link],[role=textbox],h1,h2,h3';
  const pay = /card|cc-?(num|number|csc|exp)|cvv|cvc|security.?code|iban|routing/i;
  const isButton = e => e.tagName === 'BUTTON' || (e.tagName === 'INPUT' && ['submit', 'button', 'image', 'reset'].includes(e.type));
  const refs = new WeakMap();
  let known = new Map(), n = 0;
  const describe = el => {
    // the control a click really presses: a heading inside a button presses the button, a link can hold a button
    const ctl = el.closest('button,a,input,select,textarea,summary,[role=button],[role=link]') || el.closest('label')?.control || el;
    const pressed = [ctl, ...ctl.querySelectorAll('button,input')];
    const words = [el.innerText, ...pressed.flatMap(e => [e.innerText, isButton(e) ? e.value : '', e.title, e.alt, e.getAttribute('aria-label')])];
    const forms = new Set([el.closest('form'), ...pressed.map(e => e.form)].filter(Boolean));
    const inPay = [...forms].some(form => [...form.elements].some(i =>
      (i.autocomplete || '').startsWith('cc-') || pay.test(i.name + ' ' + i.id + ' ' + (i.autocomplete || ''))));
    // what a person typed into a secret field stays between the person and the page
    const hidden = inPay || el.type === 'password' || /password|one-time-code/.test(el.autocomplete || '');
    const role = el.getAttribute('role') || ({A:'link', BUTTON:'button', INPUT:(['submit','button'].includes(el.type)?'button':'textbox'),
      SELECT:'combobox', TEXTAREA:'textbox'}[el.tagName] || el.tagName.toLowerCase());
    return {ref: refs.get(el), role, name: (el.getAttribute('aria-label') || el.innerText || (hidden && !isButton(el) ? '' : el.value) || el.placeholder || el.name || '').trim().slice(0, 120),
      input_type: el.type || '', autocomplete: el.autocomplete || '', in_payment_form: inPay,
      href: ctl.href && typeof ctl.href === 'string' ? ctl.href : '',
      submits: pressed.some(e => isButton(e) && ['submit', 'image'].includes(e.type) && !!e.form),
      text: [...new Set(words.filter(Boolean).map(w => String(w).trim()))].join(' ').slice(0, 500)};
  };
  const find = query => {
    if (query !== 'all') {
      const [el, before] = known.get(query) || [];
      return el && el.isConnected && JSON.stringify(describe(el)) === before ? [el] : [];
    }
    known = new Map();
    const list = [...document.querySelectorAll(sel)].slice(0, 400).map(el => {
      if (!refs.has(el)) refs.set(el, 'e' + (++n) + Math.random().toString(36).slice(2, 6));
      const item = describe(el);
      known.set(item.ref, [el, JSON.stringify(item)]);
      return item;
    });
    const out = document.createElement('div');
    out.textContent = JSON.stringify(list);
    return [out];
  };
  return {query: (_root, q) => find(q)[0] || null, queryAll: (_root, q) => find(q)};
})()"""


NO_SOCKETS = "connect-src http: https: data: blob:"


def _origin(url: str) -> tuple[str, str | None, int | None]:
    parts = urlsplit(url)
    return parts.scheme, parts.hostname, parts.port or {"http": 80, "https": 443}.get(parts.scheme)


def _page_headers(request, headers: dict[str, str]) -> dict[str, str]:
    """The server's headers, plus a policy without WebSockets and no more sharing than the server gave.

    Playwright adds a CORS permission to a cross-origin answer that has none, so such an answer gets one for nobody.
    """
    policy = headers.get("content-security-policy")
    result = {**headers, "content-security-policy": f"{policy}, {NO_SOCKETS}" if policy else NO_SOCKETS}
    if request.headers.get("origin") and "access-control-allow-origin" not in headers and not request.is_navigation_request():
        result["access-control-allow-origin"] = "https://nobody.invalid"
    return result


class PlaywrightDriver(BrowserDriver):
    """Edge, Chrome or Chromium via Playwright (sync API), always with a new empty profile. Downloads are disabled in the context.

    ``open_web``: the browser may open every public site. Its connections then go through ``CheckedProxy``, and a page
    of the internet cannot reach a server on this computer.
    """

    def __init__(self, allow: Callable[[str], bool], headless: bool = True, open_web: bool = False) -> None:
        from playwright.sync_api import sync_playwright  # raises ImportError if absent; never installed here

        if offline.on():
            raise offline.OfflineError("private mode is on (APEX_OFFLINE or setup.json): Apex starts no browser.")
        self._allow, self._headless, self._asked = allow, headless, ""
        self._pw = sync_playwright().start()
        self._proxy = CheckedProxy(allow) if open_web else None
        try:
            self._browser = self._launch()
        except Exception:      # no browser installed: a driver left running keeps an event loop open in this thread
            self._stop()
            raise
        self._pw.selectors.register("mm", script=_ENGINE_JS, content_script=True)
        self._start()

    def _launch(self):
        options = {"headless": self._headless, "args": list(WEBRTC_BLOCK_ARGS)}
        if self._proxy:
            options["proxy"] = {"server": self._proxy.address}
        for channel in CHANNELS:
            try:
                return self._pw.chromium.launch(**options, **({"channel": channel} if channel else {}))
            except Exception as exc:  # noqa: BLE001 - Playwright has one error class for "not installed" and "did not start"
                problem = exc
        raise problem

    def _start(self, state: dict | None = None) -> None:
        # a service worker's requests would not pass through the route below
        self._context = self._browser.new_context(accept_downloads=False, service_workers="block", viewport=VIEW, storage_state=state)
        self._context.add_init_script(WEBRTC_DISABLE_JS)
        self._context.route("**/*", self._route)
        # WebSockets do not pass through the route above. A handler that does not call connect_to_server() keeps them off
        # the network (close() would deadlock in the sync API); NO_SOCKETS makes Chromium refuse them in workers too.
        self._context.route_web_socket(re.compile(""), lambda socket: None)
        self._pages = {"t1": self._context.new_page()}
        self._active = "t1"
        self._next = 2

    def _route(self, route) -> None:
        request, url = route.request, route.request.url
        if urlsplit(url).scheme in {"data", "blob", "about"}:
            return route.continue_()
        if not self._allow(url):
            return self._refuse(route, "blocked by the browser tool")
        if self._proxy and self._from_outside(request, url):
            return self._refuse(route, "a page of the internet asked for a server on this computer")
        if not request.is_navigation_request():
            origin_hdr = request.headers.get("origin")
            if origin_hdr and (origin_hdr.strip().lower() == "null" or not self._allow(origin_hdr)):
                return self._refuse(route, "blocked disallowed origin request")
        if request.resource_type == "eventsource":
            return route.abort()        # an answer without an end cannot be read and checked
        # ponytail: the whole answer is read before the page gets it, so a streamed reply arrives late or times out.
        method, first = request.method, _origin(url)
        for hop in range(MAX_REDIRECTS):
            try:
                if hop == 0:
                    response = route.fetch(max_redirects=0, timeout=PAGE_TIMEOUT_MS)
                else:       # a new request: route.fetch would send the old method and body again
                    headers = {k: v for k, v in request.headers.items() if not k.startswith("content-") and k not in {"host", "cookie"}}
                    response = self._context.request.fetch(url, method=method, headers=headers, max_redirects=0, timeout=PAGE_TIMEOUT_MS)
            except Exception as exc:        # the server is down, or the page is gone
                return self._refuse(route, f"no answer from {url}: {str(exc).splitlines()[0]}")
            target = response.headers.get("location")
            if not (300 <= response.status < 400 and target):
                return route.fulfill(response=response, headers=_page_headers(request, response.headers))
            url = urljoin(url, target)
            if method not in {"GET", "HEAD"}:
                if response.status != 303 and (method != "POST" or response.status not in {301, 302}):
                    return self._refuse(route, f"the server asked to send the form again, to {url}")
                method = "GET"
            if request.is_navigation_request() and urlsplit(url).scheme in {"http", "https"}:
                # Start a new navigation, which comes back here and is checked. It waits until goto() saw this one end.
                link = json.dumps(url).replace("<", "\\u003c")
                return route.fulfill(content_type="text/html", body="<html data-mm-moving><script>addEventListener('DOMContentLoaded', "
                                     f"() => setTimeout(() => location.replace({link})))</script></html>")
            if _origin(url) != first or not self._allow(url):
                break       # the page would get another origin's answer under its own address
        return self._refuse(route, f"blocked redirect to {url}")

    def _from_outside(self, request, url: str) -> bool:
        """Whether a page of the internet asks for a server on this computer. The agent itself may open such a server."""
        if not is_loopback(urlsplit(url).hostname or "") or (request.is_navigation_request() and _origin(url) == self._asked):
            return False
        try:
            pages = [request.frame.page.url]
        except Exception:  # noqa: BLE001 - a new window has no frame yet
            pages = [""]
        if urlsplit(pages[0]).scheme not in {"http", "https"}:      # an empty page can belong to any page that is open
            pages = [page.url for page in self._context.pages]
        return any(p.scheme in {"http", "https"} and not is_loopback(p.hostname or "") for p in map(urlsplit, pages))

    @staticmethod
    def _refuse(route, why: str) -> None:
        """Answer in place of the server. A page keeps the refused address, which ``BrowserTool`` then sees and refuses.

        Aborting a navigation makes Chromium load an error page later, and that load can cancel the next navigation.
        """
        if route.request.is_navigation_request():
            route.fulfill(status=502, content_type="text/plain", headers={PROBLEM: "".join(c for c in why if " " <= c <= "~")}, body=why)
        else:
            route.abort()

    @property
    def _page(self):
        return self._pages[self._active]

    def _adopt(self, select: bool = False) -> None:
        """Keep the list of tabs right: a page can open windows, and a person can close them."""
        self._pages = {i: page for i, page in self._pages.items() if not page.is_closed()}
        for page in self._context.pages:
            if page in self._pages.values():
                continue
            if len(self._pages) >= MAX_TABS:
                page.close()
                continue
            tab_id = f"t{self._next}"
            self._next += 1
            self._pages[tab_id] = page
            if select:
                self._active = tab_id
        if not self._pages:
            self._pages["t1"] = self._context.new_page()
        if self._active not in self._pages:
            self._active = next(iter(self._pages))

    def goto(self, url: str) -> None:
        self._asked = _origin(url)
        try:
            answer = self._page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
        finally:
            self._asked = ""
        if answer and answer.headers.get(PROBLEM):
            raise RuntimeError(answer.headers[PROBLEM])
        self._page.wait_for_function("!document.documentElement.hasAttribute('data-mm-moving')", timeout=PAGE_TIMEOUT_MS)

    def url(self) -> str:
        return self._page.url

    def title(self) -> str:
        return self._page.title()

    def text(self) -> str:
        return self._page.inner_text("body")

    def elements(self) -> list[Element]:
        return [Element(**item) for item in json.loads(self._page.locator("mm=all").text_content(timeout=5000) or "[]")]

    def click(self, ref: str) -> None:
        self._adopt()
        self._page.locator(f"mm={ref}").click(timeout=5000)
        self._page.wait_for_timeout(150)        # a new window appears a moment later
        before = self._active
        self._adopt(select=True)
        if self._active != before:
            try:
                self._page.wait_for_url(lambda url: url != "about:blank", wait_until="domcontentloaded", timeout=5000)
            except Exception:  # noqa: BLE001 - it stays an empty window; the next step sees that
                return

    def type_text(self, ref: str, text: str) -> None:
        self._page.locator(f"mm={ref}").fill(text, timeout=5000)

    def screenshot(self) -> bytes:
        return self._page.screenshot()

    def picture(self) -> bytes:
        return self._page.screenshot(type="jpeg", quality=45, scale="css", timeout=3000)

    def idle(self, ms: int) -> None:
        self._adopt()
        self._page.wait_for_timeout(ms)

    def show(self) -> None:
        if not self._headless:
            return self._page.bring_to_front()
        state, url = self._context.storage_state(), self.url()      # in memory only
        self._browser.close()
        self._headless = False
        self._browser = self._launch()
        self._start(state)
        if url != "about:blank":
            self.goto(url)

    def alive(self) -> bool:
        return self._browser.is_connected() and bool(self._context.pages)

    def tabs(self) -> list[dict]:
        self._adopt()
        return [{"id": i, "url": p.url, "title": p.title(), "active": i == self._active} for i, p in self._pages.items()]

    def new_tab(self, url: str | None = None) -> str:
        if len(self._pages) >= MAX_TABS:
            raise RuntimeError(f"{MAX_TABS} tabs are open; close one first")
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
        local = is_loopback(urlsplit(url).hostname or "")
        for _ in range(MAX_REDIRECTS):
            response = self._context.request.get(url, max_redirects=0, timeout=PAGE_TIMEOUT_MS)
            target = response.headers.get("location")
            if not (300 <= response.status < 400 and target):
                break
            url = urljoin(url, target)
            if not self._allow(url) or (self._proxy and not local and is_loopback(urlsplit(url).hostname or "")):
                raise SafetyRefusal(f"the download leads to {url}, which the browser tool may not open")
        if response.status != 200:
            raise RuntimeError(f"download failed: HTTP {response.status}")
        dest.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^\w.-]", "_", urlsplit(url).path.rsplit("/", 1)[-1]).strip(".")[-100:] or "download.bin"
        if re.fullmatch(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", name, re.I):      # Windows reads these as devices
            name = f"_{name}"
        path, number = dest / name, 1
        while path.exists():
            number += 1
            path = dest / f"{Path(name).stem}-{number}{Path(name).suffix}"
        path.write_bytes(response.body())
        return path

    def _stop(self) -> None:
        self._pw.stop()
        if self._proxy:
            self._proxy.close()

    def close(self) -> None:
        try:
            self._browser.close()
        finally:
            self._stop()


__all__ = ["BrowserDriver", "Element", "FakeDriver", "FakePage", "PlaywrightDriver", "playwright_available"]
