"""Search of the whole web for the app. The person chooses the source in Settings.

  browser   the default: the agent opens the result page of DuckDuckGo in its own browser, one search at a time. DuckDuckGo
            has no rule in its terms for or against programs, and it can ask for a person. Then the person helps in the
            window. Apex does not hide what it is and does not go around that question.
  searxng   a SearXNG server of the person, also one on this computer or in the home network
  brave, tavily   a search service, with the person's own key

The choice and the keys are in ``<home>/.apex/web_search.json``, sealed like the chats. A key is never shown again.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from .. import auth, sealed
from .web import MAX_BYTES, TIME_LIMIT_S, Hit, WebError
from .web import search as wikipedia_and_arxiv

SOURCES = ("browser", "searxng", "brave", "tavily")
SEARCH_PAGE = "https://html.duckduckgo.com/html/?"
PAUSE_S = 5.0
HITS = 8
EXCERPT_CHARS = 400
BRAVE, TAVILY = "https://api.search.brave.com/res/v1/web/search", "https://api.tavily.com/search"
NEEDS_PERSON = ("The search page gave no results. It can ask for a person: press \"I do it\" beside the chat, answer the page, press \"Go on\", then search again. "
                "Or choose another source in Settings, Web search.")
_lock = threading.Lock()
_last = float("-inf")


# -- the person's choice -----------------------------------------------------------------


def _path() -> Path:
    return auth.folder().parent / "web_search.json"


def load() -> dict:
    """{source, address, keys: {brave, tavily}}. A file that cannot be opened counts as no choice."""
    try:
        data = sealed.load(_path())
    except (OSError, ValueError):
        data = None
    data = data if isinstance(data, dict) else {}
    source, keys = data.get("source"), data.get("keys")
    return {"source": source if source in SOURCES else "browser", "address": str(data.get("address") or ""), "keys": keys if isinstance(keys, dict) else {}}


def save(source: str, address: str = "", key: str = "") -> None:
    """Keep the choice. An empty key keeps the saved one. ``ValueError`` says what is missing."""
    if source not in SOURCES:
        raise ValueError("Choose a source from the list.")
    now = load()
    address, key = address.strip().rstrip("/"), key.strip()
    if source == "searxng":
        parts = urlsplit(address)
        if parts.scheme not in ("http", "https") or not parts.hostname or "@" in parts.netloc or parts.query or parts.fragment:
            raise ValueError("Write the address of your SearXNG server, for example http://127.0.0.1:8888")
        now["address"] = address
    if source in ("brave", "tavily"):
        if key and not re.fullmatch(r"[\x21-\x7e]{8,200}", key):
            raise ValueError("That does not look like a key. Copy it again.")
        if not (key or now["keys"].get(source)):
            raise ValueError("This source needs your own key. Paste it here.")
        if key:
            now["keys"] = {**now["keys"], source: key}
    sealed.store(_path(), {**now, "source": source})


def leaves(source: str) -> str:
    """One line for the page: what goes out, and to whom."""
    who = {"browser": "DuckDuckGo", "searxng": "your SearXNG server", "brave": "Brave Search", "tavily": "Tavily"}[source]
    return f"Web: the search words go to {who}, and each site sees which of its pages Apex reads."


# -- one request to a search service ---------------------------------------------------------


def _ask(method: str, url: str, **kwargs) -> dict:
    import httpx

    try:
        with httpx.Client(trust_env=False, timeout=TIME_LIMIT_S) as http, http.stream(method, url, **kwargs) as reply:
            if reply.status_code != 200:
                raise WebError(f"{urlsplit(url).hostname}: HTTP {reply.status_code}" + (". Check the key in Settings, Web search." if reply.status_code in (401, 403, 422) else ""))
            body = bytearray()
            for part in reply.iter_bytes():
                body += part
                if len(body) > MAX_BYTES:
                    raise WebError(f"{urlsplit(url).hostname}: the reply is too large")
        data = json.loads(bytes(body))
    except httpx.HTTPError as exc:
        raise WebError(f"{urlsplit(url).hostname}: {type(exc).__name__}") from exc     # the text can hold the address with the words
    except ValueError as exc:
        raise WebError(f"{urlsplit(url).hostname}: the reply is not JSON") from exc
    return data if isinstance(data, dict) else {}


def _searxng(query: str, chosen: dict) -> list[dict]:
    try:
        return _ask("GET", f"{chosen['address']}/search", params={"q": query, "format": "json"}).get("results")
    except WebError as exc:
        raise WebError(f"{exc} SearXNG must allow the format json in its settings.yml.") from exc


def _brave(query: str, chosen: dict) -> list[dict]:
    found = _ask("GET", BRAVE, params={"q": query, "count": HITS}, headers={"X-Subscription-Token": chosen["keys"].get("brave", ""), "Accept": "application/json"})
    return (found.get("web") or {}).get("results")


def _tavily(query: str, chosen: dict) -> list[dict]:
    return _ask("POST", TAVILY, json={"query": query, "max_results": HITS}, headers={"Authorization": f"Bearer {chosen['keys'].get('tavily', '')}"}).get("results")


def _plain(text: object) -> str:
    return " ".join(re.sub(r"</?(?:strong|b|em)>", "", str(text or "")).split())


def _hits(rows: object) -> list[Hit]:
    hits = []
    for row in rows if isinstance(rows, list) else []:
        url = str(row.get("url") or "") if isinstance(row, dict) else ""
        if urlsplit(url).scheme in ("http", "https"):
            hits.append(Hit(_plain(row.get("title"))[:200], url, _plain(row.get("content") or row.get("description"))[:EXCERPT_CHARS]))
    return hits[:HITS]


# -- the result page in the browser -------------------------------------------------------------


def _target(href: str) -> str:
    """The address of a result. DuckDuckGo writes it inside an address of its own."""
    parts = urlsplit(href)
    inner = parse_qs(parts.query).get("uddg", [""])[0] if parts.path == "/l/" else ""
    return inner or href


def page_hits(links: list[tuple[str, str]], own: str) -> list[Hit]:
    """The results in the links of a result page. One result has several links: the first text is its title, the longest its excerpt."""
    texts: dict[str, list[str]] = {}
    for href, text in links:
        url = _target(href)
        parts = urlsplit(url)
        host = parts.hostname or ""
        if parts.scheme in ("http", "https") and host != own and not host.endswith(f".{own}") and text.strip():
            texts.setdefault(url, []).append(_plain(text))
    return [Hit(said[0][:200], url, max(said[1:], key=len, default="")[:EXCERPT_CHARS]) for url, said in texts.items()][:HITS]


def _by_browser(query: str, step: Callable[[str], dict]) -> list[Hit]:
    global _last
    with _lock:
        time.sleep(max(0.0, _last + PAUSE_S - time.monotonic()))
        _last = time.monotonic()
        result = step(SEARCH_PAGE + urlencode({"q": query}))
    if not result.get("ok"):
        raise WebError(str(result.get("reason")))
    if hits := page_hits(result["links"], "duckduckgo.com"):
        return hits
    raise WebError(NEEDS_PERSON)


def search(query: str, step: Callable[[str], dict]) -> tuple[list[Hit], list[str]]:
    """Hits of the chosen source. When it fails, the reason and the hits of Wikipedia and arXiv."""
    query = " ".join(query.split())[:300]
    if not query:
        raise WebError("web_search needs a query")
    chosen = load()
    try:
        if chosen["source"] == "browser":
            return _by_browser(query, step), []
        return _hits({"searxng": _searxng, "brave": _brave, "tavily": _tavily}[chosen["source"]](query, chosen)), []
    except (WebError, RuntimeError, AttributeError) as exc:
        hits, errors = wikipedia_and_arxiv(query)
        return hits, [f"{exc} Until then, only Wikipedia and arXiv were searched.", *errors]
