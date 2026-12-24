"""Find the person's topics, and search for skills, papers and videos about them.

The search is off until the person turns it on, after the page showed the exact search words and channels. Only
those words leave the computer, and the public feed of each followed channel is read. Nothing found is installed.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote_plus, urlencode, urlsplit

from . import library, library_sources as sources, offline

try:
    import tomllib
except ModuleNotFoundError:     # Python 3.10
    import tomli as tomllib

TICK_S = 3600.0
EVERY = {"daily": timedelta(days=1), "weekly": timedelta(days=7)}
MAX_WORDS, MAX_SUGGESTIONS, MAX_PAPERS, MAX_VIDEOS, MAX_CHANNELS = 5, 12, 5, 8, 20
NEW_VIDEO = timedelta(days=30)
_CHANNEL = re.compile(r"UC[A-Za-z0-9_-]{22}")
_ATOM, _YT, _MEDIA = "{http://www.w3.org/2005/Atom}", "{http://www.youtube.com/xml/schemas/2015}", "{http://search.yahoo.com/mrss/}"
BAD_CHANNEL = "Give the address of a YouTube channel, for example https://www.youtube.com/@name, or its ID that starts with UC."
log = logging.getLogger(__name__)


# -- topics ---------------------------------------------------------------------------------------------------------------

LANGUAGES = {".py": "python", ".rs": "rust", ".ts": "typescript", ".tsx": "react", ".jsx": "react", ".js": "javascript",
             ".go": "golang", ".java": "java", ".kt": "kotlin", ".swift": "swift", ".cpp": "cpp", ".cs": "csharp",
             ".dart": "flutter", ".php": "php", ".rb": "ruby", ".cu": "cuda", ".sql": "sql", ".blend": "blender",
             ".tex": "latex", ".ipynb": "jupyter", ".sol": "solidity"}
DULL = frozenset("""the and for with from your this that how use usage using install installation getting started license
contributing overview features readme docs documentation project setup run build test tests quick start requirements
configuration table contents changelog support about what why into not are you our can new all more api app core dev main
types pytest ruff eslint prettier setuptools wheel""".split())
SKIP_DIRS = {"node_modules", ".git", ".venv", "venv", "dist", "build", "target", "__pycache__"}


def _dependencies(path: Path, text: str) -> list[str]:
    if path.name == "package.json":
        data = json.loads(text)
        return [*data.get("dependencies", {}), *data.get("devDependencies", {})]
    if path.name in ("pyproject.toml", "Cargo.toml"):
        data = tomllib.loads(text)
        return [*data.get("project", {}).get("dependencies", []), *data.get("dependencies", {})]
    if path.name == "requirements.txt":
        return [line for line in text.splitlines() if line[:1].isalpha()]
    return [line.split()[0].rsplit("/", 1)[-1] for line in text.splitlines() if line.startswith("\t") and "/" in line]


def topics(folders: list[Path]) -> list[str]:
    """Words for the person's subjects, from file names, manifests and README headings. Nothing is sent."""
    counts: Counter = Counter()
    for root in folders:
        seen, kinds = 0, Counter()
        for folder, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
            if len(Path(folder).relative_to(root).parts) >= 2:
                dirs[:] = []
            for name in files:
                seen += 1
                path = Path(folder) / name
                if language := LANGUAGES.get(path.suffix.lower()):
                    kinds[language] += 1
                is_readme = name.lower() == "readme.md"
                if not is_readme and name not in ("package.json", "pyproject.toml", "Cargo.toml", "requirements.txt", "go.mod"):
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")[:100_000]
                    if is_readme:
                        headings = " ".join(line.lstrip("#") for line in text.splitlines() if line.startswith("#"))
                        counts.update(set(re.findall(r"[a-z][a-z0-9+-]{2,20}", headings.lower())) - DULL)
                    else:
                        for dep in _dependencies(path, text):
                            word = re.match(r"[a-z][a-z0-9-]{2,30}", str(dep).lower().lstrip("@"))
                            if word and word.group(0) not in DULL:
                                counts[word.group(0)] += 2
                except (OSError, ValueError, TypeError, AttributeError, IndexError):
                    continue
            if seen > 2000:
                break
        for language, _ in kinds.most_common(3):
            counts[language] += 10
    return [word for word, _ in counts.most_common(8)]


# -- channels, papers and videos -------------------------------------------------------------------------------------

def channel_id(text: str, look: bool) -> str:
    """The ID of a channel. ``look`` allows one request for an address with a name (``/@name``)."""
    text = text.strip()
    if _CHANNEL.fullmatch(text):
        return text
    parts = urlsplit(text)
    if parts.scheme != "https" or parts.netloc.lower().removeprefix("www.").removeprefix("m.") != "youtube.com":
        raise ValueError(BAD_CHANNEL)
    bits = parts.path.strip("/").split("/")
    if len(bits) > 1 and bits[0] == "channel" and _CHANNEL.fullmatch(bits[1]):
        return bits[1]
    name = bits[0] if bits[0].startswith("@") else "/".join(bits[:2]) if bits[0] in ("c", "user") else ""
    if not re.fullmatch(r"(@|c/|user/)[\w.%-]{1,100}", name):
        raise ValueError(BAD_CHANNEL)
    if not look:
        raise ValueError("Turn the search on to add a channel by its name, or give its ID that starts with UC.")
    try:
        page = sources.get(f"https://www.youtube.com/{name}")
    except Exception:  # noqa: BLE001 - in some countries YouTube sends a consent page first
        page = ""
    found = re.search(rf'"externalId":"({_CHANNEL.pattern})"', page)
    if not found:
        raise ValueError("YouTube did not give the ID of that channel. On the channel, choose Share, then Copy channel ID, and paste the ID.")
    return found[1]


def fitting(words: list[str], text: str) -> list[str]:
    return [w for w in words if w in text.lower()]


def papers(words: list[str]) -> list[dict]:
    """The newest arXiv papers that have one of the words. One request."""
    query = " OR ".join(f'all:"{word}"' for word in words)
    feed = sources.arxiv(urlencode({"search_query": query, "sortBy": "submittedDate", "sortOrder": "descending", "max_results": 20}))
    found = []
    for paper in feed:
        fit = fitting(words, f"{paper['title']} {paper['summary']}")
        if fit:
            found.append({"id": f"arxiv:{paper['id']}", "title": paper["title"][:200], "kind": "learn",
                          "source_url": f"https://arxiv.org/abs/{paper['id']}",
                          "why": f"Matches {', '.join(fit)}. New paper on arXiv, {paper['published']}."})
    return found[:MAX_PAPERS]


def videos(channel: str, words: list[str], now: datetime) -> tuple[str, list[dict]]:
    """(channel name, suggestions) from the public feed of one channel."""
    feed = sources.xml(sources.get(f"https://www.youtube.com/feeds/videos.xml?channel_id={channel}"))
    name = " ".join((feed.findtext(f"{_ATOM}title") or "").split())[:100]
    oldest = (now - NEW_VIDEO).isoformat()
    found = []
    for entry in feed.iter(f"{_ATOM}entry"):
        video, published = entry.findtext(f"{_YT}videoId") or "", entry.findtext(f"{_ATOM}published") or ""
        title = " ".join((entry.findtext(f"{_ATOM}title") or "").split())[:200]
        fit = fitting(words, f"{title} {entry.findtext(f'{_MEDIA}group/{_MEDIA}description') or ''}")
        if fit and published >= oldest and re.fullmatch(r"[A-Za-z0-9_-]{11}", video):
            found.append({"id": f"yt:{video}", "title": title, "kind": "learn", "source_url": f"https://www.youtube.com/watch?v={video}",
                          "why": f"Matches {', '.join(fit)}. New video of {name}, {published[:10]}.", "published": published})
    return name, found


# -- scout ----------------------------------------------------------------------------------------------------------------

def clean_words(words) -> list[str]:
    found = (" ".join(re.findall(r"[a-z0-9+.-]+", str(w).lower()))[:40] for w in words or ())
    return list(dict.fromkeys(filter(None, found)))[:MAX_WORDS]


def set_scout(lib: library.Library, on: bool, every: str = "weekly", words=None, folders=None, channels=None) -> None:
    """Turn the search on or off. On needs words that the person has seen."""
    old = lib.state()["scout"]
    every = every or old.get("every") or "weekly"
    if every not in EVERY:
        raise ValueError("Choose daily or weekly.")
    named = old.get("folders", [])
    if folders is not None:
        named = [str(Path(f).resolve()) for f in folders[:10] if Path(str(f)).is_dir()]
        if len(named) != len(folders[:10]):
            raise ValueError("A folder that you named is not there.")
    chosen = clean_words(words) if words is not None else old.get("words", [])
    if on and not chosen:
        raise ValueError("Look at the search words first, then turn the search on.")
    followed = old.get("channels", [])
    if channels is not None:
        known = {c["id"]: c["name"] for c in followed}
        ids = dict.fromkeys(channel_id(str(c), look=on) for c in channels[:MAX_CHANNELS])
        followed = [{"id": ident, "name": known.get(ident, "")} for ident in ids]
    record = {**old, "on": on, "every": every, "words": chosen, "folders": named, "channels": followed}
    lib.change(lambda s: s.__setitem__("scout", record))


def scout_view(lib: library.Library, folder: Path | None) -> dict:
    """What the page shows: the words that would be sent, and words from the folders. No network."""
    old = lib.state()["scout"]
    folders = [*([folder] if folder else []), *map(Path, old.get("folders", []))]
    found = topics([f for f in folders if f.is_dir()])
    return {"on": old.get("on", False), "every": old.get("every", "weekly"), "words": old.get("words") or found[:MAX_WORDS],
            "found": found, "channels": old.get("channels", []), "folders": old.get("folders", []), "last": old.get("last", ""), "error": old.get("error", "")}


def rank(repos: list[dict], words: list[str], now: datetime) -> list[dict]:
    """Suggestions, best first: fit to the words, then stars, licence and last change."""
    scored = {}
    for repo in repos:
        name, url = str(repo.get("full_name", "")), str(repo.get("html_url", ""))
        if not url.startswith("https://github.com/") or name in scored or repo.get("archived"):
            continue
        text = f"{name} {repo.get('description') or ''} {' '.join(repo.get('topics') or ())}".lower()
        fit = [w for w in words if w in text]
        if not fit:
            continue
        stars = int(repo.get("stargazers_count") or 0)
        licence = (repo.get("license") or {}).get("spdx_id") or ""
        licence = "" if licence == "NOASSERTION" else licence
        changed = str(repo.get("pushed_at") or "")[:10]
        recent = changed >= (now - timedelta(days=180)).date().isoformat()
        score = 3 * len(fit) + math.log10(stars + 1) + bool(licence) + recent
        kind = "connector" if "mcp" in text else "skill"
        why = (f"Matches {', '.join(fit)}. {stars} stars, {licence + ' licence' if licence else 'no licence stated'}, "
               f"changed {changed[:7] or 'at an unknown time'}.")
        scored[name] = (score, {"id": f"gh:{name}", "title": name, "why": why, "source_url": url, "kind": kind})
    return [item for _, item in sorted(scored.values(), key=lambda pair: -pair[0])][:MAX_SUGGESTIONS]


def scout(lib: library.Library) -> None:
    """One search with the stored words and channels. Does nothing while the search is off, or in private mode."""
    state = lib.state()["scout"]
    if not state.get("on") or offline.on():
        return
    words, now = state["words"], datetime.now(timezone.utc)
    repos, new, names, errors = [], [], {}, []

    def attempt(read):
        try:
            return read()
        except Exception as exc:  # noqa: BLE001 - rate limit or no network: keep what was found
            errors.append(str(exc)[:200])
            return None

    for channel in state.get("channels", []):
        if got := attempt(lambda c=channel["id"]: videos(c, words, now)):
            names[channel["id"]], found = got
            new += found
    new = [{k: v for k, v in item.items() if k != "published"}
           for item in sorted(new, key=lambda item: item["published"], reverse=True)[:MAX_VIDEOS]]
    new += attempt(lambda: papers(words)) or []
    for word in words:
        for query in (f"{word} skill", f"{word} mcp server"):
            repos += (attempt(lambda q=query: sources.api(f"search/repositories?q={quote_plus(q)}&per_page=10")) or {}).get("items", [])
    new += rank(repos, words, now)

    def save(data: dict) -> None:
        data["scout"].update(last=now.isoformat(timespec="minutes"), error=errors[-1] if errors else "")
        for channel in data["scout"].get("channels", []):
            channel["name"] = names.get(channel["id"]) or channel["name"]
        if new:     # an offer from the person's own chat stays
            data["suggestions"] = [s for s in data["suggestions"] if s["id"].startswith("chat:")] + new
    lib.change(save)


def due(state: dict, now: datetime) -> bool:
    if not state.get("on"):
        return False
    last = state.get("last")
    return not last or now - datetime.fromisoformat(last) >= EVERY[state.get("every", "weekly")]


def _loop() -> None:
    while True:
        try:
            lib = library.Library()
            if due(lib.state()["scout"], datetime.now(timezone.utc)):
                scout(lib)
        except Exception as exc:  # noqa: BLE001 - the thread must go on
            log.warning("the library search did not run: %s", exc)
        time.sleep(TICK_S)


def start() -> None:
    """Called once by the server, when it starts."""
    threading.Thread(target=_loop, name="scout", daemon=True).start()
