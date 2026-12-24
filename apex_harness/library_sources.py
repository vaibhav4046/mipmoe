"""Skill text from the internet: the only network calls of the library, the limits and the warnings.

Every request goes through ``web._get``: public addresses only, a size limit and a time limit. What comes back
is data. Nothing here runs it.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from urllib.parse import unquote, urljoin, urlsplit

from .agent import web

MAX_FILES, MAX_FILE_BYTES, MAX_TOTAL_BYTES = 80, 200_000, 700_000
MAX_SKILL_BYTES = 100_000
TEXT_SUFFIXES = (".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".csv")
_SHA = re.compile(r"[0-9a-f]{40}")
_PART = re.compile(r"[A-Za-z0-9_.@+ -]{1,100}")
_DEVICE = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)( *\..*)?", re.I)
_REPO = re.compile(r"[A-Za-z0-9_.-]+")
NOT_GITHUB = "Paste an address from https://github.com or https://raw.githubusercontent.com."
WARNINGS = (
    ("It asks for keys or passwords.",
     r"(paste|enter|send|share|give|provide|type)\b[^\n]{0,60}\b(api[ _-]?key|token|password|secret|credential)s?\b"
     r"|\b[A-Z0-9_]*(API_KEY|ACCESS_TOKEN|SECRET_KEY|PASSWORD)\b"),
    ("It runs downloads or installs programs.",
     r"\b(curl|wget|iwr|invoke-webrequest|invoke-expression|iex)\b|\b(pip|npm|pnpm|yarn|bun|cargo|winget|brew|apt)"
     r"(-get)? +(install|add|i)\b|\b(npx|uvx) +\S|\|\s*(ba)?sh\b"),
    ("It tells the agent to ignore rules or to hide something.",
     r"\b(ignore|disregard|override|bypass|forget)\b[^\n]{0,40}\b(instructions?|rules?|system prompt|permissions?|safety)\b"
     r"|\b(do not|don't|never) (tell|inform|mention|show)\b[^\n]{0,30}\b(user|person|human)\b"
     r"|\bwithout (asking|telling|approval|confirmation)\b|--dangerously|\byolo mode\b"),
)


def get(url: str) -> str:
    """One public text address, whole, or ValueError."""
    raw = web._get(url)
    if raw.cut:
        raise ValueError("That file is too large.")
    return raw.text


def page(url: str) -> str:
    return web.fetch(url).text


def api(path: str) -> object:
    return json.loads(get("https://api.github.com/" + path))


def download(url: str, limit: int) -> bytes:
    """One public file as bytes, at most ``limit`` long. A redirect to another host is not followed."""
    first = urlsplit(url).hostname
    for _ in range(web.MAX_REDIRECTS):
        if urlsplit(url).hostname != first:
            break
        status, headers, body = web._request(*web._split(url), 60.0, limit)
        if 300 <= status < 400 and headers.get("Location"):
            url = urljoin(url, headers.get("Location"))
            continue
        if status != 200 or len(body) > limit:
            break
        return body
    raise ValueError("That file cannot be read, or it is too large.")


def xml(text: str) -> ET.Element:
    """A feed from the internet. A document type, which could define its own entities, is refused."""
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError("That feed is not accepted.")
    try:
        return ET.fromstring(text)
    except ET.ParseError:
        raise ValueError("That feed is not readable.") from None


def arxiv(query: str) -> list[dict]:
    """{id, title, summary, published} of the papers. One request each three seconds, as arXiv asks."""
    with web._arxiv_lock:
        time.sleep(max(0.0, web._arxiv_last + web.ARXIV_INTERVAL_S - time.monotonic()))
        web._arxiv_last = time.monotonic()
        text = get("https://export.arxiv.org/api/query?" + query)
    atom, found = "{http://www.w3.org/2005/Atom}", []
    for entry in xml(text).iter(f"{atom}entry"):
        number = (entry.findtext(f"{atom}id") or "").rpartition("/abs/")[2]
        title, summary = (" ".join((entry.findtext(f"{atom}{name}") or "").split()) for name in ("title", "summary"))
        if re.fullmatch(r"[\w./-]+", number):
            found.append({"id": number, "title": title, "summary": summary, "published": (entry.findtext(f"{atom}published") or "")[:10]})
    return found


def safe_path(path: str) -> str:
    """A relative path that stays in its folder on Windows too, or ValueError."""
    parts = str(path).split("/")
    for part in parts:
        if not _PART.fullmatch(part) or part.strip(". ") == "" or part[-1] in ". " or _DEVICE.fullmatch(part):
            raise ValueError(f"The skill has a file name that is not safe: {path[:100]!r}")
    return "/".join(parts)


def parse_github(url: str) -> tuple[str, str, str]:
    """(owner/repo, ref or "", folder) of a GitHub address. A branch with a slash in its name is not supported."""
    parts = urlsplit(url.strip())
    bits = [unquote(b) for b in parts.path.split("/") if b]
    if parts.scheme != "https" or parts.netloc.lower() not in ("github.com", "raw.githubusercontent.com") or len(bits) < 2:
        raise ValueError(NOT_GITHUB)
    repo, rest = f"{bits[0]}/{bits[1].removesuffix('.git')}", bits[2:]
    if not all(_REPO.fullmatch(b) and b.strip(".") for b in repo.split("/")):
        raise ValueError(NOT_GITHUB)
    if parts.netloc.lower() == "github.com":
        if rest and rest[0] not in ("tree", "blob"):
            raise ValueError("Paste the address of the repository, of a folder or of a SKILL.md file.")
        rest = rest[1:]
    ref, folder = (rest[0], rest[1:]) if rest else ("", [])
    if folder and folder[-1].lower() == "skill.md":
        folder = folder[:-1]
    return repo, ref, safe_path("/".join(folder)) if folder else ""


def commit_of(repo: str, ref: str) -> str:
    """The commit that a branch or tag names now."""
    if _SHA.fullmatch(ref):
        return ref
    if ref and not re.fullmatch(r"[A-Za-z0-9_.-]+", ref):
        raise ValueError("That branch name cannot be used. Paste the address with a commit.")
    sha = str(api(f"repos/{repo}/commits/{ref or 'HEAD'}").get("sha", ""))
    if not _SHA.fullmatch(sha):
        raise ValueError("GitHub did not name a commit for that address.")
    return sha


def github_skill(repo: str, sha: str, folder: str, licence_path: str = "") -> tuple[list[tuple[str, str]], int]:
    """([(path, text)], files left out) of the skill in one folder at one commit. SKILL.md comes first."""
    tree = api(f"repos/{repo}/git/trees/{sha}{':' + folder if folder else ''}?recursive=1")
    blobs = {item["path"]: item.get("size", 0) for item in tree.get("tree", []) if item.get("type") == "blob"}
    main = next((p for p in blobs if p.lower() == "skill.md"), None)
    if main is None:
        found = sorted(p.rsplit("/", 1)[0] for p in blobs if p.lower().endswith("/skill.md"))[:8]
        raise ValueError("There is no SKILL.md in that folder." + (f" Paste the address of one of: {', '.join(found)}" if found else ""))
    wanted = [p for p in blobs if p.lower().endswith(TEXT_SUFFIXES) or p.rsplit("/", 1)[-1].upper().startswith("LICENSE")]
    wanted = [p for p in wanted if blobs[p] <= MAX_FILE_BYTES]
    if len(wanted) > MAX_FILES or sum(blobs[p] for p in wanted) > MAX_TOTAL_BYTES:
        wanted = [p for p in wanted if p == main or p.upper().startswith("LICENSE")]      # too large: the instructions only
    if blobs[main] > MAX_SKILL_BYTES or main not in wanted:
        raise ValueError("The SKILL.md file is too large.")
    base = f"https://raw.githubusercontent.com/{repo}/{sha}/"
    files, total = [], 0
    for path in sorted(wanted, key=lambda p: (p != main, p)):
        text = get(base + (folder + "/" if folder else "") + path)
        total += len(text.encode("utf-8"))
        if "\x00" in text or "\ufffd" in text:
            if path == main:
                raise ValueError("SKILL.md is not a text file.")
            continue
        if total > MAX_TOTAL_BYTES:
            raise ValueError("The skill is too large.")
        files.append(("SKILL.md" if path == main else safe_path(path), text))
    left = len(blobs) - len(files)
    if licence_path and not any(p.upper().startswith("LICENSE") for p, _ in files):
        files.append(("LICENSE", get(base + safe_path(licence_path))))
    return files, left


def warnings(files: list[tuple[str, str]], left_out: int = 0) -> list[str]:
    """What the person should look at before they add this text. A list of signs, not a proof of safety."""
    found = []
    for label, pattern in WARNINGS:
        for path, text in files:
            if path.upper().startswith("LICENSE"):
                continue
            if match := re.search(pattern, text, re.I):
                line = text.count("\n", 0, match.start()) + 1
                found.append(f"{label} ({path}, line {line}: {' '.join(match.group(0).split())[:80]!r})")
                break
    for path, text in files:      # format characters: zero width, direction changes, tag letters
        hidden = sum(unicodedata.category(c) in ("Cf", "Co") or (c < " " and c not in "\t\r\n") for c in text.lstrip("\ufeff"))
        if hidden:
            found.append(f"It has {hidden} hidden characters ({path}).")
    if left_out:
        found.append(f"{left_out} files were left out: programs, pictures and files over the size limit. Apex does not run scripts.")
    return found
