"""The skill library and the connectors. Everything lives in ``<home>/.apex/library``.

``installed/<name>/``  the files that the person looked at and added.
``on/<name>/SKILL.md`` a copy of each skill that is on; the agent reads this folder.
``state.json``         sealed: what is installed and on, connector keys, scout settings, suggestions.

The skills in ``registry/skills`` are part of Apex. They are on until the person switches them off.

Skills that other programs keep on this computer are read, and copied when added. They are never changed.
A connector is a fixed argument list from ``registry/library.json``. It runs without a shell.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

from . import auth, library_sources as sources, offline, sealed
from .agent.mcp_client import McpError, McpStdioClient, attach_mcp_tools
from .agent.skills import SKILL_FILE, SkillError, extra_skill_dirs_from_env, parse_skill_md

REGISTRY = Path(__file__).resolve().parents[1] / "registry" / "library.json"
BUILTIN = REGISTRY.parent / "skills"
HOME_SKILL_DIRS = (".claude/skills", ".claude/plugins", ".agents/skills", ".codex/skills")
PAGE, SCAN_DEPTH, SCAN_LIMIT, CACHE_S, PREVIEWS = 100, 7, 5000, 300.0, 20
CHECK_TIMEOUT_S, RUN_TIMEOUT_S = 180.0, 120.0      # the first start downloads the package
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|COOKIE", re.I)
CMD_UNSAFE = re.compile(r'[&|<>^%!"\r\n]')
PROGRAMS = {"npx": "Install Node.js", "uvx": "Install uv", "docker": "Install Docker Desktop and start it"}
GROUPS = {"build-a-website": "websites", "research-with-sources": "research", "compare-contracts": "law",
          "study-from-a-document": "study", "weekly-business-report": "business", "make-a-3d-model": "3D", "make-a-short-video": "video"}
LOOK_FIRST = "Look at the skill text first, then add it."
GONE = "That is not in the library any more. Load the page again."
_lock = threading.RLock()
_scans: dict[tuple, tuple[float, dict]] = {}
_previews: dict[str, dict] = {}


def slug(text: str) -> str:
    """A skill name as the store accepts it, or ""."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:64].strip("-")


def _meta(text: str) -> tuple[dict, str]:
    try:
        return parse_skill_md(text)
    except SkillError:
        return {}, text


def _scan(roots: list[Path]) -> dict[str, dict]:
    """name -> {what, licence, folder, bytes} of each SKILL.md under the roots; the first one wins."""
    found: dict[str, dict] = {}
    seen: set[str] = set()
    stack = [(root, 0) for root in reversed(roots) if root.is_dir()]
    while stack and len(found) < SCAN_LIMIT:
        folder, depth = stack.pop()
        real = os.path.realpath(folder)
        if real in seen:
            continue
        seen.add(real)
        try:
            with os.scandir(folder) as entries:
                items = sorted(entries, key=lambda e: e.name)
            main = next((e for e in items if e.name == SKILL_FILE and e.is_file()), None)
            if main is None:
                if depth < SCAN_DEPTH:
                    stack += [(Path(e.path), depth + 1) for e in reversed(items)
                              if e.name not in ("node_modules", ".git") and e.is_dir()]
                continue
            with open(main.path, encoding="utf-8-sig", errors="replace") as handle:
                head = handle.read(8000)
            meta, _ = _meta(head if len(head) < 8000 else head + "\n---\n")
            name = slug(meta.get("name") or folder.name)
            if name and name not in found:
                found[name] = {"what": meta.get("description", "")[:300], "licence": meta.get("license", "")[:80],
                               "folder": folder, "bytes": main.stat().st_size}
        except OSError:
            continue
    return found


def _local_files(folder: Path) -> tuple[list[tuple[str, str]], int]:
    """([(path, text)], files left out). A link that leaves the folder is left out."""
    files, left, total, base = [], 0, 0, folder.resolve()
    paths = sorted((p for p in folder.rglob("*") if p.is_file()), key=lambda p: (p != folder / SKILL_FILE, p.as_posix()))
    for path in paths[:1000]:
        rel = path.relative_to(folder).as_posix()
        is_text = rel.lower().endswith(sources.TEXT_SUFFIXES) or path.name.upper().startswith("LICENSE")
        try:
            if not is_text or base not in path.resolve().parents or path.stat().st_size > sources.MAX_FILE_BYTES:
                raise ValueError
            text = path.read_text(encoding="utf-8-sig")
            total += len(text.encode("utf-8"))
            if len(files) >= sources.MAX_FILES or total > sources.MAX_TOTAL_BYTES or "\x00" in text:
                raise ValueError
            files.append((sources.safe_path(rel), text))
        except (OSError, ValueError):
            left += 1
    if not files or files[0][0] != SKILL_FILE:
        raise ValueError("The SKILL.md file of that skill cannot be read, or it is too large.")
    return files, left


class Library:
    def __init__(self, folder: str | Path | None = None, person: str | Path | None = None) -> None:
        self.dir = Path(folder) if folder else auth.folder().parent / "library"
        self.person = Path(person) if person else Path.home()
        self.installed, self.active = self.dir / "installed", self.dir / "on"

    # -- state ------------------------------------------------------------------------------------------------------------

    def state(self) -> dict:
        with _lock:
            try:
                data = sealed.load(self.dir / "state.json")
            except FileNotFoundError:
                data = {}
        return {"skills": {}, "connectors": {}, "scout": {}, "suggestions": [], "off": [], **data}

    def change(self, apply) -> dict:
        """Read, change and write the state in one step."""
        with _lock:
            data = self.state()
            apply(data)
            sealed.store(self.dir / "state.json", data)
            return data

    def catalogue(self) -> dict:
        return json.loads(REGISTRY.read_text(encoding="utf-8"))

    def local(self) -> dict[str, dict]:
        roots = [*(self.person / rel for rel in HOME_SKILL_DIRS), *extra_skill_dirs_from_env()]
        key = tuple(map(str, roots))
        with _lock:
            when, found = _scans.get(key, (0.0, {}))
            if not when or time.monotonic() - when > CACHE_S:
                found = _scan(roots)
                _scans[key] = (time.monotonic(), found)
        return found

    # -- the listing ------------------------------------------------------------------------------------------------------

    def _skills(self) -> dict[str, dict]:
        """name -> row. What is installed wins over what is on the computer, and that wins over the catalogue."""
        rows = {}
        for entry in self.catalogue()["skills"]:
            source = f"https://github.com/{entry['repo']}/tree/{entry['sha']}/{entry['path']}"
            rows[entry["id"]] = {"what": entry["what"], "source": source, "licence": entry["licence"], "tokens": entry["bytes"] // 4,
                                 "group": entry["group"], "recommended": entry.get("recommended", False), "entry": entry}
        for name, found in self.local().items():
            rows[name] = {"what": found["what"], "source": str(found["folder"]), "licence": found["licence"],
                          "tokens": found["bytes"] // 4, "group": "on this computer", "recommended": False, "folder": found["folder"]}
        state = self.state()
        for name, found in _scan([BUILTIN]).items():
            rows[name] = {"what": found["what"], "source": "Apex", "licence": "MIT", "tokens": found["bytes"] // 4,
                          "group": GROUPS.get(name, "code"), "recommended": True, "folder": found["folder"],
                          "installed": True, "on": name not in state["off"]}
        for name, kept in state["skills"].items():
            rows[name] = {**rows.get(name, {"group": "added", "recommended": False}), **kept, "installed": True}
        return {name: {"id": name, "name": name, "installed": False, "on": False, **row} for name, row in rows.items()}

    def listing(self, q: str = "", offset: int = 0, folder: Path | None = None) -> dict:
        words = q.lower().split()

        def fits(row: dict) -> bool:
            text = f"{row['name']} {row['what']} {row.get('group', '')}".lower()
            return all(word in text for word in words)

        skills = sorted(filter(fits, self._skills().values()), key=lambda r: (
            not r["installed"], not r["recommended"], r["group"] == "on this computer", r["name"]))[max(0, offset):][:PAGE]
        keys = ("id", "name", "what", "source", "licence", "installed", "on", "tokens", "group", "recommended")
        connectors = [self._connector_row(entry, folder) for entry in self.catalogue()["connectors"]]
        learn = [{k: s[k] for k in ("id", "title", "why", "source_url", "kind")} for s in self.catalogue()["sources"]]
        return {"skills": [{k: row[k] for k in keys} for row in skills], "connectors": list(filter(fits, connectors)),
                "suggestions": [*self.state()["suggestions"], *learn]}

    def _connector_row(self, entry: dict, folder: Path | None) -> dict:
        kept = self.state()["connectors"].get(entry["id"], {})
        command = kept.get("command") or entry["command"]
        return {"id": entry["id"], "name": entry["name"], "what": f"{entry['what']} Sends: {entry['sends']}", "source": entry["source"],
                "command": self._fill(command, folder), "needs": entry["needs"], "installed": bool(kept), "on": kept.get("on", False),
                "state": kept.get("state", "stopped"), "tools": kept.get("tools", 0), "error": kept.get("error", ""),
                "group": entry["group"], "recommended": entry.get("recommended", False)}

    # -- add, switch and remove -------------------------------------------------------------------------------------------

    def preview(self, source: str) -> dict:
        """Read the whole text of a skill. Nothing is installed; ``install`` takes exactly this text."""
        source = source.strip()
        row = None if source.startswith("https://") else self._skills().get(source.partition("@")[0])
        if row is None and not source.startswith("https://"):
            raise ValueError(sources.NOT_GITHUB)
        if row and row["id"] in self.state()["skills"]:
            folder = self.installed / row["id"]
            files, left = _local_files(folder)
        elif row and "folder" in row:
            files, left = _local_files(row["folder"])
        else:
            entry = row["entry"] if row else None
            if entry:
                repo, sha, path, extra = entry["repo"], entry["sha"], entry["path"], entry.get("licence_path", "")
            else:
                repo, ref, path = sources.parse_github(source)
                sha, extra = sources.commit_of(repo, ref), ""
            files, left = sources.github_skill(repo, sha, path, extra)
            source = f"https://github.com/{repo}/tree/{sha}/{path}".rstrip("/")
        meta, _ = _meta(files[0][1])
        name = row["id"] if row else slug(meta.get("name") or source.rstrip("/").rsplit("/", 1)[-1])
        if not name:
            raise ValueError("The skill has no usable name.")
        what = (row["what"] if row else meta.get("description", ""))[:300]
        licence = (row["licence"] if row else meta.get("license", ""))[:80]
        digest = hashlib.sha256(json.dumps(files).encode("utf-8")).hexdigest()
        ident = f"{name}@{digest[:12]}"
        with _lock:
            _previews[ident] = {"name": name, "files": files, "source": row["source"] if row else source,
                                "what": what, "licence": licence, "hash": digest}
            while len(_previews) > PREVIEWS:
                _previews.pop(next(iter(_previews)))
        return {"id": ident, "name": name, "what": what, "licence": licence,
                "files": [{"path": p, "text": t} for p, t in files], "warnings": sources.warnings(files, left) + (
                    [f"It replaces the skill {name} that you added before."] if name in self.state()["skills"] else [])}

    def add_skill(self, name: str, files: list[tuple[str, str]], **facts) -> None:
        """Write the files of a skill. It is off until the person switches it on."""
        with _lock:
            paths = [str(sources.safe_path(path)).casefold() for path, _ in files]
            if len(set(paths)) != len(paths):      # Windows keeps one of them: not the text that the person saw
                raise ValueError("Two files of this skill differ only in upper and lower case.")
            target = self.installed / name
            self._delete(name)
            for path, text in files:
                out = target / sources.safe_path(path)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(text, encoding="utf-8", newline="")
            facts = {k: facts.get(k, "") for k in ("source", "what", "licence", "hash")}
            size = len(files[0][1].encode("utf-8"))
            self.change(lambda s: s["skills"].__setitem__(name, {**facts, "tokens": size // 4, "on": False}))

    def _delete(self, name: str) -> None:
        for root in (self.installed, self.active):
            if (root / name).is_dir():
                shutil.rmtree(root / name)

    def _switch_skill(self, name: str, on: bool) -> None:
        shutil.rmtree(self.active / name, ignore_errors=True)
        if on:
            meta, body = _meta((self.installed / name / SKILL_FILE).read_text(encoding="utf-8").lstrip("\ufeff"))
            what = " ".join(meta.get("description", "").split())[:1024] or name
            (self.active / name).mkdir(parents=True, exist_ok=True)
            (self.active / name / SKILL_FILE).write_text(
                f"---\nname: {name}\ndescription: {json.dumps(what, ensure_ascii=False)}\n---\n\n{body.strip()}\n", encoding="utf-8")
        self.change(lambda s: s["skills"][name].__setitem__("on", on))

    def _entry(self, ident: str) -> dict:
        entry = next((c for c in self.catalogue()["connectors"] if c["id"] == ident), None)
        if entry is None:
            raise ValueError(GONE)
        return entry

    def install(self, ident: str, keys: dict | None = None) -> None:
        if ident.startswith("mcp:"):
            entry = self._entry(ident)
            kept = self.state()["connectors"].get(ident, {})
            record = {**kept, "command": entry["command"], "on": kept.get("on", False),
                      "keys": {**kept.get("keys", {}), **self._keys(entry, keys)}}
            self.change(lambda s: s["connectors"].__setitem__(ident, record))
            return
        with _lock:
            shown = _previews.get(ident)
        if shown is None:
            raise ValueError(LOOK_FIRST)
        self.add_skill(**shown)

    @staticmethod
    def _keys(entry: dict, keys: dict | None) -> dict:
        """Only the names that the connector needs, only text values."""
        return {name: str(value) for name, value in (keys or {}).items() if name in entry["needs"] and str(value).strip()}

    def switch(self, ident: str, on: bool, folder: Path | None = None, keys: dict | None = None) -> None:
        if not ident.startswith("mcp:"):
            if ident not in self.state()["skills"]:
                if (BUILTIN / slug(ident) / SKILL_FILE).is_file():
                    self.change(lambda s: s.update(off=sorted({*s["off"], ident} - ({ident} if on else set()))))
                    return
                raise ValueError(LOOK_FIRST)
            self._switch_skill(ident, on)
            return
        entry, kept = self._entry(ident), self.state()["connectors"].get(ident)
        if kept is None:
            raise ValueError("Add the connector first.")
        if not on:
            self._mark(ident, on=False, state="stopped", error="")
            return
        if offline.on():
            raise ValueError("Apex starts no connector in private mode, because it cannot check what a connector sends.")
        self._mark(ident, keys={**kept.get("keys", {}), **self._keys(entry, keys)})
        client = None
        try:
            client = self._start(ident, folder, CHECK_TIMEOUT_S)
            tools = len(client.list_tools())
        except (ValueError, McpError, OSError) as exc:
            error = self._scrub(ident, str(exc))
            self._mark(ident, on=False, state="failed", error=error)
            raise ValueError(error) from None
        finally:
            if client:
                client.close()
        self._mark(ident, on=True, state="ready", tools=tools, error="")

    def remove(self, ident: str) -> None:
        kind = "connectors" if ident.startswith("mcp:") else "skills"
        if ident not in self.state()[kind]:
            builtin = kind == "skills" and (BUILTIN / slug(ident) / SKILL_FILE).is_file()
            raise ValueError("This skill is part of Apex. Switch it off instead." if builtin else GONE)
        if kind == "skills":
            self._delete(ident)      # the copy in the library; the person's own folders stay
        self.change(lambda s: s[kind].pop(ident, None))

    # -- connectors -------------------------------------------------------------------------------------------------------

    def _mark(self, ident: str, **facts) -> None:
        self.change(lambda s: s["connectors"].get(ident, {}).update(facts))

    def _scrub(self, ident: str, text: str) -> str:
        for value in self.state()["connectors"].get(ident, {}).get("keys", {}).values():
            text = text.replace(value, "***")
        return text[:500]

    def _fill(self, command: list[str], folder: Path | None) -> list[str]:
        folder_text = str(folder) if folder else "{folder}"
        return [a.replace("{folder}", folder_text).replace("{data}", str(self.dir)) for a in command]

    def _start(self, ident: str, folder: Path | None, timeout: float) -> McpStdioClient:
        entry, kept = self._entry(ident), self.state()["connectors"][ident]
        command = kept["command"]
        if folder is None and any("{folder}" in a for a in command):
            raise ValueError("Open a folder first: this connector works in one.")
        keys = kept.get("keys", {})
        missing = [n for n in entry["needs"] if not keys.get(n) and not os.environ.get(n)]
        if missing:
            raise ValueError(f"Enter a value for {', '.join(missing)}.")
        program = shutil.which(command[0])
        if program is None or (folder and Path(folder).resolve() in Path(program).resolve().parents):
            raise ValueError(f"{command[0]} was not found. {PROGRAMS.get(command[0], 'Install it')}, then start Apex again.")
        argv = [program, *self._fill(command[1:], folder)]
        if program.lower().endswith((".cmd", ".bat")) and any(CMD_UNSAFE.search(a) for a in argv[1:]):
            raise ValueError("The folder name has a character that Windows would read as a command. Rename the folder.")
        # The server gets no secret of this computer that it does not need.
        env = {k: v for k, v in os.environ.items() if not SECRET_NAME.search(k) or k in entry["needs"]}
        env.update({k: self._fill([v], folder)[0] for k, v in entry.get("env", {}).items()}, **keys)
        run = self.dir / "run"      # not the opened folder: npx and uvx read settings and programs from where they start
        run.mkdir(parents=True, exist_ok=True)
        client = McpStdioClient(argv, cwd=run, env=env, timeout=timeout)
        try:
            return client.start()
        except BaseException:
            client.close()
            raise


def attach(agent, home: str | Path | None = None) -> list[McpStdioClient]:
    """Give a new agent the skills and connectors that are on. A connector that fails is marked, not raised."""
    library = Library(Path(home) / ".apex" / "library" if home else None)
    agent.skills.roots = (*agent.skills.roots, library.active, BUILTIN)     # a skill of the person wins over one of Apex
    clients = []
    try:
        state = library.state()
    except (OSError, sealed.SealError):
        return clients
    agent.skills.hidden[BUILTIN] = frozenset(state["off"])
    connectors = {} if offline.on() else state["connectors"]     # private mode: no program is started
    for ident, kept in connectors.items():
        if not kept.get("on"):
            continue
        client = None
        try:
            client = library._start(ident, agent.registry.workspace, RUN_TIMEOUT_S)
            attach_mcp_tools(agent.registry, ident.removeprefix("mcp:"), client)      # no read-only list: every tool asks
            clients.append(client)
            library._mark(ident, state="ready", error="")
        except Exception as exc:  # noqa: BLE001 - a third party server must not stop the agent
            if client:
                client.close()
            library._mark(ident, state="failed", error=library._scrub(ident, str(exc)))
    return clients
