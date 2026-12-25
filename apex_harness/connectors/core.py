"""Connector engine: plan, back up, apply, undo, restore and probe.

Safety rules enforced here for every app:

  * the config root is injectable (``home=``); with ``APEX_HOME`` or an
    explicit root, app overrides such as CODEX_HOME are ignored so a sandbox
    can never be redirected back to live configuration;
  * all files of a mode are planned in memory first; if any cannot be parsed
    nothing is written at all;
  * connect copies an existing file to ``<file>.bak.<timestamp>`` before the
    first byte changes and never overwrites an older backup. The copy sits
    beside the original and holds whatever the original held;
  * credential stores (.credentials.json, auth.json, .env) are never opened,
    and a value under a credential-looking key is never overwritten or saved;
  * disconnect removes only the entries connect added and puts back the
    user values it replaced (kept in ``<root>/.apex/connector-state.json``).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Callable

from .. import auth, registry
from . import apps, textedit
from .textedit import EditError

REGISTRY_PATH = Path(__file__).resolve().parents[2] / "registry" / "models.json"
CONTEXT_LENGTH = 1_048_576
SECRET_HINTS = ("token", "secret", "key", "password", "credential", "auth")
PROBE_TIMEOUT_S = 30.0


class ConnectorError(RuntimeError):
    """Raised when a connector cannot read, back up, or restore a config."""


# ---------------------------------------------------------------------------
# Roots, registry metadata, specs
# ---------------------------------------------------------------------------


def home_root() -> Path:
    """Config root: APEX_HOME override (tests) or the real user home."""
    override = os.environ.get("APEX_HOME")
    return Path(override).expanduser() if override else Path.home()


def _root(home: str | Path | None) -> tuple[Path, dict]:
    if home is not None:
        return Path(home).expanduser(), {}
    if os.environ.get("APEX_HOME"):
        return home_root(), {}
    return Path.home(), dict(os.environ)


def _model_entry() -> dict:
    try:
        models = json.loads(REGISTRY_PATH.read_text(encoding="utf-8")).get("models", [])
    except (OSError, ValueError):
        models = []
    for entry in models:
        if str(entry.get("id", "")).startswith("qwen4"):
            return entry
    return {"id": "qwen4-35b-a3b", "name": "Qwen4-35B-A3B", "context_length": CONTEXT_LENGTH}


def model_id() -> str:
    return str(_model_entry().get("id") or "qwen4-35b-a3b")


def context_length() -> int:
    try:
        return int(_model_entry().get("context_length") or CONTEXT_LENGTH)
    except (TypeError, ValueError):
        return CONTEXT_LENGTH


def running_engine() -> tuple[str, int] | None:
    """(model file, window of one request) of the engine that answers now, or None."""
    import httpx

    url = os.environ.get("APEX_BACKEND_URL", "http://127.0.0.1:8080").rstrip("/")
    try:
        props = httpx.get(url + "/props", timeout=2.0, **auth.client_options(url)).json()
        return re.split(r"[\\/]", str(props["model_path"]))[-1], int(props["default_generation_settings"]["n_ctx"])
    except (httpx.HTTPError, auth.AuthError, ValueError, KeyError, TypeError):
        return None


def _chosen_model() -> tuple[str, int] | None:
    """The same, for the model that setup chose, when no engine runs."""
    from ..daemon import profiles
    from ..setup_wizard import _saved_model, serve_args

    saved = _saved_model()
    if not saved:
        return None
    path, vram = saved
    args = serve_args(path, vram)
    option = dict(zip(args[::2], args[1::2]))
    return path.name, int(option["--ctx"]) if "--ctx" in option else profiles.get(option.get("--mode") or option["--profile"]).ctx


def served(home: str | Path | None = None) -> tuple[str, str, int]:
    """(id, name, window) of the model that a connected tool reaches: the engine that runs, else the one that setup
    chose, else the first model of the list. An explicit or test home looks at nothing outside it."""
    found = None
    if home is None and not os.environ.get("APEX_HOME"):
        found = running_engine() or _chosen_model()
    if found is None:
        return model_id(), str(_model_entry().get("name") or "Qwen4-35B-A3B"), context_length()
    file, window = found
    for entry in registry.load().get("models", []):
        if any(Path(f["path"]).name == file for v in entry.get("variants") or [] for f in registry.variant_files(v)):
            return str(entry["id"]), str(entry["name"]), window
    stem = Path(file).stem
    return stem, stem, window


def gateway_warning() -> str:
    """Connected tools call the API on its own port, which the app and ``apex start`` do not open."""
    import httpx

    try:
        httpx.get(apps.API_BASE + "/health", timeout=1.0, trust_env=False)
    except httpx.HTTPError:
        return f"Nothing answers on {apps.API_BASE} now. Start a model, then run `apex serve-api`, before you use the tool."
    return ""


def mcp_warning() -> str:
    if shutil.which(apps.MCP_COMMAND):
        return ""
    return f"The `{apps.MCP_COMMAND}` command is not on your PATH, so the tool cannot start the MCP server of Apex."


def _key() -> str:
    try:
        return (auth.peek() if auth.enabled() else None) or apps.LOCAL_KEY
    except auth.AuthError as exc:
        raise ConnectorError(str(exc)) from exc


def specs(home: str | Path | None = None, key: str | None = None) -> tuple[Path, dict]:
    root, env = _root(home)
    ident, name, window = served(home)
    return root, apps.build(root, env, ident, name, window, key or _key())


def _holds(path: Path, key: str) -> bool:
    try:
        return key.encode() in path.read_bytes()    # bytes: a file in another encoding must not stop `auth rotate`
    except OSError:
        return False


def apps_with_key(key: str, home: str | Path | None = None) -> list[str]:
    """The commands that write a new key into every settings file that still holds ``key``."""
    from . import CONNECTOR_IDS, _legacy

    legacy = {_legacy(target)[0]: target for target in CONNECTOR_IDS}
    found = []
    for app, spec in specs(home, key)[1].items():
        for mode, mode_spec in spec["modes"].items():
            edits = [edit for edit in mode_spec.get("edits", []) if key in repr(edit["ops"])]
            if any(_holds(edit["path"], key) for edit in edits):
                found.append(f"connectors connect {legacy[app]}" if spec.get("hidden") else f"connect {app} --mode {mode}")
    return found


def app_ids() -> tuple[str, ...]:
    table = apps.build(Path("."), {}, "m", "m", 0)
    return tuple(app for app, spec in table.items() if not spec.get("hidden"))


def _mode(app: str, mode: str | None, home: str | Path | None) -> tuple[Path, dict, str, dict]:
    root, table = specs(home)
    spec = table.get(app)
    if spec is None:
        raise ConnectorError(f"unknown connector: {app} (choose from {', '.join(app_ids())})")
    mode_id = mode or spec["default_mode"]
    mode_spec = spec["modes"].get(mode_id)
    if mode_spec is None:
        raise ConnectorError(f"unknown mode for {app}: {mode_id} (choose from {', '.join(spec['modes'])})")
    return root, spec, mode_id, mode_spec


# ---------------------------------------------------------------------------
# Files, backups, state
# ---------------------------------------------------------------------------


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def backups_of(path: Path) -> list[Path]:
    if not path.parent.is_dir():
        return []
    # Fixed-width timestamps make name order chronological order.
    return sorted(path.parent.glob(path.name + ".bak.*"))


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def _backup(path: Path) -> Path:
    stamp = _stamp()
    backup = path.with_name(f"{path.name}.bak.{stamp}")
    counter = 1
    while backup.exists():
        backup = path.with_name(f"{path.name}.bak.{stamp}-{counter}")
        counter += 1
    shutil.copy2(path, backup)
    return backup


def _read(path: Path) -> tuple[bytes | None, str, bool]:
    """(raw bytes or None, text without BOM, had BOM). Newlines are kept as-is."""
    if not path.is_file():
        return None, "", False
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConnectorError(f"{path} is not UTF-8 text, refusing to modify it") from exc
    return raw, text.removeprefix("\ufeff"), text.startswith("\ufeff")


def _replace_file(path: Path, data: bytes, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".apex-tmp")
    if private:
        temp.unlink(missing_ok=True)
        temp.touch(mode=0o600)
    temp.write_bytes(data)
    if path.is_file() and not private:
        shutil.copymode(path, temp)
    os.replace(temp, path)


def _state_path(root: Path) -> Path:
    return root / ".apex" / "connector-state.json"


def _state_load(root: Path) -> dict:
    try:
        data = json.loads(_state_path(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _state_save(root: Path, state: dict) -> None:
    path = _state_path(root)
    if state:
        _replace_file(path, (json.dumps(state, indent=2) + "\n").encode("utf-8"))
    elif path.is_file():
        path.unlink()


def _path_key(path: tuple) -> str:
    return json.dumps(list(path))


def _is_ours(value) -> bool:
    """A key that Apex wrote, also an old one from before `apex auth rotate`."""
    return isinstance(value, str) and (value == apps.LOCAL_KEY or auth.TOKEN_RE.fullmatch(value) is not None)


def _looks_secret(name: str) -> bool:
    return any(hint in name.lower() for hint in SECRET_HINTS)


# ---------------------------------------------------------------------------
# Text transforms per format
# ---------------------------------------------------------------------------


def _json_ops(edit: dict, doc: dict) -> list:
    ops = edit["ops"]
    return ops(doc) if callable(ops) else ops


def _connect_json(edit: dict, text: str) -> tuple[str, dict]:
    doc, _ = textedit.json_load(text)
    replaced: dict = {}
    for op in _json_ops(edit, doc):
        if op[0] == "guard":
            problem = op[1](doc)
            if problem:
                raise EditError(problem)
            continue
        _, path, value, owned = op
        current = textedit.json_get(doc, path)
        if callable(value):
            value = value(current)
        if not owned and current is not None and current != value and not (_is_ours(current) and _is_ours(value)):
            if _looks_secret(path[-1]):
                raise EditError(
                    f"{'.'.join(path)} already holds a credential; Apex never overwrites or copies one"
                )
            replaced[_path_key(path)] = {"value": current, "raw": textedit.json_raw(text, path)}
        text = textedit.json_set(text, path, value)
    return text, replaced


def _disconnect_json(edit: dict, text: str, saved: dict) -> str:
    doc, _ = textedit.json_load(text)
    for op in _json_ops(edit, doc):
        if op[0] == "guard":
            continue
        _, path, value, owned = op
        current = textedit.json_get(doc, path)
        if current is None:
            continue
        if owned:
            text = textedit.json_delete(text, path)
            continue
        ours = value(current) if callable(value) else value
        if current != ours and not (_is_ours(current) and _is_ours(ours)):
            continue  # the user changed it since connect: not ours to remove
        previous = saved.get(_path_key(path))
        if previous is None:
            text = textedit.json_delete(text, path)
        else:
            text = textedit.json_set(text, path, previous["value"], raw=previous.get("raw"))
    return text


def _connect_text(edit: dict, text: str) -> tuple[str, dict]:
    """New file text plus the user values this edit replaces."""
    kind = edit["format"]
    if kind == "json":
        return _connect_json(edit, text)
    for op in edit["ops"]:
        if kind == "toml":
            text = textedit.toml_set_table(text, op[1], op[2])
        elif kind == "yaml":
            text = textedit.yaml_set_child(text, op[1], op[2], op[3])
        elif kind == "env":
            text = textedit.env_merge(text, op[1])
        elif kind == "owned":
            if text.strip() and not text.startswith(textedit.MARK):
                raise EditError("this file exists and was not created by Apex")
            text = op[1]
    return text, {}


def _disconnect_text(edit: dict, text: str, saved: dict) -> str:
    kind = edit["format"]
    if kind == "json":
        return _disconnect_json(edit, text, saved)
    for op in edit["ops"]:
        if kind == "toml":
            text = textedit.toml_remove_table(text, op[1])
        elif kind == "yaml":
            text = textedit.yaml_remove_child(text, op[1], op[2])
        elif kind == "env":
            text = textedit.env_remove(text, set(op[1]))
        elif kind == "owned" and text.startswith(textedit.MARK):
            text = ""
    return text


def _is_empty(kind: str, text: str) -> bool:
    if kind == "json" and text.strip():
        return textedit.json_load(text)[0] == {}
    return not text.strip()


# ---------------------------------------------------------------------------
# Plan and commit
# ---------------------------------------------------------------------------


def _plan(app: str, mode: str | None, home: str | Path | None, action: str) -> dict:
    root, spec, mode_id, mode_spec = _mode(app, mode, home)
    state_key = f"{app}/{mode_id}"
    saved = _state_load(root).get(state_key, {})
    items: list[dict] = []
    replaced: dict = {}
    for edit in mode_spec.get("edits", []):
        path: Path = edit["path"]
        raw, text, bom = _read(path)
        try:
            if action == "connect":
                new, taken = _connect_text(edit, text)
                replaced.update(taken)
            else:
                new = _disconnect_text(edit, text, saved) if raw is not None else text
            created_by_us = edit["format"] == "owned" or not backups_of(path)
            delete = (
                action == "disconnect"
                and raw is not None
                and new != text
                and created_by_us
                and _is_empty(edit["format"], new)
            )
        except EditError as exc:
            raise ConnectorError(f"{path}: {exc}; the file was left untouched") from exc
        items.append(
            {
                "path": path,
                "raw": raw,
                "old": text,
                "new": new,
                "bom": bom,
                "delete": delete,
                "changed": delete or new != text or (raw is None and action == "connect"),
            }
        )
    return {
        "root": root,
        "spec": spec,
        "mode_id": mode_id,
        "mode_spec": mode_spec,
        "state_key": state_key,
        "replaced": replaced,
        "items": items,
    }


def _commit(item: dict, backup: bool) -> Path | None:
    path: Path = item["path"]
    current = path.read_bytes() if path.is_file() else None
    if current != item["raw"]:
        raise ConnectorError(
            f"{path} changed while Apex was working; nothing was written to it, run the command again"
        )
    saved = _backup(path) if backup and current is not None else None
    if item["delete"]:
        path.unlink()
    else:
        # a file with the token is readable by its owner only
        _replace_file(path, (("\ufeff" if item["bom"] else "") + item["new"]).encode("utf-8"),
                      private=auth.TOKEN_RE.search(item["new"]) is not None)
    return saved


def _file_report(item: dict, backup: Path | None) -> dict:
    name = str(item["path"])
    return {
        "path": name,
        "changed": item["changed"],
        "deleted": item["delete"],
        "backup_path": str(backup) if backup else None,
        "diff": textedit.unified_diff(item["old"], "" if item["delete"] else item["new"], name)
        if item["changed"]
        else "",
    }


def _result(plan: dict, app: str, action: str, dry_run: bool, files: list[dict], message: str) -> dict:
    mode_spec = plan["mode_spec"]
    kind = mode_spec["kind"]
    first = files[0] if files else {}
    return {
        "ok": True,
        "app": app,
        "target": app,
        "mode": plan["mode_id"],
        "action": action,
        "kind": kind,
        "dry_run": dry_run,
        "changed": any(item["changed"] for item in files),
        "config_path": first.get("path"),
        "backup_path": first.get("backup_path"),
        "files": files,
        "diff": "".join(item["diff"] for item in files),
        "connected": (action == "connect") if kind == "file" else None,
        "message": message,
        "summary": mode_spec.get("summary", ""),
        "copy_paste": mode_spec.get("copy_paste"),
        "next_steps": list(mode_spec.get("next_steps", [])),
        "warnings": list(mode_spec.get("warnings", [])),
        "manual": mode_spec.get("manual"),
    }


def _apply(app: str, mode: str | None, home: str | Path | None, action: str, dry_run: bool) -> dict:
    if action == "connect" and not dry_run and auth.enabled():
        try:
            auth.token()    # the first connect can come before the first start of the gateway
        except auth.AuthError as exc:
            raise ConnectorError(str(exc)) from exc
    plan = _plan(app, mode, home, action)
    title = plan["spec"]["title"]
    if plan["mode_spec"]["kind"] == "copy-paste":
        where = plan["mode_spec"]["copy_paste"]["where"]
        text = (
            f"{title} is configured in its own UI; paste the values into: {where}"
            if action == "connect"
            else f"{title} is configured in its own UI; Apex wrote no file, remove the values there"
        )
        return _result(plan, app, action, dry_run, [], text)
    changed = [item for item in plan["items"] if item["changed"]]
    if dry_run:
        files = [_file_report(item, None) for item in plan["items"]]
        verb = "would change" if changed else "would change nothing in"
        names = ", ".join(str(item["path"]) for item in (changed or plan["items"]))
        return _result(plan, app, action, True, files, f"dry run: {verb} {names}")
    files = [
        _file_report(item, _commit(item, backup=action == "connect") if item["changed"] else None)
        for item in plan["items"]
    ]
    state = _state_load(plan["root"])
    if action == "connect" and plan["replaced"]:
        state[plan["state_key"]] = {**state.get(plan["state_key"], {}), **plan["replaced"]}
        _state_save(plan["root"], state)
    elif action == "disconnect" and plan["state_key"] in state:
        del state[plan["state_key"]]
        _state_save(plan["root"], state)
    primary = plan["items"][0]["path"]
    if not changed:
        text = (
            f"{title} is already connected at {primary}"
            if action == "connect"
            else "Apex settings not present, nothing to disconnect"
        )
    elif action == "connect":
        text = f"configured {title} at {primary}"
    else:
        text = f"removed Apex settings from {primary}"
    result = _result(plan, app, action, False, files, text)
    if action == "connect" and home is None:      # a test home looks at nothing outside it
        uses_mcp = "mcp" in str(result["summary"]).lower()
        result["warnings"] += [w for w in (gateway_warning(), mcp_warning() if uses_mcp else "") if w]
    return result


# ---------------------------------------------------------------------------
# Public v2 actions
# ---------------------------------------------------------------------------


def connect_app(
    app: str, mode: str | None = None, home: str | Path | None = None, dry_run: bool = False
) -> dict:
    """Merge Apex into an app's config (idempotent). ``dry_run`` returns the diff only."""
    return _apply(app, mode, home, "connect", dry_run)


def disconnect_app(
    app: str, mode: str | None = None, home: str | Path | None = None, dry_run: bool = False
) -> dict:
    """Remove only what connect added. Makes no backup: connect's backup stays the newest."""
    return _apply(app, mode, home, "disconnect", dry_run)


def _pick_backup(backups: list[Path], wanted: str | Path | None) -> Path:
    if wanted in (None, "newest"):
        return backups[-1]
    if wanted == "oldest":
        return backups[0]
    for candidate in backups:
        if str(wanted) in (candidate.name, str(candidate)):
            return candidate
    names = ", ".join(candidate.name for candidate in backups)
    raise ConnectorError(f"no such backup: {wanted} (available: {names})")


def restore_app(
    app: str,
    mode: str | None = None,
    home: str | Path | None = None,
    backup: str | Path | None = None,
    dry_run: bool = False,
) -> dict:
    """Put a backup back and prove it by SHA-256. ``backup``: newest, oldest or a name."""
    root, spec, mode_id, mode_spec = _mode(app, mode, home)
    edits = mode_spec.get("edits") or []
    if not edits:
        raise ConnectorError(f"{app}/{mode_id} is a copy-paste connector: there is no file to restore")
    path: Path = edits[0]["path"]
    available = backups_of(path)
    if not available:
        raise ConnectorError(f"no backup found for {app} next to {path}")
    chosen = _pick_backup(available, backup)
    digest = sha256_of(chosen)
    result = {
        "ok": True,
        "app": app,
        "target": app,
        "mode": mode_id,
        "action": "restore",
        "dry_run": dry_run,
        "config_path": str(path),
        "backup_path": str(chosen),
        "sha256": digest,
        "verified": False,
        "pre_restore_copy": None,
        "message": f"dry run: would restore {path} from {chosen} (sha256 {digest})",
    }
    if dry_run:
        return result
    if path.is_file() and sha256_of(path) != digest:
        safety = path.with_name(f"{path.name}.pre-restore.{_stamp()}")
        shutil.copy2(path, safety)
        result["pre_restore_copy"] = str(safety)
    _replace_file(path, chosen.read_bytes())
    if sha256_of(path) != digest:
        raise ConnectorError(f"restore of {path} failed verification: sha256 differs from {chosen}")
    for edit in edits[1:]:  # whole files connect created for this mode
        extra: Path = edit["path"]
        if edit["format"] == "owned" and extra.is_file() and _read(extra)[1].startswith(textedit.MARK):
            extra.unlink()
    state = _state_load(root)
    if state.pop(f"{app}/{mode_id}", None) is not None:
        _state_save(root, state)
    connected = status_app(app, mode_id, home)["connected"]
    return {
        **result,
        "verified": True,
        "connected": connected,
        "message": f"restored {path} from {chosen}; byte-for-byte verified, sha256 {digest}",
    }


def status_app(app: str, mode: str | None = None, home: str | Path | None = None) -> dict:
    """Per-mode status. ``connected`` is True when connect would change nothing."""
    _, spec, mode_id, mode_spec = _mode(app, mode, home)
    connected: bool | None = None
    partial = False
    error = None
    if mode_spec["kind"] == "file":
        try:
            connected = not any(item["changed"] for item in _plan(app, mode_id, home, "connect")["items"])
            if not connected:
                partial = any(item["changed"] for item in _plan(app, mode_id, home, "disconnect")["items"])
        except ConnectorError as exc:
            connected, error = False, str(exc)
    files = []
    for edit in mode_spec.get("edits", []):
        path: Path = edit["path"]
        files.append(
            {
                "path": str(path),
                "exists": path.is_file(),
                "format": edit["format"],
                "backups": [
                    {"path": str(item), "sha256": sha256_of(item), "bytes": item.stat().st_size}
                    for item in backups_of(path)
                ],
            }
        )
    backups = [backup["path"] for item in files for backup in item.get("backups", [])]
    return {
        "app": app,
        "target": app,
        "mode": mode_id,
        "title": mode_spec["title"],
        "kind": mode_spec["kind"],
        "protocol": mode_spec["protocol"],
        "subscription_safe": mode_spec["subscription_safe"],
        "opt_in": bool(mode_spec.get("opt_in")),
        "summary": mode_spec.get("summary", ""),
        "config_path": files[0]["path"] if files else None,
        "files": files,
        "backups": backups,
        "connected": connected,
        "partial": partial,
        "error": error,
        "copy_paste": mode_spec.get("copy_paste"),
    }


def app_info(app: str, home: str | Path | None = None) -> dict:
    """Everything a CLI or UI card needs for one app, all modes included."""
    _, spec, _, _ = _mode(app, None, home)
    modes = [status_app(app, mode_id, home) for mode_id in spec["modes"]]
    return {
        "app": app,
        "title": spec["title"],
        "frontier": spec["frontier"],
        "default_mode": spec["default_mode"],
        "hybrid_mode": spec["hybrid_mode"],
        "modes": modes,
        "connected_modes": [item["mode"] for item in modes if item["connected"]],
        "sources": apps.SOURCES.get(app, []),
        "unverified": apps.UNVERIFIED.get(app, []),
    }


def list_apps(home: str | Path | None = None) -> list[dict]:
    return [app_info(app, home) for app in app_ids()]


# ---------------------------------------------------------------------------
# Live probe
# ---------------------------------------------------------------------------

HttpClient = Callable[[str, str, dict, bytes, float], tuple[int, bytes]]
Spawn = Callable[[list, bytes, float], bytes]

_PING = [{"role": "user", "content": "ping"}]
_PROBES: dict[str, tuple[str, Callable[[str], dict], Callable[[dict], bool]]] = {
    "openai-responses": (
        "/v1/responses",
        lambda model: {"model": model, "input": "ping", "max_output_tokens": 16},
        lambda data: data.get("object") == "response" or "output" in data,
    ),
    "openai-chat": (
        "/v1/chat/completions",
        lambda model: {"model": model, "messages": _PING, "max_tokens": 1},
        lambda data: isinstance(data.get("choices"), list),
    ),
    "anthropic-messages": (
        "/v1/messages",
        lambda model: {"model": apps.CLAUDE_ALIAS, "max_tokens": 1, "messages": _PING},
        lambda data: data.get("type") == "message",
    ),
    "ollama": (
        "/api/chat",
        lambda model: {"model": model, "messages": _PING, "stream": False, "options": {"num_predict": 1}},
        lambda data: isinstance(data.get("message"), dict),
    ),
}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args):
        return None     # urllib would send the key to the new address


def _urllib_http(method: str, url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    direct = [urllib.request.ProxyHandler({})] if auth.is_loopback(url) else []
    try:
        with urllib.request.build_opener(_NoRedirect, *direct).open(request, timeout=timeout) as response:  # noqa: S310 - scheme checked
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _run_stdio(argv: list, stdin: bytes, timeout: float) -> bytes:
    return subprocess.run(argv, input=stdin, capture_output=True, timeout=timeout, check=False).stdout


def _probe_mcp(report: dict, spawn: Spawn | None, timeout: float) -> dict:
    command = apps.MCP_COMMAND if spawn else shutil.which(apps.MCP_COMMAND)
    report["url"] = f"stdio: {apps.MCP_COMMAND} {' '.join(apps.MCP_ARGS)}"
    if not command:
        return {**report, "error": f"'{apps.MCP_COMMAND}' is not on PATH, the app could not start the MCP server"}
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "apex-probe", "version": "1"},
        },
    }
    try:
        output = (spawn or _run_stdio)([command, *apps.MCP_ARGS], (json.dumps(request) + "\n").encode(), timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return {**report, "error": f"{type(exc).__name__}: {exc}"}
    report["reachable"] = bool(output.strip())
    try:
        reply = json.loads(output.decode("utf-8", "replace").strip().splitlines()[0])
        report["protocol_ok"] = "serverInfo" in reply["result"] or "protocolVersion" in reply["result"]
    except (ValueError, IndexError, KeyError, TypeError):
        report["protocol_ok"] = False
    if not report["protocol_ok"]:
        report["error"] = "no valid MCP initialize result from the server"
    return report


def probe(
    app: str,
    mode: str | None = None,
    base_url: str = apps.API_BASE,
    http: HttpClient | None = None,
    spawn: Spawn | None = None,
    timeout: float = PROBE_TIMEOUT_S,
) -> dict:
    """Send one minimal request in the protocol ``app`` will use.

    Returns reachable / protocol_ok / error. ``http`` and ``spawn`` are
    injectable; the defaults use urllib and a real ``apex mcp-server``.
    The Apex token goes only to an address on this computer; any other host gets the placeholder.
    """
    _, _, mode_id, mode_spec = _mode(app, mode, None)
    protocol = mode_spec["protocol"]
    report = {
        "app": app,
        "mode": mode_id,
        "protocol": protocol,
        "url": None,
        "reachable": False,
        "protocol_ok": False,
        "status": None,
        "error": None,
    }
    if protocol == "mcp-stdio":
        return _probe_mcp(report, spawn, timeout)
    if not base_url.startswith(("http://", "https://")):
        return {**report, "error": f"base URL must be http(s): {base_url}"}
    route, payload, accepts = _PROBES[protocol]
    report["url"] = base_url.rstrip("/") + route
    key = auth.token_for(base_url) or apps.LOCAL_KEY
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    if protocol == "anthropic-messages":
        headers = {**headers, "x-api-key": key, "anthropic-version": "2023-06-01"}
    body = json.dumps(payload(model_id())).encode("utf-8")
    try:
        status, raw = (http or _urllib_http)("POST", report["url"], headers, body, timeout)
    except (OSError, TimeoutError) as exc:
        return {**report, "error": f"{type(exc).__name__}: {exc}"}
    report.update(reachable=True, status=status)
    try:
        data = json.loads(raw.decode("utf-8", "replace"))
        report["protocol_ok"] = 200 <= status < 300 and isinstance(data, dict) and accepts(data)
    except ValueError:
        data = None
    if not report["protocol_ok"]:
        report["error"] = f"HTTP {status}: unexpected reply {raw[:200].decode('utf-8', 'replace')!r}"
    return report
