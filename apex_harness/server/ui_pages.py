"""Apex Control Center: server-rendered pages plus the JSON/POST endpoints they use.

Plain Python string builders (no template engine, no CDN, no inline script or
style), so the pages are CSP-clean and testable through ``TestClient``. CSS and
JS live in ``ui_static/``. Everything shown is read from the real stores
(registry, governance log, vault db, jobs db, connector configs); a missing
store renders as an explicit empty state, never as sample data.

Mutations (connector connect/disconnect/restore, job approval) refuse requests
that did not come from this page in a browser (see ``_human_gate``), and the
page asks for a second, explicit confirmation before any config is written.
"""
from __future__ import annotations

import asyncio
import html
import json
import os
import sqlite3
from collections import deque
from contextlib import closing
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from .. import offline
from .. import registry as registry_file
from ..connectors import core as conn_core
from ..daemon import profiles as serve_profiles
from ..governance.enforce import log_path
from ..governance.enforce import mode as governance_mode
from ..governance.policy import KNOWN_ACTIONS, Manifest, PolicyStore
from ..governance.provenance import verify_chain
from ..mcp_tools.jobs.gate import ApprovalRequired, approve
from ..mcp_tools.jobs.tracker import Tracker
from ..vault.store import default_dir as vault_dir

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = ROOT / "registry" / "models.json"
STATIC_DIR = Path(__file__).resolve().parent / "ui_static"
ICONS_PATH = STATIC_DIR / "icons.json"
STATIC_TYPES = {
    "control.css": "text/css", "control.js": "text/javascript", "markdown.js": "text/javascript",
    "chat.js": "text/javascript", "browser.js": "text/javascript", "swarm.js": "text/javascript",
    "app.css": "text/css", "app.js": "text/javascript", "hub.js": "text/javascript", "theme.js": "text/javascript",
    "sites.js": "text/javascript", "apex-connect.js": "text/javascript",
}
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'"
)
NAV = (
    ("Chat", "/ui/chat", "chat", "chat"),
    ("Swarm", "/ui/swarm", "swarm", "swarm"),
    ("Overview", "/ui/", "hub", "overview"),
    ("Models", "/ui/models", "models", "models"),
    ("Telemetry", "/ui/telemetry", "telemetry", "telemetry"),
    ("Provenance", "/ui/provenance", "provenance", "provenance"),
    ("Vault", "/ui/vault", "vault", "vault"),
    ("Jobs", "/ui/jobs", "jobs", "jobs"),
    ("Connectors", "/ui/connectors", "connectors", "plug"),
    ("Back to Apex", "/app", "app", "chat"),
)
LOOPBACK_NAMES = frozenset({"127.0.0.1", "localhost", "[::1]", "::1"})
APP_ACTIONS = ("connect", "disconnect", "restore", "test")
# Stable DOM ids kept from the earlier connector page.
CARD_ALIAS = {"openai": "openai-ide"}
APP_ICONS = {
    "claude": "app-claude", "codex": "app-codex", "hermes": "app-hermes", "openclaw": "app-openclaw", "opencode": "app-opencode",
    "antigravity": "app-antigravity", "cursor": "app-cursor", "cline": "app-cline", "roo": "app-roo", "pi": "app-pi",
    "ollama": "app-ollama", "openai": "app-openai", "anthropic": "app-anthropic", "dsh": "plug",
}
PRIMARY_APPS = ("claude", "codex", "hermes", "openclaw", "opencode", "antigravity", "cursor", "cline", "ollama")
HIGH_RISK_NOTE = "delete_weights, submit_external and spend can never be allowed by a manifest."
CLOSED_JOB_STATUSES = ("submitted_dry_run", "rejected")
MAX_LOG_ROWS = 25
MAX_VAULT_ROWS = 500

router = APIRouter()


class Raw(str):
    """Marks a string as already-escaped HTML."""


def _load_icons() -> dict[str, str]:
    return json.loads(ICONS_PATH.read_text(encoding="utf-8"))


ICONS = _load_icons()


def icon(name: str) -> Raw:
    """Decorative inline SVG referencing the page sprite; always sits beside a text label."""
    if name not in ICONS:
        raise KeyError(f"no such icon: {name}")
    return Raw(f'<svg class="ic" aria-hidden="true" focusable="false"><use href="#i-{name}"/></svg>')


def sprite() -> str:
    symbols = "".join(f'<symbol id="i-{name}" viewBox="0 0 24 24">{body}</symbol>' for name, body in sorted(ICONS.items()))
    return f'<svg class="sprite" aria-hidden="true" focusable="false" width="0" height="0">{symbols}</svg>'


def _e(value) -> str:
    return html.escape(str(value), quote=True)


def _c(value) -> str:
    return value if isinstance(value, Raw) else _e(value)


def home_dir() -> str:
    return str(conn_core.home_root())


def display_path(value) -> str:
    """Show paths under the connector home as ``~`` and under the repo as ``<repo>``.

    Keeps usernames and machine-specific locations out of pages and screenshots;
    the real path is still what the API returns and what is written to disk.
    """
    text = str(value)
    for base, label in ((home_dir(), "~"), (str(ROOT), "<repo>")):
        if len(base) < 4:
            continue
        for variant in {base, base.replace("\\", "/"), base.replace("\\", "\\\\")}:
            text = text.replace(variant, label)
    return text


def _badge(text: str, tone: str = "", ico: str = "") -> Raw:
    mark = icon(ico) if ico else ""
    return Raw(f'<span class="badge {tone}">{mark}{_e(text)}</span>')


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------


def layout(title: str, active: str, body: str, lede: str = "", scripts: tuple[str, ...] = (), actions: str = "", compact: bool = False) -> str:
    """One page. `actions` is HTML for the right side of the title band; `compact` keeps the band low on working pages."""
    current = ' aria-current="page"'
    nav = "".join(
        f'<a href="{href}"{current if key == active else ""}>{icon(ico)}<span>{label}</span></a>'
        for label, href, key, ico in NAV
    )
    lede_html = f"<p>{_e(lede)}</p>" if lede else ""
    actions_html = f'<div class="actions">{actions}</div>' if actions else ""
    script_tags = "\n".join(f'<script src="/ui/static/{name}" defer></script>' for name in ("control.js", *scripts))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{CSP}">
<title>{_e(title)} | Apex Control Center</title>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="/ui/static/control.css">
{script_tags}
</head>
<body>
{sprite()}
<a class="skip" href="#main">Skip to content</a>
<aside class="rail">
  <div class="brand"><b>Apex</b><span>Control Center</span></div>
  <button type="button" class="menu" popovertarget="nav">{icon("menu")}Menu</button>
  <nav id="nav" popover aria-label="Sections">{nav}</nav>
  <footer>Bound to <span class="mono">127.0.0.1</span>. Nothing on these pages leaves this machine.</footer>
</aside>
<main id="main" data-home="{_e(home_dir())}">
<div class="pagehead{" compact" if compact else ""}"><div><h1>{_e(title)}</h1>{lede_html}</div>{actions_html}</div>
{body}
</main>
</body>
</html>"""


def _panel(idx: str, title: str, inner: str, aside: str = "", pid: str = "", hidden: bool = False) -> str:
    """One titled section; `idx` only makes the heading id unique on the page."""
    ident = f' id="{pid}"' if pid else ""
    aside_html = f'<span class="aside">{_e(aside)}</span>' if aside else ""
    return (
        f'<section class="panel"{ident}{" hidden" if hidden else ""} aria-labelledby="h-{idx}"><header>'
        f'<h2 id="h-{idx}">{_e(title)}</h2>{aside_html}</header>{inner}</section>'
    )


def _readout(label: str, value: str, sub: str = "", tone: str = "", meter: float | None = None, small: bool = False) -> str:
    gauge = f'<meter min="0" max="100" low="60" high="85" optimum="0" value="{meter:.1f}"></meter>' if meter is not None else ""
    tone_class = (f" {tone}" if tone else "") + (" small" if small else "")
    return (
        f'<div class="readout"><dt>{_e(label)}</dt><dd><span class="num{tone_class}">{_e(value)}</span>'
        f'<span class="why">{_e(sub)}</span>{gauge}</dd></div>'
    )


def _live_readout(key: str, label: str, unit: str, tag: str = "", meter: str = "") -> str:
    tag_html = f'<span class="tag">{_e(tag)}</span>' if tag else ""
    gauge = f'<meter data-meter="{meter}" min="0" max="100" low="60" high="85" optimum="0" value="0"></meter>' if meter else ""
    return (
        f'<div class="readout"><dt>{_e(label)}{tag_html}</dt><dd><span class="num nodata" data-f="{key}">-</span>'
        f'<span class="unit">{_e(unit)}</span><span class="why" data-why="{key}">loading</span>{gauge}</dd></div>'
    )


def _table(caption: str, headers: list[str], rows: list[list], cls: str = "", numeric: tuple[int, ...] = ()) -> str:
    def num(i: int) -> str:
        return ' class="num"' if i in numeric else ""

    body = "".join(
        '<tr role="row">' + "".join(f'<td role="cell" data-l="{_e(headers[i])}"{num(i)}>{_c(cell)}</td>' for i, cell in enumerate(row)) + "</tr>"
        for row in rows
    )
    return _table_shell(caption, headers, body, cls, numeric)


def _table_shell(caption: str, headers: list[str], body: str, cls: str = "", numeric: tuple[int, ...] = ()) -> str:
    """Phones show each row as a labelled block (CSS `display: block`), so the roles state what the elements still are."""
    head = "".join(f'<th scope="col" role="columnheader"{" class=num" if i in numeric else ""}>{_e(h)}</th>' for i, h in enumerate(headers))
    return (
        f'<div class="tablewrap"><table role="table" class="{cls}"><caption>{_e(caption)}</caption>'
        f'<thead role="rowgroup"><tr role="row">{head}</tr></thead><tbody role="rowgroup">{body}</tbody></table></div>'
    )


def _warn(inner_html: str) -> str:
    return f'<div class="warnbox">{icon("alert")}<div>{inner_html}</div></div>'


def _empty(title: str, detail: str) -> str:
    return f'<div class="empty">{icon("info")}<div><b>{_e(title)}</b><br>{_e(detail)}</div></div>'


# ---------------------------------------------------------------------------
# model hub (registry)
# ---------------------------------------------------------------------------


def load_registry() -> dict:
    try:
        return registry_file.load(REGISTRY_PATH)
    except (OSError, ValueError):
        return {}


def fit_for(variant: dict, rule: dict, vram_gib: int) -> tuple[str, str]:
    """(class, basis) for a VRAM size: the registry's stated fit, else its own rule on the stated size."""
    stated = (variant.get("fit") or {}).get(f"{vram_gib}gb")
    if stated:
        return str(stated.get("class", "unknown")), str(stated.get("basis", "estimate"))
    size = variant.get("size_bytes")
    if not isinstance(size, int):
        return "unknown", "no size stated"
    gib = size / 2**30
    if gib * float(rule.get("headroom", 1.15)) <= vram_gib:
        return "full-gpu", "estimate"
    if gib <= vram_gib + float(rule.get("ram_for_weights_gib", 12)):
        return "gpu+ram", "estimate"
    return "ssd-paged", "estimate"


def _fit_badge(cls: str, basis: str) -> Raw:
    tone = {"full-gpu": "ok", "gpu+ram": "warn", "ssd-paged": "err"}.get(cls, "")
    return Raw(f'<span class="badge {tone}">{_e(cls)}</span> <span class="hash">{_e(basis)}</span>')


def _size_text(variant: dict) -> str:
    size = variant.get("size_bytes")
    return f"{size / 2**30:.2f}\u00a0GiB" if isinstance(size, int) else "not stated"


def _variant_rows(variants: list[dict], rule: dict) -> list[list]:
    rows = []
    for variant in variants:
        status = (variant.get("verified") or {}).get("status", "unverified")
        rows.append([
            variant.get("name", "?"),
            _size_text(variant),
            _badge("local copy", "ok", "check") if variant.get("local") else "not downloaded",
            _fit_badge(*fit_for(variant, rule, 4)),
            _fit_badge(*fit_for(variant, rule, 6)),
            _badge(status, "ok" if status == "verified" else "warn", "check" if status == "verified" else "alert"),
        ])
    return rows


def _speed_text(entry: dict) -> str:
    speed = entry.get("speed") or {}
    if speed.get("measured"):
        text = f"measured {speed.get('tok_s')} tok/s"
        return f"{text} - {speed['source']}" if speed.get("source") else text
    return "not measured"


def _fmt_context(value) -> str:
    return f"{value:,} tokens" if isinstance(value, int) and value > 0 else "unknown"


def _model_block(entry: dict, rule: dict, uncensored: bool = False) -> str:
    variants = entry.get("variants") or []
    speed = "no Apex speed measurement" if uncensored else _speed_text(entry)
    note = "" if uncensored else (entry.get("speed") or {}).get("note", "")
    table = (
        _table(f"Variants of {entry.get('name', '')}", ["Variant", "Size", "On disk", "4 GB VRAM", "6 GB VRAM", "Source check"], _variant_rows(variants, rule))
        if variants
        else _empty("No verified file listed", "The registry has no repo, size or hash for this entry yet.")
    )
    ctx = "" if uncensored else f"<span>context: {_e(_fmt_context(entry.get('context_length')))}</span>"
    method = f"<span>{_e(entry['method'])}</span>" if entry.get("method") else ""
    return (
        f'<article class="model"><div class="head"><h3>{_e(entry.get("name", ""))}</h3>'
        f'<span class="id">{_e(entry.get("id", ""))}</span></div>'
        f'<p class="meta"><span>{_e(entry.get("repo") or "no repo listed")}</span>{ctx}{method}<span>speed: {_e(speed)}</span></p>'
        f'{f"<p class=note>{_e(note)}</p>" if note else ""}{table}</article>'
    )


def adapter_state() -> dict:
    root = Path(os.environ.get("APEX_WORK_DIR", ".apex_work")) / "adapters" / "state.json"
    try:
        data = json.loads(root.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _adapter_rows(adapters: list[dict]) -> list[list]:
    state = adapter_state()
    rows = []
    for item in adapters:
        enabled = bool((state.get(item.get("id"), {}) or {}).get("enabled"))
        compatible = item.get("compatible_with_local_base")
        size = (item.get("file") or {}).get("size_bytes")
        switch = Raw(f'<span class="switch{" on" if enabled else ""}"><i></i>{"on" if enabled else "off"}</span>')
        rows.append([
            Raw(f"{_e(item.get('name', ''))}<br><span class=hash>{_e(item.get('repo', ''))}</span>"),
            f"{size / 2**20:.0f}\u00a0MiB" if isinstance(size, int) else "not stated",
            _badge("matches local base", "ok", "check") if compatible else _badge("does not match local base", "err", "x"),
            switch,
            Raw(f'<span class="note small">{_e(item.get("compat_note", ""))}</span>'),
        ])
    return rows


def render_models(models: list[dict], registry: dict) -> str:
    return layout("Model hub", "models", _model_hub(models, registry), "Standard and uncensored builds with 4 GB and 6 GB VRAM fit, computed from the sizes the registry states.")


def _model_hub(models: list[dict], registry: dict) -> str:
    rule = registry.get("fit_rule") or {}
    standard = "".join(_model_block(entry, rule) for entry in models)
    unc = registry.get("uncensored") or {}
    unc_blocks = "".join(_model_block(entry, rule, True) for entry in unc.get("entries", []))
    adapters = (registry.get("adapters") or {}).get("entries", [])
    adapter_html = (
        _table("LoRA adapters (state read from the work dir, nothing is toggled here)", ["Adapter", "Size", "Base quant", "State", "Note"], _adapter_rows(adapters))
        + '<p class="note small">Toggling needs a running llama-server and the adapter file: '
        "<code>apex workflow adapter enable &lt;id&gt;</code>. No adapter is enabled from this page.</p>"
        if adapters
        else _empty("No adapters in the registry", "registry/models.json has no adapters entry.")
    )
    fit_note = _e(rule.get("summary") or "Fit hints are estimates from file size.")
    return (
        _panel("01", "Standard builds", f'<p class="note">{fit_note} "benchmark" means a recorded run on that VRAM size.</p>{standard}', f"{len(models)} models", "models")
        + _panel(
            "02",
            "Uncensored builds",
            _warn(_e(unc.get("note", "Abliterated community builds. Safety filtering is reduced: review outputs.")))
            + f"{unc_blocks or _empty('None listed', 'No uncensored entries in the registry.')}{adapter_html}",
            "", "uncensored",
        )
    )


# ---------------------------------------------------------------------------
# overview, telemetry
# ---------------------------------------------------------------------------


def _tokenomics_panel() -> str:
    def group(title: str, *cells: str, cls: str = "readouts") -> str:
        return f'<h3 class="grouplabel">{_e(title)}</h3><dl class="{cls}">{"".join(cells)}</dl>'

    groups = (
        group("Throughput through this gateway",
              _live_readout("single", "Single stream", "tok/s"), _live_readout("swarm", "Swarm aggregate", "tok/s"),
              _live_readout("ttft", "Time to first token", "s"), _live_readout("abt", "Active bytes / token", "GB", "ESTIMATE"),
              _live_readout("cache", "Prefix cache hit", "%"), cls="readouts lead")
        + group("Host pressure",
                _live_readout("vram", "VRAM used", "MiB", meter="vram"), _live_readout("spill", "Shared GPU spill", "MiB"),
                _live_readout("ram", "RAM used", "GiB", meter="ram"), _live_readout("pagefile", "Pagefile used", "GiB"),
                _live_readout("temp", "GPU temperature", "C"))
        + group("Estimate", _live_readout("saved", "Cloud cost avoided", "USD", "ESTIMATE ONLY"))
    )
    inner = (
        f'<div id="tokenomics" data-endpoint="/metrics/tokenomics"><noscript><div class="empty">Live readouts need JavaScript. '
        'The same data is at <code>/metrics/tokenomics</code>.</div></noscript>'
        f'{groups}'
        '<p class="note small" data-estimate-label></p>'
        '<p class="note small">Rates come from requests that passed through this gateway and the usage the backend reported. '
        "Single stream and swarm aggregate are never mixed. A dash means no data yet, not zero.</p>"
        '<p class="note small" role="status" data-status></p><p class="stamp" data-stamp></p></div>'
    )
    return _panel("01", "Tokenomics", inner, "live, 4 s refresh")


def render_hub(models: list[dict], home, api_base: str) -> str:
    endpoint = (
        '<dl class="readouts">'
        + _readout("API base", api_base, "OpenAI /v1/chat/completions, /v1/responses; Anthropic /v1/messages; Ollama /api/*", small=True)
        + _readout("Config root", display_path(home), "home directory for connector configs; APEX_HOME overrides it", small=True)
        + _readout("Registry models", str(len(models)), "from registry/models.json, speeds shown exactly as recorded")
        + "</dl>"
    )
    rows = [[Raw(f"<b>{_e(m.get('name', ''))}</b>"), Raw(f'<span class="hash">{_e(m.get("id", ""))}</span>'), m.get("repo") or "no repo listed",
             _fmt_context(m.get("context_length")), _speed_text(m)] for m in models]
    registry_panel = _panel("02", "Model registry", _table("From registry/models.json; speeds are shown exactly as recorded", ["Model", "ID", "Repo", "Context", "Speed"], rows)
                            + '<p class="note small">Variants, fit badges, uncensored builds and adapters: <a href="/ui/models">Models</a>.</p>', f"{len(models)} models")
    body = _tokenomics_panel() + registry_panel + _panel("03", "Endpoint", endpoint)
    return layout("Overview", "hub", body, "Measured rates, host pressure and the model registry. Nothing here is a projection.")


def render_telemetry(data: dict) -> str:
    backend = data.get("backend") or {}
    server = data.get("server") or {}
    disk = data.get("disk") or {}
    hardware = data.get("hardware")
    reachable = bool(backend.get("reachable"))
    detail = f"{backend.get('url', '')} - " + (f"HTTP {backend.get('status_code')}" if reachable else str(backend.get("detail", "unreachable")))
    cells = [
        _readout("Backend", "reachable" if reachable else "unreachable", detail, "" if reachable else "err"),
        _readout("Server", str(server.get("status", "?")), f"uptime {server.get('uptime_sec', 0)} s - pid {server.get('pid', '?')} - python {server.get('python', '?')}"),
        _readout("Disk", f"{disk.get('free_gb', 0)} GB free", f"of {disk.get('total_gb', 0)} GB"),
    ]
    if isinstance(hardware, dict):
        total = float(hardware.get("ram_total_gb") or 0)
        free = float(hardware.get("ram_available_gb") or 0)
        used = round(100 * (1 - free / total), 1) if total else 0.0
        cells.append(_readout("RAM", f"{used}% used", f"{free} GB available of {total} GB", meter=used))
        cells.append(_readout("GPU", hardware.get("gpu_name") or "CPU only", f"{hardware.get('gpu_vendor', '?')} - VRAM {hardware.get('vram_free_mb', 0)}/{hardware.get('vram_total_mb') or 0} MB free"))
        cells.append(_readout("Recommended", hardware.get("recommended_model", "?"), f"ctx {hardware.get('recommended_ctx')} - moe cache {hardware.get('recommended_moe_cache_mib')} MiB - cpu share {hardware.get('recommended_cpu_share')}"))
    else:
        cells.append(_readout("Hardware", "unavailable", str(data.get("hardware_error") or "probe did not run"), "warn"))
    cells.append(_readout("Registry", display_path(server.get("registry", "?")), f"APEX_HOME={display_path(server.get('apex_home', '?'))}"))
    raw = f'<details class="rawjson"><summary>Raw JSON</summary><pre class="raw">{_e(display_path(json.dumps(data, indent=2)))}</pre></details>'
    return layout("Telemetry", "telemetry", _panel("01", "Host and backend", f'<dl class="readouts">{"".join(cells)}</dl>{raw}'), "Backend reachability and host resources, probed on each load.")


# ---------------------------------------------------------------------------
# chat and swarm (the scripts in ui_static fill these shells)
# ---------------------------------------------------------------------------


def _needs_js(what: str) -> str:
    return f'<noscript><div class="empty"><div>{_e(what)}</div></div></noscript>'


def workspace() -> Path | None:
    """The folder that the agent on the Chat page works in. It comes from the computer, never from a request."""
    text = os.environ.get("APEX_WORKSPACE", "").strip()
    folder = Path(text).expanduser().resolve() if text else None
    return folder if folder and folder.is_dir() else None


def _render_agent(folder: Path, actions: str) -> str:
    body = (
        '<div class="chat" id="chat" data-agent="/ui/api/agent"><div class="stage">'
        f'{_needs_js("The chat needs JavaScript.")}'
        f'<p class="note small">The agent works in <span class="mono">{_e(display_path(folder))}</span>. '
        'Each change and each command waits for your approval. '
        f'{"Private mode is on: Apex connects to this computer only. " if offline.on() else ""}'
        'It reads text, PDF, Word, Excel and PowerPoint files, not scanned pages. '
        'Check each answer against the page that it cites. Answers are not legal advice.</p>'
        '<div class="transcript" id="chat-log" role="region" aria-label="Conversation"></div>'
        '<div id="chat-approve" aria-live="assertive"></div>'
        '<p class="note small sr" id="chat-status" role="status"></p>'
        '<form class="composer" id="chat-form"><label for="chat-input">Goal, or a message to the agent while it works</label>'
        '<ul class="chips" id="chat-files" aria-label="Attached files"></ul><div class="field">'
        f'<button type="button" id="chat-attach" title="Or drag files onto this page">{icon("plus")}Attach</button>'
        '<input type="file" id="chat-file" multiple hidden>'
        '<textarea id="chat-input" rows="1" placeholder="What do you want done? You can drag files here." autocomplete="off"></textarea>'
        f'<button type="submit" class="primary" id="chat-send">{icon("send")}Send</button>'
        f'<button type="button" class="danger" id="chat-stop" hidden>{icon("stop")}Stop</button></div>'
        '<label for="chat-check">Check command (optional): it must pass before the work counts as done</label>'
        '<input type="text" id="chat-check" placeholder="python -m pytest -q" autocomplete="off" spellcheck="false"></form></div>'
        '<div class="side"><details class="saved" id="chat-saved" open><summary>Past chats</summary><ol></ol></details>'
        '<details class="saved" open><summary>Tasks</summary><ol class="steps" id="chat-tasks"></ol></details></div></div>'
    )
    return layout("Chat", "chat", body, "Give the model on this computer a goal.", ("markdown.js", "chat.js"), actions, compact=True)


def render_chat() -> str:
    actions = f'<button type="button" id="chat-new">{icon("plus")}New chat</button>'
    folder = workspace()
    if folder:
        return _render_agent(folder, actions)
    body = (
        '<div class="chat" id="chat" data-endpoint="/v1/chat/completions"><div class="stage">'
        f'{_needs_js("The chat needs JavaScript. The same model answers at /v1/chat/completions.")}'
        '<div class="transcript" id="chat-log" role="region" aria-label="Conversation"></div>'
        '<p class="note small sr" id="chat-status" role="status"></p>'
        '<form class="composer" id="chat-form"><label for="chat-input">Message to the local model</label><div class="field">'
        '<textarea id="chat-input" rows="1" placeholder="Write a message" autocomplete="off"></textarea>'
        f'<button type="submit" class="primary" id="chat-send">{icon("send")}Send</button>'
        f'<button type="button" class="danger" id="chat-stop" hidden>{icon("stop")}Stop</button></div></form></div>'
        '<details class="saved" id="chat-saved"><summary>Saved chats</summary><ol></ol>'
        '<p class="note small">Chats are kept only in this browser, on this computer.</p>'
        f'<button type="button" class="quiet" id="chat-clear">{icon("trash")}Clear all chats</button><div class="out"></div></details></div>'
    )
    lede = "Talk to the model on this computer. To let it work on your files, start with Start-Apex.cmd (or apex ui --workspace FOLDER)."
    return layout("Chat", "chat", body, lede, ("markdown.js", "chat.js"), actions, compact=True)


def _mode_select(ident: str, label: str) -> str:
    options = "".join(f'<option value="{_e(name)}"{" selected" if name == "fast" else ""}>{_e(name)}</option>' for name in sorted(serve_profiles.MODES))
    return f'<label for="{ident}">{_e(label)} <select id="{ident}">{options}</select></label>'


def render_swarm() -> str:
    form = (
        '<form class="goal" id="swarm-form">'
        '<div class="wide"><label for="swarm-goal">Goal</label><textarea id="swarm-goal" rows="3" required placeholder="What must be true when the work is done"></textarea></div>'
        '<div><label for="swarm-folder">Project folder on this computer</label><input type="text" id="swarm-folder" class="mono" required autocomplete="off" spellcheck="false"></div>'
        '<div><label for="swarm-check">Check command (may be empty)</label><input type="text" id="swarm-check" class="mono" autocomplete="off" spellcheck="false" aria-describedby="swarm-check-help">'
        '<p class="note small" id="swarm-check-help">This command runs on this computer, in a copy of the folder. Read it before you start.</p></div>'
        f'<details class="wide"><summary>Model presets</summary><div class="controls">{_mode_select("swarm-planner-mode", "Planner")}{_mode_select("swarm-worker-mode", "Workers")}</div></details>'
        f'<div class="wide controls"><button type="submit" class="primary" id="swarm-start">{icon("swarm")}Start</button>'
        f'<button type="button" class="danger" id="swarm-stop" hidden>{icon("stop")}Stop</button></div></form>'
    )
    phases = "".join(f'<li data-phase="{key}">{label}</li>' for key, label in (("planning", "Plan"), ("working", "Work"), ("reviewing", "Review"), ("done", "Done")))
    planner = (
        '<div class="planner" id="swarm-planner"><div class="top"><p class="now" data-s="state">Idle</p>'
        f'<ol class="phases" aria-label="Phases">{phases}</ol></div><p class="what" data-s="what">No run yet.</p>'
        '<dl class="readouts" data-s="numbers" hidden><div class="readout"><dt>Time</dt><dd><span class="num" data-s="elapsed">-</span></dd></div>'
        '<div class="readout"><dt data-s="speed-label">Speed</dt><dd><span class="num" data-s="speed">-</span><span class="unit">tok/s</span></dd></div>'
        '<div class="readout"><dt>Model preset in use</dt><dd><span class="num small" data-s="model">-</span></dd></div>'
        '<div class="readout"><dt>Check</dt><dd><span class="num small" data-s="check">-</span></dd></div></dl></div>'
        '<ol class="lanes" id="swarm-lanes" aria-label="Active workers"></ol>'
    )
    body = (
        '<div id="swarm" data-endpoint="/ui/api/swarm">'
        f'{_needs_js("This page needs JavaScript. The state of a run is at /ui/api/swarm.")}<div id="swarm-notice" aria-live="polite"></div>'
        + _panel("goal", "New run", form)
        + '<p class="note small sr" id="swarm-status" role="status"></p>'
        + _panel("planner", "Planner", planner)
        + '<div class="split">' + _panel("tasks", "Tasks", '<ol class="tasks" id="swarm-tasks"></ol>', pid="swarm-tasks-panel", hidden=True)
        + _panel("log", "Log", '<ol class="log" id="swarm-log" tabindex="0" aria-label="Log of the run"></ol>', pid="swarm-log-panel", hidden=True) + "</div>"
        + _panel("report", "Report", '<div class="report prose" id="swarm-report"></div>', pid="swarm-report-panel", hidden=True)
        + _panel("diff", "Changes", '<pre class="diff" id="swarm-diff" tabindex="0" aria-label="Diff"></pre>'
                 f'<button type="button" class="primary" id="swarm-apply" hidden>{icon("check")}Apply to the folder</button>'
                 '<div class="out" id="swarm-apply-out" aria-live="polite"></div>', pid="swarm-diff-panel", hidden=True)
        + "</div>"
    )
    return layout("Swarm", "swarm", body, "A planner splits a goal into tasks and workers do them on a copy. Your folder changes only when you apply the result.", ("markdown.js", "swarm.js"))


# ---------------------------------------------------------------------------
# provenance and permissions
# ---------------------------------------------------------------------------


def _tail_records(path: Path, count: int) -> list[dict]:
    rows: deque[dict] = deque(maxlen=count)
    try:
        with path.open("rb") as handle:
            for line in handle:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        return []
    return list(reversed(rows))


def provenance_view() -> dict:
    store = PolicyStore()
    path = log_path(store.root)
    exists = path.is_file()
    chain = verify_chain(path) if exists else {"ok": None, "records": 0, "error": None, "line": None}
    manifests: list[dict] = []
    for file in sorted((store.root / "manifests").glob("*.json")) if (store.root / "manifests").is_dir() else []:
        try:
            manifest = Manifest.from_dict(json.loads(file.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            manifests.append({"agent_id": file.stem, "error": str(exc)})
            continue
        decisions = {action: manifest.decide(action).allowed for action in KNOWN_ACTIONS}
        manifests.append({**manifest.to_dict(), "decisions": decisions})
    return {
        "mode": governance_mode(), "log_path": str(path), "log_exists": exists, "chain": chain,
        "manifests": manifests, "records": _tail_records(path, MAX_LOG_ROWS) if exists else [],
        "known_actions": list(KNOWN_ACTIONS),
    }


def _chain_verdict(view: dict) -> str:
    chain = view["chain"]
    if not view["log_exists"]:
        return (
            f'<div class="verdict">{icon("clock")}<span class="state">NO LOG</span><span class="detail">No provenance log exists yet, so nothing has been '
            f'enforced. Mode <b>{_e(view["mode"])}</b>. Expected at <span class="mono">{_e(display_path(view["log_path"]))}</span>.</span></div>'
        )
    if chain["ok"]:
        return (
            f'<div class="verdict ok">{icon("shield-check")}<span class="state">CHAIN INTACT</span><span class="detail">{chain["records"]} records verified by '
            f'<code>verify_chain()</code>: SHA-256 links and head anchor match. Mode <b>{_e(view["mode"])}</b>. '
            f'<span class="mono">{_e(display_path(view["log_path"]))}</span></span></div>'
        )
    where = f" at line {chain['line']}" if chain.get("line") else ""
    return (
        f'<div class="verdict bad">{icon("shield-alert")}<span class="state">CHAIN BROKEN</span><span class="detail">{_e(chain["error"])}{where}. '
        f'{chain["records"]} records verified before the break. Tamper-evident only: a rewrite of both log and anchor is not detected.</span></div>'
    )


def _manifest_section(view: dict) -> str:
    manifests = view["manifests"]
    if not manifests:
        return _empty("No agent manifests", f"Anonymous traffic is not enforced until a manifest exists (mode {view['mode']}). Add one with `apex governance policy-add`.")
    actions = view["known_actions"]
    rows = []
    for item in manifests:
        if "error" in item:
            rows.append([item["agent_id"], Raw(_badge("invalid manifest", "err", "alert")), *[""] * len(actions)])
            continue
        cells = [_badge("allow", "ok", "check") if item["decisions"][a] else _badge("deny", "err", "x") for a in actions]
        rows.append([Raw(f"<b>{_e(item['agent_id'])}</b><br><span class=hash>for {_e(item['delegating_user_id'])}: {_e(item['task'] or 'no task text')}</span>"), *cells])
    table = _table("Effective decision per action (deny wins, everything unlisted is denied)", ["Agent", *actions], rows, "matrix")
    return table + f'<p class="note small">{_e(HIGH_RISK_NOTE)}</p>'


def _record_rows(records: list[dict]) -> list[list]:
    rows = []
    for rec in records:
        allowed = rec.get("decision") == "allow"
        rows.append([
            rec.get("seq", ""), str(rec.get("ts", ""))[:19].replace("T", " "), rec.get("agent_id", ""), rec.get("action", ""),
            _badge(str(rec.get("decision", "?")), "ok" if allowed else "err", "check" if allowed else "x"), rec.get("tool") or rec.get("endpoint") or "",
            Raw(f'<span class="hash">{_e(str(rec.get("hash", ""))[:12])}</span>'),
        ])
    return rows


def render_provenance(view: dict) -> str:
    log_part = (
        _table(f"Newest {MAX_LOG_ROWS} records, newest first (bodies are hashed, not stored)", ["Seq", "UTC time", "Agent", "Action", "Decision", "Tool / endpoint", "Hash"], _record_rows(view["records"]), numeric=(0,))
        if view["records"]
        else _empty("No records yet", "Records appear when a request names an agent or a manifest exists.")
    )
    body = (
        _panel("01", "Log integrity", _chain_verdict(view), f"mode {view['mode']}")
        + _panel("02", "Scoped permissions", _manifest_section(view), f"{len(view['manifests'])} manifest(s)")
        + _panel("03", "Provenance log", log_part)
    )
    return layout("Agent provenance", "provenance", body, "Who asked for what, what policy decided, and whether the record has been altered.")


# ---------------------------------------------------------------------------
# vault and jobs (read-only sqlite views)
# ---------------------------------------------------------------------------


def _ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


def vault_view() -> dict:
    path = vault_dir() / "vault.db"
    if not path.is_file():
        return {"present": False, "path": str(path), "counts": {}, "docs": []}
    try:
        with closing(_ro(path)) as db:
            counts = {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("docs", "chunks", "symbols", "facts")}
            counts["vectors"] = db.execute("SELECT COUNT(*) FROM chunks WHERE vec IS NOT NULL").fetchone()[0]
            docs = [
                {"path": r[0], "kind": r[1], "sha256": r[2], "chunks": r[3], "facts": r[4]}
                for r in db.execute(
                    "SELECT d.path, d.kind, d.sha256, (SELECT COUNT(*) FROM chunks c WHERE c.doc_id=d.id), "
                    "(SELECT COUNT(*) FROM facts f WHERE f.doc_id=d.id) FROM docs d ORDER BY d.path LIMIT ?", (MAX_VAULT_ROWS,))
            ]
    except sqlite3.Error as exc:
        return {"present": True, "path": str(path), "counts": {}, "docs": [], "error": str(exc)}
    return {"present": True, "path": str(path), "counts": counts, "docs": docs, "bytes": path.stat().st_size}


def render_vault(view: dict) -> str:
    where = f'<p class="note small">SQLite file <span class="mono">{_e(display_path(view["path"]))}</span>. The vault package opens no sockets; ingest with <code>apex vault ingest &lt;path&gt;</code>.</p>'
    if not view["present"]:
        inner = _empty("No vault yet", "Nothing has been ingested. Run `apex vault ingest <file or folder>`; sources never leave this machine.") + where
    elif view.get("error"):
        inner = _warn(f'The vault database could not be read: {_e(view["error"])}') + where
    else:
        counts = view["counts"]
        cells = "".join(_readout(label, f"{counts[key]:,}", hint) for key, label, hint in (
            ("docs", "Sources", "files ingested"), ("chunks", "Chunks", "retrieval units"), ("symbols", "Symbols", "code names indexed"),
            ("facts", "Facts", "citable lines"), ("vectors", "Vectors", "0 means BM25 and symbol search only")))
        rows = [[display_path(d["path"]), d["kind"], Raw(f'<span class="hash">{_e(str(d["sha256"])[:12])}</span>'), d["chunks"], d["facts"]] for d in view["docs"]]
        table = _table(f"Ingested sources (first {MAX_VAULT_ROWS})", ["Path", "Kind", "SHA-256", "Chunks", "Facts"], rows, numeric=(3, 4)) if rows else _empty("Vault is empty", "The database exists but holds no sources.")
        inner = f'<dl class="readouts">{cells}</dl><br>{table}{where}'
    return layout("Personal vault", "vault", _panel("01", "Ingested sources", inner, "local only"), "Your own documents and code, indexed on this machine for retrieval and CV fact citation.")


def jobs_view() -> dict:
    path = vault_dir() / "jobs.db"
    if not path.is_file():
        return {"present": False, "path": str(path), "jobs": []}
    jobs: list[dict] = []
    try:
        with closing(_ro(path)) as db:
            for jid, company, title, score, status, url in db.execute("SELECT id, company, title, score, status, url FROM jobs ORDER BY id"):
                cv = db.execute("SELECT sha256 FROM cvs WHERE job_id=? ORDER BY id DESC LIMIT 1", (jid,)).fetchone()
                sha = cv[0] if cv else None
                appr = db.execute(
                    "SELECT approved_by, created FROM approvals WHERE job_id=? AND cv_sha256=? AND consumed=0 ORDER BY id DESC LIMIT 1", (jid, sha)).fetchone() if sha else None
                queue = "closed" if status in CLOSED_JOB_STATUSES else "approved" if appr else "pending" if sha else "no_cv"
                jobs.append({"id": jid, "company": company, "title": title, "score": score, "status": status, "url": url, "cv_sha256": sha,
                             "queue": queue, "approved_by": appr[0] if appr else None, "approved_at": appr[1] if appr else None})
    except sqlite3.Error as exc:
        return {"present": True, "path": str(path), "jobs": [], "error": str(exc)}
    return {"present": True, "path": str(path), "jobs": jobs}


def _pending_row(job: dict) -> str:
    score = f"{job['score']:.2f}" if isinstance(job["score"], (int, float)) else "no score"
    return (
        f'<tr role="row" data-job="{job["id"]}" data-cv="{_e(job["cv_sha256"])}"><td role="cell" data-l="ID" class="num">{job["id"]}</td>'
        f'<td role="cell" data-l="Job"><b>{_e(job["company"])}</b><br>{_e(job["title"])}</td><td role="cell" data-l="Match" class="num">{_e(score)}</td>'
        f'<td role="cell" data-l="CV SHA-256"><span class="hash">{_e(job["cv_sha256"][:16])}</span></td>'
        f'<td role="cell" data-l="Approval"><div class="apprrow"><label>Approved by <input type="text" name="approved_by" autocomplete="name" size="14"></label>'
        f'<button type="button" class="primary" data-approve>{icon("approve")}Approve CV</button></div><div class="out" role="status" aria-live="polite"></div></td></tr>'
    )


def render_jobs(view: dict) -> str:
    safeguard = _warn(
        "Approving records that <b>you</b> accept this exact CV for submission. Nothing is sent from this page: the only "
        "submitter is a dry run that writes an outbox file, an approval is spent on use, and editing the CV voids it. An agent identity can never approve."
    )
    if not view["present"]:
        inner = safeguard + _empty("No job database yet", f"Add a job with `apex jobs add`. Expected at {display_path(view['path'])}.")
    elif view.get("error"):
        inner = safeguard + _warn(f'The jobs database could not be read: {_e(view["error"])}')
    else:
        jobs = view["jobs"]
        pending = [j for j in jobs if j["queue"] == "pending"]
        if pending:
            queue = _table_shell("Awaiting human approval", ["ID", "Job", "Match", "CV SHA-256", "Approval"], "".join(_pending_row(j) for j in pending), numeric=(0, 2))
        else:
            queue = _empty("Nothing awaiting approval", "A job appears here once it has a drafted CV and no live approval.")
        rest = [[j["id"], f"{j['company']}: {j['title']}", j["status"], _badge("approved by " + str(j["approved_by"]), "ok", "check") if j["queue"] == "approved" else {"no_cv": "no CV drafted", "closed": "closed"}.get(j["queue"], "")] for j in jobs if j["queue"] != "pending"]
        other = _table("Other jobs", ["ID", "Job", "Status", "Queue"], rest, numeric=(0,)) if rest else ""
        inner = safeguard + queue + "<br>" + other
    return layout("Job pipeline", "jobs", _panel("01", "Approval queue", inner, "nothing is ever sent"), "Drafted applications wait here for a person to approve the exact CV.")


# ---------------------------------------------------------------------------
# connectors
# ---------------------------------------------------------------------------


def _mode_block(info: dict, mode: dict, visible: bool) -> str:
    state = "partial" if mode["partial"] else "connected" if mode["connected"] else "idle"
    label = "copy-paste" if mode["connected"] is None else "partial" if mode["partial"] else "connected" if mode["connected"] else "not connected"
    tone = "ok" if mode["connected"] else "warn" if mode["partial"] else ""
    newest = mode["backups"][-1] if mode["backups"] else None
    flags = ""
    if mode["opt_in"]:
        flags += " " + _badge("opt-in", "acc")
    if not mode["subscription_safe"]:
        flags += " " + _badge("not subscription safe", "warn")
    cp = mode.get("copy_paste")
    paste = ""
    if cp:
        rows = [[k, Raw(f'<span class="mono">{_e(v)}</span>')] for k, v in (cp.get("settings") or {}).items()]
        paste = f'<p class="note small">Paste into: {_e(cp.get("where", ""))}. {_e(cp.get("note") or "")}</p>' + (_table("Values to paste", ["Setting", "Value"], rows) if rows else "")
    where = f'<div class="where">{_e(display_path(mode["config_path"]))}</div>' if mode["config_path"] else '<div class="where">no file: configured in the app itself</div>'
    hidden = "" if visible else " hidden"
    return (
        f'<div class="modeinfo" data-mode="{_e(mode["mode"])}" data-state="{state}" data-kind="{_e(mode["kind"])}"{hidden}>'
        f'<div class="top"><span><span class="badge {tone}" data-badge>{label}</span>{flags}</span></div>{where}'
        f'<p class="sum">{_e(mode["summary"])}</p>{paste}'
        f'<div class="bak" data-bak>{_e("newest .bak: " + display_path(newest)) if newest else "no .bak yet"}</div></div>'
    )


def _conn_card(info: dict) -> str:
    app = info["app"]
    default = next((m for m in info["modes"] if m["mode"] == info["default_mode"]), info["modes"][0])
    options = "".join(f'<option value="{_e(m["mode"])}"{" selected" if m is default else ""}>{_e(m["title"])}</option>' for m in info["modes"])
    select = f'<select name="mode" aria-label="{_e(info["title"])} mode">{options}</select>' if len(info["modes"]) > 1 else ""
    blocks = "".join(_mode_block(info, m, m is default) for m in info["modes"])
    state = "partial" if default["partial"] else "connected" if default["connected"] else "idle"
    return (
        f'<article class="conn" id="card-{_e(CARD_ALIAS.get(app, app))}" data-app="{_e(app)}" data-state="{state}" data-kind="{_e(default["kind"])}">'
        f'<div class="top"><h3>{icon(APP_ICONS.get(app, "plug"))}{_e(info["title"])}</h3><span class="id mono">{_e(app)}</span></div>{blocks}'
        f'<div class="controls">{select}'
        f'<button type="button" class="primary" data-action="connect" data-file-only>{icon("connect")}Connect</button>'
        f'<button type="button" data-action="test" title="Sends one 1-token request in this app\'s protocol to the local gateway">{icon("test")}Test</button>'
        f'<button type="button" data-action="disconnect" data-file-only>{icon("disconnect")}Disconnect</button>'
        f'<button type="button" data-action="restore" data-file-only>{icon("restore")}Restore</button></div>'
        '<div class="out" role="status" aria-live="polite"></div></article>'
    )


def render_connectors(apps: list[dict]) -> str:
    by_id = {a["app"]: a for a in apps}
    primary = [by_id[a] for a in PRIMARY_APPS if a in by_id]
    other = [a for a in apps if a["app"] not in PRIMARY_APPS]
    intro = (
        '<p class="note">Connect writes only Apex keys, after saving a timestamped <code>.bak</code>. Restore puts a backup back and proves it by SHA-256. '
        "Every write shows a preview and needs a second click. Test sends one 1-token request to the local gateway on 127.0.0.1:8081, so it reports "
        "unreachable until <code>apex serve-api</code> and a backend are running.</p>"
    )
    groups = (
        f'<div class="conn-group"><h3>Agents and IDEs</h3><div class="conns">{"".join(_conn_card(a) for a in primary)}</div></div>'
        + (f'<div class="conn-group"><h3>Other clients</h3><div class="conns">{"".join(_conn_card(a) for a in other)}</div></div>' if other else "")
    )
    return layout("Connectors", "connectors", _panel("01", "Harness connectors", intro + groups, f"{len(apps)} apps"), "Point coding agents and IDEs at the local gateway, reversibly.")


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------


def _page(markup: str) -> HTMLResponse:
    return HTMLResponse(markup, headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY", "Content-Security-Policy": "frame-ancestors 'none'"})


@router.get("/ui/static/{name}")
async def ui_static(name: str):
    kind = STATIC_TYPES.get(name)
    if kind is None:
        return JSONResponse(status_code=404, content={"ok": False, "error": "no such asset"})
    return FileResponse(STATIC_DIR / name, media_type=kind, headers={"Cache-Control": "no-cache"})


@router.get("/ui/chat", response_class=HTMLResponse)
async def ui_chat() -> HTMLResponse:
    return _page(render_chat())


@router.get("/ui/swarm", response_class=HTMLResponse)
async def ui_swarm() -> HTMLResponse:
    return _page(render_swarm())


@router.get("/ui/models", response_class=HTMLResponse)
async def ui_models() -> HTMLResponse:
    registry = load_registry()
    return _page(render_models(registry.get("models", []), registry))


@router.get("/ui/provenance", response_class=HTMLResponse)
async def ui_provenance() -> HTMLResponse:
    return _page(render_provenance(provenance_view()))


@router.get("/ui/vault", response_class=HTMLResponse)
async def ui_vault() -> HTMLResponse:
    return _page(render_vault(vault_view()))


@router.get("/ui/jobs", response_class=HTMLResponse)
async def ui_jobs() -> HTMLResponse:
    return _page(render_jobs(jobs_view()))


@router.get("/ui/api/provenance")
async def ui_api_provenance() -> JSONResponse:
    return JSONResponse(provenance_view())


@router.get("/ui/api/vault")
async def ui_api_vault() -> JSONResponse:
    return JSONResponse(vault_view())


@router.get("/ui/api/jobs")
async def ui_api_jobs() -> JSONResponse:
    return JSONResponse(jobs_view())


@router.get("/ui/api/modelhub")
async def ui_api_modelhub() -> JSONResponse:
    registry = load_registry()
    rule = registry.get("fit_rule") or {}
    def fits(entries):
        return [{"id": e.get("id"), "variants": [{"name": v.get("name"), "size_bytes": v.get("size_bytes"), "local": bool(v.get("local")),
                 "fit_4gb": fit_for(v, rule, 4), "fit_6gb": fit_for(v, rule, 6)} for v in e.get("variants", [])]} for e in entries]
    return JSONResponse({
        "models": fits(registry.get("models", [])), "uncensored": fits((registry.get("uncensored") or {}).get("entries", [])),
        "adapters": [{"id": a.get("id"), "compatible_with_local_base": a.get("compatible_with_local_base"),
                      "enabled": bool((adapter_state().get(a.get("id"), {}) or {}).get("enabled"))} for a in (registry.get("adapters") or {}).get("entries", [])],
    })


@router.get("/ui/api/apps")
async def ui_api_apps() -> JSONResponse:
    return JSONResponse({"apps": conn_core.list_apps()})


def _human_gate(request: Request) -> JSONResponse | None:
    """Speed bump, not isolation: mutations must come from a browser on this page.

    A local process can still forge the headers; the hard guarantees are the
    confirm step, the .bak, and governance denying agents `submit_external`.
    """
    host = request.headers.get("host", "")
    name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
    refusal = None
    if name not in LOOPBACK_NAMES:
        refusal = f"host {host!r} is not a loopback name"
    elif request.headers.get("x-apex-agent-id"):
        refusal = "agent identities cannot use this endpoint"
    elif request.headers.get("sec-fetch-site") != "same-origin":
        refusal = "send this request from the Control Center page in a browser"
    return JSONResponse(status_code=403, content={"ok": False, "error": refusal}) if refusal else None


async def _body(request: Request) -> dict:
    try:
        data = await request.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


@router.post("/ui/api/apps/{app}/{action}")
async def ui_app_action(app: str, action: str, request: Request) -> JSONResponse:
    if app not in conn_core.app_ids() or action not in APP_ACTIONS:
        return JSONResponse(status_code=404, content={"ok": False, "error": f"unknown connector or action: {app}/{action}"})
    denied = _human_gate(request)
    if denied:
        return denied
    body = await _body(request)
    mode = body.get("mode") or None
    try:
        if action == "test":
            return JSONResponse(await asyncio.to_thread(conn_core.probe, app, mode))
        run = {"connect": conn_core.connect_app, "disconnect": conn_core.disconnect_app, "restore": conn_core.restore_app}[action]
        if body.get("confirm") is not True:
            preview = await asyncio.to_thread(run, app, mode, dry_run=True)
            return JSONResponse(status_code=409, content={**preview, "ok": False, "confirm_required": True,
                                                          "error": "confirmation required: resend with confirm=true"})
        result = await asyncio.to_thread(run, app, mode)
    except conn_core.ConnectorError as exc:
        return JSONResponse(status_code=400, content={"ok": False, "app": app, "action": action, "error": str(exc)})
    return JSONResponse({**result, "status": conn_core.status_app(app, result.get("mode"))})


@router.post("/ui/api/jobs/{job_id}/approve")
async def ui_job_approve(job_id: int, request: Request) -> JSONResponse:
    denied = _human_gate(request)
    if denied:
        return denied
    body = await _body(request)
    name = str(body.get("approved_by") or "").strip()
    path = vault_dir() / "jobs.db"
    if not path.is_file():
        return JSONResponse(status_code=404, content={"ok": False, "error": "no job database"})
    if not name:
        return JSONResponse(status_code=400, content={"ok": False, "error": "approved_by is required: an approval records who approved"})
    tracker = Tracker(path)
    try:
        cv = tracker.latest_cv(job_id)
        if cv is None:
            return JSONResponse(status_code=409, content={"ok": False, "error": f"job {job_id} has no CV to approve"})
        if body.get("cv_sha256") != cv["sha256"]:
            return JSONResponse(status_code=409, content={"ok": False, "error": "the CV changed since this page loaded; reload and review it again"})
        approval = approve(tracker, job_id, name)
    except ApprovalRequired as exc:
        return JSONResponse(status_code=409, content={"ok": False, "error": str(exc)})
    finally:
        tracker.close()
    return JSONResponse({"ok": True, "job_id": job_id, "approval_id": approval, "approved_by": name, "sent": False,
                         "note": "Nothing was sent. Submission is a separate dry-run step."})
