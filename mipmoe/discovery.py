"""Opt-in discovery of local coding harnesses plus the `mipmoe wizard`.

Nothing here runs at import time, and nothing is looked at without consent:

  * ``discover(consent)`` returns only an explanation unless ``consent`` is
    literally True. With consent it checks install locations (PATH
    executables, config directories) and whether each app's config already
    carries the MipMoE entries. It reports no other file content and never
    opens a credential store (.credentials.json, auth.json, .env);
  * ``wizard`` prints the explanation first and scans only after ``--yes``,
    ``--dry-run`` (read-only preview) or an interactive "y";
  * ``ONBOARDING_MODES`` and ``onboarding_plan`` describe the two onboarding
    choices ("Customized", "Chief-of-Staff Hybrid") as data for a CLI or UI.

``scan``/``render_report``/``plan_lines`` are the pre-v2 report (top-level
key names of each config). They are kept for existing callers and tests;
the wizard no longer uses them.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from mipmoe import connectors

# Config file (relative to the config root) and PATH executable per app.
APP_SPECS = (
    {
        "id": "opencode",
        "title": "OpenCode",
        "config": (".config", "opencode", "opencode.json"),
        "executable": "opencode",
        "connector": "opencode",
    },
    {
        "id": "claude",
        "title": "Claude Code",
        "config": (".claude", "settings.json"),
        "executable": "claude",
        "connector": "claude",
    },
    {
        "id": "antigravity",
        "title": "Antigravity (Gemini)",
        "config": (".gemini", "config", "mcp_config.json"),
        "executable": None,
        "connector": "antigravity",
    },
    {
        "id": "hermes",
        "title": "Hermes",
        "config": (".hermes", "config"),
        "executable": None,
        "connector": "hermes",
    },
    {
        "id": "openclaw",
        "title": "OpenClaw",
        "config": (".openclaw", "openclaw.json"),
        "executable": None,
        "connector": "openclaw",
    },
    {
        "id": "codex",
        "title": "Codex CLI",
        "config": None,
        "executable": "codex",
        "connector": None,
    },
    {
        "id": "ollama",
        "title": "Ollama",
        "config": None,
        "executable": "ollama",
        "connector": None,
    },
)

PATH_EXECUTABLES = tuple(
    spec["executable"] for spec in APP_SPECS if spec["executable"]
)

# A top-level key containing one of these is only ever noted as present.
SECRET_HINTS = ("token", "secret", "key", "password", "credential", "auth")

MODE_DETAIL = {
    "customized": "single app, tune MipMoE directly for it",
    "chief-of-staff": (
        "several apps, orchestrate them through the Inverted MCP Swarm Server "
        "(mipmoe mcp-server)"
    ),
}


def _looks_secret(name: str) -> bool:
    lowered = name.lower()
    return any(hint in lowered for hint in SECRET_HINTS)


def _read_keys(path: Path) -> tuple[list[str], list[str], bool]:
    """Return top-level key names, secret-looking names, and readability.

    Values are dropped as soon as the JSON is parsed: the report only ever
    carries key names.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return [], [], False
    if not isinstance(data, dict):
        return [], [], False
    keys = sorted(str(key) for key in data)
    return keys, [key for key in keys if _looks_secret(key)], True


def scan(root: str | Path | None = None) -> dict:
    """Read-only discovery report; call it explicitly, it never self-runs."""
    home = Path(root).expanduser() if root is not None else connectors.home_root()
    apps: list[dict] = []
    executables: dict[str, str | None] = {}

    for spec in APP_SPECS:
        config_path = home.joinpath(*spec["config"]) if spec["config"] else None
        config_found = bool(config_path and config_path.is_file())
        keys: list[str] = []
        secret_keys: list[str] = []
        readable = False
        if config_found:
            keys, secret_keys, readable = _read_keys(config_path)

        executable = None
        if spec["executable"]:
            executable = shutil.which(spec["executable"])
            executables[spec["executable"]] = executable

        apps.append(
            {
                "id": spec["id"],
                "title": spec["title"],
                "connector": spec["connector"],
                "config_path": str(config_path) if config_path else None,
                "config_found": config_found,
                "readable": readable,
                "keys": keys,
                "secret_keys": secret_keys,
                "executable": executable,
                "found": config_found or executable is not None,
            }
        )

    found = [app["id"] for app in apps if app["found"]]
    mode = "chief-of-staff" if len(found) > 1 else "customized"
    recommended = [
        app["connector"] for app in apps if app["found"] and app["connector"]
    ]
    report = {
        "home": str(home),
        "apps": apps,
        "executables": executables,
        "found": found,
        "summary": (
            f"{len(found)} app(s) found: {', '.join(found)}"
            if found
            else "no supported app found"
        ),
        "mode": mode,
        "mode_detail": MODE_DETAIL[mode],
        "recommended": recommended,
    }
    if mode == "chief-of-staff":
        report["mcp_server"] = {"command": "mipmoe", "args": ["mcp-server"]}
    return report


def render_report(report: dict) -> str:
    """Human-readable report; secret values can never appear, only names."""
    lines = [f"MipMoE discovery (home: {report['home']})"]
    for app in report["apps"]:
        mark = "FOUND" if app["found"] else "  -  "
        detail: list[str] = []
        if app["config_found"]:
            detail.append(f"config {app['config_path']}")
            if app["keys"]:
                shown = ", ".join(
                    f"{key} (secret)" if key in app["secret_keys"] else key
                    for key in app["keys"]
                )
                detail.append(f"keys: {shown}")
        if app["executable"]:
            detail.append(f"exe {app['executable']}")
        lines.append(f"  {mark} {app['id']:<12} {'; '.join(detail)}")
    lines.append(f"mode: {report['mode']} - {report['mode_detail']}")
    recommended = ", ".join(report["recommended"]) or "none"
    lines.append(f"recommended connectors: {recommended}")
    return "\n".join(lines)


def plan_lines(report: dict) -> list[str]:
    """What the wizard would connect, without touching anything."""
    if not report["recommended"]:
        return ["nothing to connect: no supported app config was found"]
    lines = [
        f"connect {target} -> {connectors.config_path(target)} (backup first)"
        for target in report["recommended"]
    ]
    if report["mode"] == "chief-of-staff":
        lines.append("register the MCP server: mipmoe mcp-server (Inverted MCP Swarm Server)")
    return lines


EXPLANATION = "\n".join(
    [
        "MipMoE discovery looks only at this machine and sends nothing anywhere. It checks:",
        "  - whether known apps are installed (their command on PATH, their config folder);",
        "  - whether each app's config file exists and already has the MipMoE entries.",
        "It never opens credential files (.credentials.json, auth.json, .env) and reports",
        "no setting other than MipMoE's own. Nothing is written without a second confirmation.",
    ]
)

ONBOARDING_MODES = (
    {
        "id": "customized",
        "title": "Customized",
        "description": (
            "Choose per app. Each app gets its recommended mode unless you pick another: "
            "local-first apps use MipMoE as their model provider, subscription apps get the "
            "MCP server."
        ),
        "per_app_choice": True,
    },
    {
        "id": "chief-of-staff",
        "title": "Chief-of-Staff Hybrid",
        "description": (
            "The frontier app (Claude Code, Codex, Antigravity, Cursor) stays the orchestrator "
            "on your own subscription or login and calls MipMoE through MCP "
            "(mipmoe mcp-server) for local sub-agent work. No login or token is touched."
        ),
        "per_app_choice": False,
    },
)


def discover(consent: bool, home: str | Path | None = None, which=None) -> dict:
    """Per-app install/connection report. Does nothing unless ``consent is True``."""
    base = {
        "consented": consent is True,
        "explanation": EXPLANATION,
        "onboarding_modes": list(ONBOARDING_MODES),
        "apps": [],
    }
    if consent is not True:
        return base
    which = which or shutil.which
    root, table = connectors.specs(home)
    apps: list[dict] = []
    for app in connectors.APP_IDS:
        spec = table[app]
        info = connectors.app_info(app, home)
        modes = {mode["mode"]: mode for mode in info["modes"]}
        executable = next((hit for name in spec["executables"] if (hit := which(name))), None)
        config_found = any(item["exists"] for mode in info["modes"] for item in mode["files"])
        installed = bool(executable) or config_found or any(Path(d).is_dir() for d in spec["dirs"])
        recommended = modes[spec["default_mode"]]
        apps.append(
            {
                "id": app,
                "title": spec["title"],
                "frontier": spec["frontier"],
                "installed": installed,
                "executable": executable,
                "config_path": recommended["config_path"],
                "config_found": config_found,
                "connected": bool(info["connected_modes"]),
                "connected_modes": info["connected_modes"],
                "recommended_mode": spec["default_mode"],
                "recommended_kind": recommended["kind"],
                "hybrid_mode": spec["hybrid_mode"],
                "modes": [
                    {key: mode[key] for key in ("mode", "title", "kind", "subscription_safe", "opt_in")}
                    for mode in info["modes"]
                ],
            }
        )
    installed_frontier = [app["id"] for app in apps if app["installed"] and app["frontier"]]
    return {
        **base,
        "home": str(root),
        "apps": apps,
        "installed": [app["id"] for app in apps if app["installed"]],
        "recommended_onboarding": "chief-of-staff" if installed_frontier else "customized",
    }


def onboarding_plan(
    report: dict, onboarding: str | None = None, choices: dict[str, str] | None = None
) -> list[dict]:
    """Steps for the installed apps under one onboarding mode. Touches nothing."""
    onboarding = onboarding or report.get("recommended_onboarding", "customized")
    if onboarding not in {mode["id"] for mode in ONBOARDING_MODES}:
        raise ValueError(f"unknown onboarding mode: {onboarding}")
    steps: list[dict] = []
    for app in report.get("apps", []):
        if not app["installed"]:
            continue
        mode = app["recommended_mode"]
        if onboarding == "chief-of-staff" and app["frontier"] and app["hybrid_mode"]:
            mode = app["hybrid_mode"]
        mode = (choices or {}).get(app["id"], mode)
        status = connectors.status_app(app["id"], mode, report.get("home"))
        steps.append(
            {
                "app": app["id"],
                "title": app["title"],
                "mode": mode,
                "kind": status["kind"],
                "config_path": status["config_path"],
                "already_connected": bool(status["connected"]),
            }
        )
    return steps


def render_discovery(report: dict) -> str:
    lines = [f"MipMoE discovery (home: {report['home']})"]
    for app in report["apps"]:
        mark = "FOUND" if app["installed"] else "  -  "
        state = f"connected ({', '.join(app['connected_modes'])})" if app["connected"] else "not connected"
        where = app["config_path"] or "copy-paste settings"
        lines.append(
            f"  {mark} {app['id']:<12} {state}; recommended: {app['recommended_mode']} -> {where}"
        )
    return "\n".join(lines)


def _interactive() -> bool:
    return bool(getattr(sys.stdin, "isatty", lambda: False)())


def _yes(question: str) -> bool:
    return input(question).strip().lower() in ("y", "yes")


def _run_step(step: dict, root: str | Path | None, out) -> bool:
    try:
        result = connectors.connect_app(step["app"], step["mode"], root)
    except connectors.ConnectorError as exc:
        print(f"error {step['app']}: {exc}", file=out)
        return False
    if result["kind"] == "copy-paste":
        paste = result["copy_paste"]
        print(f"connected {step['app']}: paste into {paste['where']}", file=out)
        for name, value in paste["settings"].items():
            print(f"    {name}: {value}", file=out)
        if paste.get("snippet"):
            print(paste["snippet"], file=out)
        return True
    backup = result.get("backup_path") or "no backup (new file or no change)"
    print(f"connected {step['app']}: {result['config_path']} (backup: {backup})", file=out)
    for line in result["next_steps"]:
        print(f"    next: {line}", file=out)
    return True


def wizard(
    yes: bool = False,
    dry_run: bool = False,
    root: str | Path | None = None,
    stream=None,
    onboarding: str | None = None,
) -> int:
    """Explain, scan only with consent, then connect only after a second consent."""
    out = stream or sys.stdout
    print(EXPLANATION, file=out)
    if not (yes or dry_run):
        if not _interactive():
            print(
                "non-interactive shell: nothing scanned or written; rerun with --dry-run "
                "to preview or --yes to connect",
                file=out,
            )
            return 0
        if not _yes("Look for installed apps now? [y/N] "):
            print("no changes made", file=out)
            return 0

    report = discover(True, root)
    print(render_discovery(report), file=out)
    chosen = onboarding or report["recommended_onboarding"]
    title = next(mode["title"] for mode in ONBOARDING_MODES if mode["id"] == chosen)
    steps = onboarding_plan(report, chosen)
    print(f"mode: {chosen} - {title}", file=out)
    print("plan:", file=out)
    if not steps:
        print("  nothing to connect: no supported app was found", file=out)
    for step in steps:
        target = step["config_path"] or "copy-paste settings"
        print(f"  connect {step['app']} [{step['mode']}] -> {target} (backup first)", file=out)

    if dry_run:
        for step in steps:
            try:
                diff = connectors.connect_app(step["app"], step["mode"], root, dry_run=True)["diff"]
            except connectors.ConnectorError as exc:
                diff = f"error {step['app']}: {exc}\n"
            print(diff, file=out, end="")
        print("dry run: nothing written", file=out)
        return 0
    if not steps:
        return 0
    if not yes and not _yes("Apply this plan? [y/N] "):
        print("no changes made", file=out)
        return 0

    connected = sum(_run_step(step, root, out) for step in steps)
    print(f"done: {connected}/{len(steps)} connected", file=out)
    return 0 if connected == len(steps) else 1
