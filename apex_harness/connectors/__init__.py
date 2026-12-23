"""Local harness connectors: point coding tools at the Apex server, reversibly.

Two surfaces live here.

v2 (use this): ``APP_IDS``, ``list_apps``, ``app_info``, ``status_app``,
``connect_app``, ``disconnect_app``, ``restore_app`` and ``probe``. Every
function takes an injectable config root (``home=``) and a ``mode``; see
``apex_harness.connectors.apps`` for the per-app table and its sources.

Legacy (frozen): ``CONNECTOR_IDS``, ``connect``, ``disconnect``, ``restore``,
``status``, ``list_connectors``. These keep the pre-v2 behaviour that
tests/test_apex_connectors.py pins, including three things v2 fixes:
``claude`` defaults to the base-URL mode, ``hermes`` writes JSON to
~/.hermes/config and ``openclaw`` writes keys OpenClaw's validator rejects.

Safety: the config root is APEX_HOME when set, else the real user home.
Tests always set APEX_HOME or pass ``home=`` so no real config is touched.
"""
from __future__ import annotations

from pathlib import Path

from .apps import API_BASE, CLAUDE_ALIAS, CLAUDE_FAST_ALIAS, OPENAI_BASE, SOURCES, UNVERIFIED
from .core import (
    CONTEXT_LENGTH,
    REGISTRY_PATH,
    ConnectorError,
    app_ids,
    app_info,
    apps_with_key,
    connect_app,
    context_length,
    disconnect_app,
    home_root,
    list_apps,
    model_id,
    probe,
    restore_app,
    specs,
    status_app,
)

APP_IDS = app_ids()

# Legacy target -> (v2 app, mode). Do not extend: new apps are v2 only.
_LEGACY = {
    "opencode": ("opencode", "provider"),
    "claude": ("claude", "base-url"),
    "antigravity": ("antigravity", "mcp"),
    "openai-ide": ("openai", "env-file"),
    "hermes": ("hermes-legacy", "json"),
    "openclaw": ("openclaw-legacy", "json"),
}
CONNECTOR_IDS = tuple(_LEGACY)


def _legacy(target: str) -> tuple[str, str]:
    if target not in _LEGACY:
        raise ConnectorError(
            f"unknown connector: {target} (choose from {', '.join(CONNECTOR_IDS)})"
        )
    return _LEGACY[target]


def config_path(target: str) -> Path:
    return Path(status(target)["config_path"])


def status(target: str) -> dict:
    app, mode = _legacy(target)
    info = status_app(app, mode)
    primary = info["files"][0]
    return {
        "target": target,
        "title": specs()[1][app]["title"],
        "guide": info["summary"],
        "format": primary["format"],
        "config_path": primary["path"],
        "connected": bool(info["connected"]),
        "backups": [item["path"] for item in primary["backups"]],
    }


def list_connectors() -> list[dict]:
    return [status(target) for target in CONNECTOR_IDS]


def connect(target: str) -> dict:
    """Legacy: merge Apex settings into a harness config, backing it up first."""
    return {**connect_app(*_legacy(target)), "target": target}


def disconnect(target: str) -> dict:
    """Legacy: remove only the Apex keys; unrelated user settings stay untouched."""
    return {**disconnect_app(*_legacy(target)), "target": target}


def restore(target: str) -> dict:
    """Legacy: put the newest <file>.bak.<timestamp> back (byte for byte)."""
    return {**restore_app(*_legacy(target)), "target": target}


__all__ = [
    "API_BASE",
    "APP_IDS",
    "CLAUDE_ALIAS",
    "CLAUDE_FAST_ALIAS",
    "CONNECTOR_IDS",
    "CONTEXT_LENGTH",
    "ConnectorError",
    "OPENAI_BASE",
    "REGISTRY_PATH",
    "SOURCES",
    "UNVERIFIED",
    "app_info",
    "apps_with_key",
    "config_path",
    "connect",
    "connect_app",
    "context_length",
    "disconnect",
    "disconnect_app",
    "home_root",
    "list_apps",
    "list_connectors",
    "model_id",
    "probe",
    "restore",
    "restore_app",
    "status",
    "status_app",
]
