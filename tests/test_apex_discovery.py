"""Tests for the opt-in discovery wizard (apex_harness/discovery.py).

Every test points APEX_HOME at tmp_path, so no real user config is read.
The report may only carry key names: secret values never leave the file.
"""
from __future__ import annotations

import importlib
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex_harness import cli, connectors, discovery  # noqa: E402
import apex_harness.discovery as discovery_module  # noqa: E402  (explicit reload target)

SECRET = "sk-test-SECRET-0123456789"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("APEX_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def no_path_apps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide real PATH executables so app counts are deterministic."""
    monkeypatch.setattr(discovery.shutil, "which", lambda name: None)


class _Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _opencode_path(home: Path) -> Path:
    return home / ".config" / "opencode" / "opencode.json"


def test_scan_does_not_run_on_import(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("scan ran during import")

    monkeypatch.setattr(connectors, "home_root", boom)
    monkeypatch.setattr(discovery.shutil, "which", boom)

    importlib.reload(discovery_module)

    assert discovery_module.MODE_DETAIL  # module is usable after the reload


def test_scan_reports_key_names_never_secret_values(
    home: Path, no_path_apps: None
) -> None:
    _write_json(
        _opencode_path(home),
        {
            "model": "local",
            "apiKey": SECRET,
            "provider": {"apex": {"options": {"apiKey": SECRET}}},
        },
    )
    _write_json(home / ".claude" / "settings.json", {"env": {"ANTHROPIC_AUTH_TOKEN": SECRET}})
    before = _snapshot(home)

    report = discovery.scan()

    assert SECRET not in json.dumps(report)
    assert SECRET not in discovery.render_report(report)
    apps = {app["id"]: app for app in report["apps"]}
    assert apps["opencode"]["config_found"] is True
    assert apps["opencode"]["readable"] is True
    assert apps["opencode"]["keys"] == ["apiKey", "model", "provider"]
    assert apps["opencode"]["secret_keys"] == ["apiKey"]
    assert apps["claude"]["keys"] == ["env"]
    assert _snapshot(home) == before  # strictly read-only


def test_scan_single_app_recommends_customized(home: Path, no_path_apps: None) -> None:
    _write_json(_opencode_path(home), {"model": "local"})

    report = discovery.scan()

    assert report["mode"] == "customized"
    assert report["recommended"] == ["opencode"]
    assert "mcp_server" not in report


def test_scan_multiple_apps_recommends_chief_of_staff(
    home: Path, no_path_apps: None
) -> None:
    _write_json(_opencode_path(home), {})
    _write_json(home / ".claude" / "settings.json", {})

    report = discovery.scan()

    assert report["mode"] == "chief-of-staff"
    assert report["recommended"] == ["opencode", "claude"]
    assert report["mcp_server"] == {"command": "apex", "args": ["mcp-server"]}
    assert "Inverted MCP Swarm Server" in report["mode_detail"]


def test_scan_reports_path_executables(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        discovery.shutil,
        "which",
        lambda name: f"/fake/bin/{name}" if name == "codex" else None,
    )

    report = discovery.scan()

    assert report["executables"] == {
        "opencode": None,
        "claude": None,
        "codex": "/fake/bin/codex",
        "ollama": None,
    }
    assert report["found"] == ["codex"]
    assert report["recommended"] == []  # codex has no connector


def test_scan_unreadable_config_is_reported_not_raised(
    home: Path, no_path_apps: None
) -> None:
    path = home / ".hermes" / "config"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")

    report = discovery.scan()

    hermes = next(app for app in report["apps"] if app["id"] == "hermes")
    assert hermes["config_found"] is True
    assert hermes["readable"] is False
    assert hermes["keys"] == []


def test_wizard_dry_run_prints_and_writes_nothing(
    home: Path, no_path_apps: None, capsys: pytest.CaptureFixture
) -> None:
    _write_json(_opencode_path(home), {"model": "local", "apiKey": SECRET})
    before = _snapshot(home)

    assert cli.main(["wizard", "--dry-run"]) == 0

    out = capsys.readouterr().out
    assert "Apex discovery" in out
    assert "mode: customized" in out
    assert "connect opencode" in out
    assert "dry run: nothing written" in out
    assert SECRET not in out
    assert _snapshot(home) == before


def test_wizard_yes_connects_with_backup(
    home: Path, no_path_apps: None, capsys: pytest.CaptureFixture
) -> None:
    path = _opencode_path(home)
    _write_json(path, {"theme": "dark"})
    original = path.read_text(encoding="utf-8")

    assert cli.main(["wizard", "--yes"]) == 0

    backups = sorted(path.parent.glob(path.name + ".bak.*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == original
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["theme"] == "dark"
    assert data["provider"]["apex"]["options"]["baseURL"] == "http://127.0.0.1:8081/v1"
    # every write stayed under the tmp home
    assert all(item.is_relative_to(home) for item in home.rglob("*"))

    out = capsys.readouterr().out
    assert "connected opencode" in out
    assert "done: 1/1 connected" in out


def test_wizard_non_interactive_without_yes_writes_nothing(
    home: Path,
    no_path_apps: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    _write_json(_opencode_path(home), {"model": "local"})
    before = _snapshot(home)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    assert cli.main(["wizard"]) == 0

    out = capsys.readouterr().out
    assert "non-interactive shell" in out
    assert _snapshot(home) == before


def test_wizard_interactive_default_is_no(
    home: Path,
    no_path_apps: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    _write_json(_opencode_path(home), {"model": "local"})
    before = _snapshot(home)
    monkeypatch.setattr(sys, "stdin", _Tty(""))
    monkeypatch.setattr("builtins.input", lambda prompt="": "")

    assert cli.main(["wizard"]) == 0

    assert "no changes made" in capsys.readouterr().out
    assert _snapshot(home) == before


def test_wizard_interactive_accept_connects(
    home: Path,
    no_path_apps: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _opencode_path(home)
    _write_json(path, {"model": "local"})
    monkeypatch.setattr(sys, "stdin", _Tty(""))
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")

    assert cli.main(["wizard"]) == 0

    assert json.loads(path.read_text(encoding="utf-8"))["provider"]["apex"]


def test_normal_cli_call_does_not_scan(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(discovery, "scan", lambda *args, **kwargs: calls.append(1) or {})

    assert cli.main(["connectors", "list"]) == 0

    assert calls == []
