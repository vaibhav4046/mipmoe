"""Opt-in discovery and onboarding: temporary homes only, consent always explicit."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from apex_harness import connectors, discovery

SECRET = "SENTINEL-do-not-leak"
CREDENTIAL_NAMES = {".credentials.json", "auth.json", ".env"}


def _no_which(_name: str) -> None:
    return None


def _forbidden(*_args, **_kwargs):
    raise AssertionError("discovery looked at the machine without consent")


def _fake_home(home: Path) -> Path:
    """An opencode config with a key, plus Claude/Codex dirs holding credential files."""
    opencode = home / ".config" / "opencode"
    opencode.mkdir(parents=True)
    (opencode / "opencode.json").write_text(
        json.dumps({"theme": "dark", "provider": {"x": {"options": {"apiKey": SECRET}}}}), encoding="utf-8"
    )
    for folder, name in ((".claude", ".credentials.json"), (".codex", "auth.json"), (".codex", ".env")):
        (home / folder).mkdir(exist_ok=True)
        (home / folder / name).write_text(json.dumps({"token": SECRET}), encoding="utf-8")
    return home


def _tree(home: Path) -> dict[str, bytes]:
    return {str(p.relative_to(home)): p.read_bytes() for p in sorted(home.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("consent", [False, None, 0, "yes", 1])
def test_discover_does_nothing_without_explicit_true(tmp_path: Path, monkeypatch, consent) -> None:
    monkeypatch.setattr(connectors, "specs", _forbidden)
    monkeypatch.setattr(connectors, "app_info", _forbidden)

    report = discovery.discover(consent, tmp_path, which=_forbidden)

    assert report["consented"] is False and report["apps"] == []
    assert "never opens credential files" in report["explanation"]
    assert [mode["id"] for mode in report["onboarding_modes"]] == ["customized", "chief-of-staff"]


def test_discover_reports_install_path_connection_and_recommended_mode(tmp_path: Path) -> None:
    home = _fake_home(tmp_path)

    report = discovery.discover(True, home, which=lambda name: "/bin/cursor" if name == "cursor" else None)

    apps = {app["id"]: app for app in report["apps"]}
    assert set(apps) == set(connectors.APP_IDS)
    assert report["consented"] is True and report["home"] == str(home)
    assert apps["opencode"]["installed"] and apps["opencode"]["config_found"]
    assert apps["opencode"]["config_path"] == str(home / ".config" / "opencode" / "opencode.json")
    assert apps["opencode"]["recommended_mode"] == "provider" and apps["opencode"]["connected"] is False
    assert apps["claude"]["installed"] and apps["claude"]["recommended_mode"] == "mcp"
    assert apps["claude"]["config_path"] == str(home / ".claude.json")
    assert apps["codex"]["installed"] and apps["codex"]["hybrid_mode"] == "mcp"
    assert apps["cursor"]["installed"] and apps["cursor"]["executable"] == "/bin/cursor"
    assert not apps["hermes"]["installed"] and not apps["pi"]["installed"]
    assert apps["roo"]["recommended_kind"] == "copy-paste" and apps["roo"]["config_path"] is None
    assert set(report["installed"]) == {"claude", "codex", "opencode", "cursor"}

    connectors.connect_app("opencode", None, home)
    again = {app["id"]: app for app in discovery.discover(True, home, which=_no_which)["apps"]}
    assert again["opencode"]["connected"] is True and again["opencode"]["connected_modes"] == ["provider"]


def test_discover_never_opens_credential_files_or_reports_other_settings(tmp_path: Path, monkeypatch) -> None:
    home = _fake_home(tmp_path)
    opened: list[str] = []
    real_bytes, real_text = Path.read_bytes, Path.read_text

    def spy_bytes(self: Path, *args, **kwargs):
        opened.append(self.name)
        return real_bytes(self, *args, **kwargs)

    def spy_text(self: Path, *args, **kwargs):
        opened.append(self.name)
        return real_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", spy_bytes)
    monkeypatch.setattr(Path, "read_text", spy_text)

    report = discovery.discover(True, home, which=_no_which)

    monkeypatch.undo()
    assert opened, "expected at least the config files to be read"
    assert not CREDENTIAL_NAMES & set(opened)
    dumped = json.dumps(report)
    assert SECRET not in dumped and "apiKey" not in dumped and "dark" not in dumped


def test_discover_writes_nothing(tmp_path: Path) -> None:
    home = _fake_home(tmp_path)
    before = _tree(home)
    discovery.discover(True, home, which=_no_which)
    assert _tree(home) == before


def test_onboarding_modes_are_data_and_shape_the_plan(tmp_path: Path) -> None:
    home = _fake_home(tmp_path)
    report = discovery.discover(True, home, which=_no_which)
    assert report["recommended_onboarding"] == "chief-of-staff"
    modes = {mode["id"]: mode for mode in discovery.ONBOARDING_MODES}
    assert modes["customized"]["title"] == "Customized" and modes["customized"]["per_app_choice"] is True
    assert modes["chief-of-staff"]["title"] == "Chief-of-Staff Hybrid"
    assert "MCP" in modes["chief-of-staff"]["description"]

    hybrid = {step["app"]: step for step in discovery.onboarding_plan(report, "chief-of-staff")}
    assert set(hybrid) == {"claude", "codex", "opencode"}
    assert hybrid["claude"]["mode"] == "mcp" and hybrid["codex"]["mode"] == "mcp"
    assert hybrid["opencode"]["mode"] == "provider"  # not a frontier app: stays local-first

    custom = {step["app"]: step for step in discovery.onboarding_plan(report, "customized")}
    assert custom["codex"]["mode"] == "profile" and custom["claude"]["mode"] == "mcp"

    chosen = discovery.onboarding_plan(report, "customized", {"opencode": "mcp"})
    assert {step["app"]: step["mode"] for step in chosen}["opencode"] == "mcp"
    assert all(step["already_connected"] is False for step in chosen)
    with pytest.raises(ValueError, match="unknown onboarding mode"):
        discovery.onboarding_plan(report, "yolo")


def test_recommended_onboarding_is_customized_without_a_frontier_app(tmp_path: Path) -> None:
    (tmp_path / ".config" / "opencode").mkdir(parents=True)
    report = discovery.discover(True, tmp_path, which=_no_which)
    assert report["installed"] == ["opencode"] and report["recommended_onboarding"] == "customized"


def test_wizard_explains_first_and_scans_nothing_in_a_non_interactive_shell(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(discovery, "discover", _forbidden)
    monkeypatch.setattr(discovery, "_interactive", lambda: False)
    out = io.StringIO()

    assert discovery.wizard(root=tmp_path, stream=out) == 0

    text = out.getvalue()
    assert text.startswith(discovery.EXPLANATION) and "nothing scanned or written" in text


def test_wizard_declined_scan_prompt_looks_at_nothing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(discovery, "discover", _forbidden)
    monkeypatch.setattr(discovery, "_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _question: "")
    out = io.StringIO()

    assert discovery.wizard(root=tmp_path, stream=out) == 0
    assert "no changes made" in out.getvalue()


def test_wizard_dry_run_shows_the_diff_and_writes_nothing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(discovery.shutil, "which", _no_which)
    home = _fake_home(tmp_path)
    before = _tree(home)
    out = io.StringIO()

    assert discovery.wizard(dry_run=True, root=home, stream=out) == 0

    text = out.getvalue()
    assert _tree(home) == before
    assert "mode: chief-of-staff - Chief-of-Staff Hybrid" in text
    assert "connect claude [mcp]" in text and "connect codex [mcp]" in text
    assert any(line.startswith("+") and "mcpServers" in line for line in text.splitlines())
    assert "dry run: nothing written" in text and SECRET not in text


def test_wizard_yes_connects_claude_through_mcp_only(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(discovery.shutil, "which", _no_which)
    (tmp_path / ".claude").mkdir()
    out = io.StringIO()

    assert discovery.wizard(yes=True, root=tmp_path, stream=out) == 0

    registered = json.loads((tmp_path / ".claude.json").read_text(encoding="utf-8"))["mcpServers"]["apex"]
    assert registered["command"] == "apex" and registered["args"] == ["mcp-server"]
    assert not (tmp_path / ".claude" / "settings.json").exists()
    assert "done: 1/1 connected" in out.getvalue()
