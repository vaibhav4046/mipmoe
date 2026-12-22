"""Tests for the M22 connector backend (mipmoe/connectors.py).

Every test points MIPMOE_HOME at tmp_path, so no real user config is read or
written. Backup-before-write and merge behavior are checked explicitly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mipmoe import cli, connectors  # noqa: E402


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIPMOE_HOME", str(tmp_path))
    return tmp_path


def _backups(path: Path) -> list[Path]:
    return sorted(path.parent.glob(path.name + ".bak.*"))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def test_opencode_connect_merges_and_backs_up(home: Path) -> None:
    path = home / ".config" / "opencode" / "opencode.json"
    original = {
        "theme": "dark",
        "provider": {"other": {"options": {"baseURL": "http://example.invalid"}}},
    }
    _write_json(path, original)
    original_text = path.read_text(encoding="utf-8")

    result = connectors.connect("opencode")

    saved = _backups(path)
    assert len(saved) == 1
    assert saved[0].read_text(encoding="utf-8") == original_text
    assert result["backup_path"] == str(saved[0])
    assert result["config_path"] == str(path)

    merged = json.loads(path.read_text(encoding="utf-8"))
    assert merged["theme"] == "dark"
    assert merged["provider"]["other"]["options"]["baseURL"] == "http://example.invalid"
    provider = merged["provider"]["mipmoe"]
    assert provider["options"]["baseURL"] == "http://127.0.0.1:8081/v1"
    assert provider["options"]["headerTimeout"] == 600000
    assert provider["options"]["chunkTimeout"] is False
    model = provider["models"][connectors.model_id()]
    assert model["limit"]["context"] == 1048576


def test_connect_missing_file_then_disconnect_removes_it(home: Path) -> None:
    path = home / ".config" / "opencode" / "opencode.json"

    result = connectors.connect("opencode")

    assert path.is_file()
    assert result["backup_path"] is None
    assert _backups(path) == []

    connectors.disconnect("opencode")
    assert not path.exists()


def test_disconnect_returns_original_unrelated_settings(home: Path) -> None:
    path = home / ".config" / "opencode" / "opencode.json"
    original = {"theme": "dark", "provider": {"other": {"name": "Other"}}}
    _write_json(path, original)

    connectors.connect("opencode")
    connectors.disconnect("opencode")

    assert json.loads(path.read_text(encoding="utf-8")) == original


def test_restore_returns_original_exactly(home: Path) -> None:
    path = home / ".config" / "opencode" / "opencode.json"
    _write_json(path, {"theme": "dark"})
    original_bytes = path.read_bytes()

    connectors.connect("opencode")
    assert path.read_bytes() != original_bytes

    result = connectors.restore("opencode")

    assert path.read_bytes() == original_bytes
    assert result["backup_path"] == str(_backups(path)[-1])


def test_claude_connect_merges_env_and_disconnect_restores_it(home: Path) -> None:
    path = home / ".claude" / "settings.json"
    original = {"permissions": {"allow": ["Bash(ls)"]}, "env": {"KEEP_ME": "1"}}
    _write_json(path, original)

    connectors.connect("claude")

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["permissions"] == original["permissions"]
    assert data["env"]["KEEP_ME"] == "1"
    assert data["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8081"
    assert data["env"]["ANTHROPIC_MODEL"].startswith("claude-")
    assert data["env"]["ANTHROPIC_SMALL_FAST_MODEL"].startswith("claude-")

    connectors.disconnect("claude")
    assert json.loads(path.read_text(encoding="utf-8")) == original


def test_antigravity_mcp_entry(home: Path) -> None:
    path = home / ".gemini" / "config" / "mcp_config.json"
    original = {"mcpServers": {"other": {"command": "other", "args": []}}}
    _write_json(path, original)

    connectors.connect("antigravity")

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["mcpServers"]["mipmoe"] == {"command": "mipmoe", "args": ["mcp-server"]}
    assert data["mcpServers"]["other"] == original["mcpServers"]["other"]

    connectors.disconnect("antigravity")
    assert json.loads(path.read_text(encoding="utf-8")) == original


def test_openai_ide_env_merge_and_cleanup(home: Path) -> None:
    path = home / ".config" / "mipmoe" / "openai-ide.env"
    path.parent.mkdir(parents=True)
    path.write_text("KEEP=1\n", encoding="utf-8")

    connectors.connect("openai-ide")

    text = path.read_text(encoding="utf-8")
    assert "KEEP=1" in text
    assert "OPENAI_BASE_URL=http://127.0.0.1:8081/v1" in text
    assert f"OPENAI_MODEL={connectors.model_id()}" in text
    assert text.count("OPENAI_BASE_URL=") == 1

    connectors.disconnect("openai-ide")
    assert path.read_text(encoding="utf-8").splitlines() == ["KEEP=1"]


def test_restore_without_backup_raises(home: Path) -> None:
    with pytest.raises(connectors.ConnectorError):
        connectors.restore("opencode")


def test_invalid_json_is_never_overwritten(home: Path) -> None:
    path = home / ".config" / "opencode" / "opencode.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(connectors.ConnectorError):
        connectors.connect("opencode")

    assert path.read_text(encoding="utf-8") == "{not json"
    assert _backups(path) == []


def test_list_connectors_uses_mipmoe_home(home: Path) -> None:
    items = connectors.list_connectors()
    assert {item["target"] for item in items} == set(connectors.CONNECTOR_IDS)
    for item in items:
        assert Path(item["config_path"]).is_relative_to(home)
        assert item["guide"]
        assert item["connected"] is False


def test_connect_twice_is_idempotent(home: Path) -> None:
    path = home / ".config" / "opencode" / "opencode.json"
    connectors.connect("opencode")
    first = json.loads(path.read_text(encoding="utf-8"))
    connectors.connect("opencode")
    second = json.loads(path.read_text(encoding="utf-8"))
    assert first == second


def test_cli_connectors_connect_and_list(home: Path, capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["connectors", "connect", "opencode"]) == 0
    out = capsys.readouterr().out
    assert "connect opencode" in out
    assert (home / ".config" / "opencode" / "opencode.json").is_file()

    assert cli.main(["connectors", "list"]) == 0
    assert "opencode" in capsys.readouterr().out


def test_hermes_creates_config_with_at_least_64k_context(home: Path) -> None:
    path = home / ".hermes" / "config"

    result = connectors.connect("hermes")

    assert result["backup_path"] is None
    block = json.loads(path.read_text(encoding="utf-8"))["mipmoe"]
    assert block["base_url"] == "http://127.0.0.1:8081/v1"
    assert block["model"] == connectors.model_id()
    assert block["context_length"] >= 65536

    connectors.disconnect("hermes")
    assert not path.exists()


def test_hermes_merges_existing_config_and_restores(home: Path) -> None:
    path = home / ".hermes" / "config"
    _write_json(path, {"theme": "dark", "mipmoe": {"keep": "me"}})
    original_text = path.read_text(encoding="utf-8")

    connectors.connect("hermes")

    saved = _backups(path)
    assert len(saved) == 1
    assert saved[0].read_text(encoding="utf-8") == original_text
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["theme"] == "dark"
    assert data["mipmoe"]["keep"] == "me"
    assert data["mipmoe"]["context_length"] >= 65536

    connectors.restore("hermes")
    assert path.read_text(encoding="utf-8") == original_text


def test_openclaw_primary_fallback_and_mcp_server(home: Path) -> None:
    path = home / ".openclaw" / "openclaw.json"
    original = {
        "telemetry": False,
        "models": {"other": {"provider": "other"}},
        "mcpServers": {"other": {"command": "other", "args": []}},
    }
    _write_json(path, original)

    connectors.connect("openclaw")

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["telemetry"] is False
    assert data["models"]["other"] == original["models"]["other"]
    assert data["mcpServers"]["other"] == original["mcpServers"]["other"]
    for role in ("primary", "fallback"):
        entry = data["models"][role]
        assert entry["provider"] == "mipmoe"
        assert entry["model"] == connectors.model_id()
        assert entry["base_url"] == "http://127.0.0.1:8081/v1"
    assert data["mcpServers"]["mipmoe"] == {"command": "mipmoe", "args": ["mcp-server"]}

    connectors.disconnect("openclaw")
    assert json.loads(path.read_text(encoding="utf-8")) == original


def test_new_connectors_are_listed_under_mipmoe_home(home: Path) -> None:
    items = {item["target"]: item for item in connectors.list_connectors()}
    assert {"hermes", "openclaw"} <= set(items)
    for target in ("hermes", "openclaw"):
        assert Path(items[target]["config_path"]).is_relative_to(home)
        assert items[target]["connected"] is False
        assert items[target]["guide"]
