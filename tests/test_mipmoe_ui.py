"""Tests for the M21 web UI routes on mipmoe.server.app.

MIPMOE_HOME is redirected to tmp_path, so connector actions triggered through
the HTTP endpoints never touch real user configuration.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mipmoe.server.app as api  # noqa: E402
from mipmoe import cli, connectors  # noqa: E402


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIPMOE_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def client(home: Path) -> TestClient:
    return TestClient(api.app)


def test_hub_page_lists_registry(client: TestClient) -> None:
    response = client.get("/ui/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")

    registry = json.loads((ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    for entry in registry["models"]:
        assert entry["id"] in response.text
        assert entry["name"] in response.text
    # Honest speed reporting: measured value with source, note for the rest.
    assert "1.598" in response.text
    assert "not measured" in response.text


def test_telemetry_page_and_json(client: TestClient) -> None:
    page = client.get("/ui/telemetry")
    assert page.status_code == 200
    for label in ("Backend", "Server", "RAM", "Disk", "GPU"):
        assert label in page.text

    data = client.get("/ui/api/telemetry").json()
    assert data["backend"]["url"]
    assert isinstance(data["backend"]["reachable"], bool)
    assert data["server"]["status"] == "ok"
    assert data["disk"]["total_gb"] > 0
    assert "hardware" in data


def test_connectors_page_has_cards(client: TestClient, home: Path) -> None:
    response = client.get("/ui/connectors")
    assert response.status_code == 200
    for target in ("opencode", "claude", "antigravity", "openai-ide"):
        assert f'id="card-{target}"' in response.text
    for label in ("Connect", "Disconnect", "Restore"):
        assert label in response.text
    assert str(home) in response.text


def test_connector_connect_endpoint_writes_only_under_home(
    client: TestClient, home: Path
) -> None:
    path = home / ".config" / "opencode" / "opencode.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"theme": "dark"}', encoding="utf-8")

    response = client.post("/ui/connectors/opencode/connect")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["connected"] is True
    assert body["config_path"] == str(path)
    backup = Path(body["backup_path"])
    assert backup.is_relative_to(home)
    assert backup.is_file()
    assert json.loads(path.read_text(encoding="utf-8"))["theme"] == "dark"

    restored = client.post("/ui/connectors/opencode/restore")
    assert restored.status_code == 200
    assert json.loads(path.read_text(encoding="utf-8")) == {"theme": "dark"}


def test_connector_endpoint_rejects_unknown(client: TestClient) -> None:
    assert client.post("/ui/connectors/nope/connect").status_code == 404
    assert client.post("/ui/connectors/opencode/explode").status_code == 404
    assert client.get("/ui/connectors/opencode").status_code == 404


def test_restore_without_backup_reports_error(client: TestClient) -> None:
    response = client.post("/ui/connectors/claude/restore")
    assert response.status_code == 400
    assert response.json()["ok"] is False


def test_api_connectors_json(client: TestClient, home: Path) -> None:
    data = client.get("/ui/api/connectors").json()
    targets = {item["target"] for item in data["connectors"]}
    assert targets == set(connectors.CONNECTOR_IDS)
    for item in data["connectors"]:
        assert Path(item["config_path"]).is_relative_to(home)


def test_ui_cli_defaults_to_port_8088() -> None:
    args = cli.build_parser().parse_args(["ui"])
    assert args.host == "127.0.0.1"
    assert args.port == 8088
    assert args.func is cli.cmd_ui
