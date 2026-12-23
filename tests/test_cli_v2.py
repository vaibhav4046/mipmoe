"""CLI wiring for the v2 connectors, discovery, pager plan, pull guard and serve."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from apex_harness import cli


@pytest.fixture
def home(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("APEX_HOME", str(tmp_path))
    return tmp_path


def test_connect_dry_run_writes_nothing(home: Path, capsys) -> None:
    assert cli.main(["connect", "claude", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "dry run, nothing written" in out
    assert "apex" in out
    assert list(home.rglob("*")) == []


def test_connect_then_restore_is_byte_identical(home: Path, capsys) -> None:
    config = home / ".claude.json"
    original = b'{"mcpServers": {"other": {"command": "x"}}, "theme": "dark"}\n'
    config.write_bytes(original)

    assert cli.main(["connect", "claude"]) == 0
    assert "backup path:" in capsys.readouterr().out
    assert json.loads(config.read_text(encoding="utf-8"))["mcpServers"]["apex"]["args"] == ["mcp-server"]

    assert cli.main(["restore", "claude"]) == 0
    assert "byte-for-byte verified" in capsys.readouterr().out
    assert config.read_bytes() == original


def test_status_reports_json(home: Path, capsys) -> None:
    assert cli.main(["status", "codex"]) == 0
    assert json.loads(capsys.readouterr().out)["app"] == "codex"


def test_unknown_app_is_rejected_by_the_parser(home: Path) -> None:
    with pytest.raises(SystemExit):
        cli.main(["connect", "not-an-app"])


def test_discover_does_not_scan_without_consent(home: Path, monkeypatch, capsys) -> None:
    from apex_harness import discovery

    monkeypatch.setattr(discovery, "discover", lambda *a, **k: pytest.fail("scanned without consent"))
    assert cli.main(["discover"]) == 0
    assert "Nothing was scanned" in capsys.readouterr().out


def test_discover_with_consent_lists_apps(home: Path, capsys) -> None:
    assert cli.main(["discover", "--yes", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["consented"] is True
    assert {app["id"] for app in report["apps"]} >= {"claude", "codex", "hermes"}


def test_pull_over_ten_gib_needs_the_flag_and_never_downloads(monkeypatch, capsys) -> None:
    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = lambda **kwargs: pytest.fail("downloaded without --allow-large")
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)

    assert cli.main(["pull", "qwen4-35b-a3b", "--variant", "IQ1_M"]) == 1
    assert "--allow-large" in capsys.readouterr().err


def test_pull_fetches_every_shard_of_a_split_gguf(monkeypatch, tmp_path: Path, capsys) -> None:
    fetched: list[str] = []
    fake = types.ModuleType("huggingface_hub")

    def download(repo_id: str, filename: str, local_dir: str) -> str:
        fetched.append(filename)
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return str(path)

    fake.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)

    rc = cli.main(["pull", "qwen4-35b-a3b", "--variant", "IQ1_M", "--allow-large", "--dir", str(tmp_path)])

    assert rc == 0
    assert len(fetched) == 2 and all("IQ1_M" in name for name in fetched)


def test_pager_plan_reports_mode_and_selection(tmp_path: Path, capsys) -> None:
    (tmp_path / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    assert cli.main(["pager", "plan", str(tmp_path), "alpha", "--ctx-mode", "virtual-1m"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "virtual-1m"
    assert plan["tokens_selected"] > 0 and plan["files"]


def test_serve_port_defaults_to_the_gateway_upstream(capsys) -> None:
    assert cli.main(["serve", "--backend", "llama", "--ctx", "4096"]) == 0
    out = capsys.readouterr().out
    assert "--port 8080" in out and "-c 4096" in out


def test_serve_backend_that_cannot_launch_fails_loudly(capsys) -> None:
    rc = cli.main(["serve", "--backend", "deimos"])
    assert rc == 1
    assert "deimos" in capsys.readouterr().err
