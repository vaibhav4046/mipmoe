"""Tests for the apex CLI package and model registry."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex_harness import cli  # noqa: E402

REGISTRY = ROOT / "registry" / "models.json"


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "apex_harness", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_models_lists_all_registry_entries() -> None:
    entries = json.loads(REGISTRY.read_text(encoding="utf-8"))["models"]
    result = run_cli("models")
    assert result.returncode == 0, result.stderr
    for entry in entries:
        assert entry["id"] in result.stdout
        assert entry["name"] in result.stdout


def test_doctor_runs_and_reports_lines() -> None:
    result = run_cli("doctor")
    output = result.stdout.lower()
    assert result.returncode in (0, 1)
    for label in ("python", "gguf", "disk", "llama-server"):
        assert label in output
    assert "PASS" in result.stdout or "FAIL" in result.stdout


def test_doctor_deep_checks_registry_connectors_and_artifacts(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("APEX_HOME", str(tmp_path))
    result = run_cli("doctor", "--deep")
    assert result.returncode in (0, 1)
    output = result.stdout
    for label in ("registry", "backend matrix", "connector", "artifact"):
        assert label in output
    assert "deep checks" in output


def test_serve_prints_command_without_spawning(monkeypatch, capsys) -> None:
    calls = []
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **k: calls.append((a, k)))

    rc = cli.main(["serve", "--backend", "llama"])

    out = capsys.readouterr().out
    assert rc == 0
    assert "-c 1048576" in out
    assert "-nkvo" in out
    assert "llama-server" in out
    assert calls == []


def test_registry_json_validates() -> None:
    entries = json.loads(REGISTRY.read_text(encoding="utf-8"))["models"]
    ids = [entry["id"] for entry in entries]
    assert len(ids) == len(set(ids))
    for entry in entries:
        assert entry["name"]
        assert entry["repo"]
        assert isinstance(entry["variants"], list)
        for variant in entry["variants"]:
            assert variant["name"]
            assert variant["file"]
        speed = entry["speed"]
        assert isinstance(speed["measured"], bool)
        if speed["measured"]:
            assert isinstance(speed["tok_s"], (int, float))
            assert (ROOT / speed["source"]).is_file()
        else:
            assert speed["note"]
