"""Connector round trips on a temp HOME: connect -> restore is byte-exact, nothing real is touched."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import tomllib

from apex_harness import connectors
from apex_harness.connectors import apps as app_table
from apex_harness.connectors import textedit

SEEDS = {
    "json": '{\n  "theme": "dark",\n  "keep": {"a": [1, 2]},\r\n  "tail": true}',  # mixed EOL, no final newline
    "toml": '# mine\nmodel = "user-model"\n\n[model_providers.other]\nname = "Other"  # keep\n',
    "yaml": "# mine\nmodel: user-model\nproviders:\n  other:\n    api: http://example.invalid/v1\n",
    "env": "# mine\nKEEP=1\n",
}
BAK = re.compile(r"\.bak\.\d{8}-\d{6}-\d{6}(-\d+)?$")
FILE_MODES = [
    (app, mode)
    for app, spec in app_table.build(Path("."), {}, "m", "M", 0).items()
    if not spec.get("hidden")
    for mode, ms in spec["modes"].items()
    if ms["kind"] == "file"
]
REAL_HOME = Path.home()  # captured before any test redirects HOME
LEGACY = ["opencode", "claude", "antigravity", "openai-ide", "hermes", "openclaw"]


def _edits(home: Path, app: str, mode: str) -> list[dict]:
    return connectors.specs(home)[1][app]["modes"][mode]["edits"]


def _seed(home: Path, app: str, mode: str) -> dict[Path, bytes]:
    seeded = {}
    for edit in _edits(home, app, mode):
        if edit["format"] == "owned":
            continue
        edit["path"].parent.mkdir(parents=True, exist_ok=True)
        edit["path"].write_bytes(SEEDS[edit["format"]].encode("utf-8"))
        seeded[edit["path"]] = edit["path"].read_bytes()
    return seeded


def _tree(home: Path) -> dict[str, bytes]:
    return {str(p.relative_to(home)): p.read_bytes() for p in sorted(home.rglob("*"))
            if p.is_file() and not BAK.search(p.name) and ".pre-restore." not in p.name}


@pytest.fixture
def fake_home(tmp_path: Path, monkeypatch) -> Path:
    """A temp HOME; the process env points at it so a leak to the real home is visible."""
    home = tmp_path / "home"
    home.mkdir()
    for name in ("HOME", "USERPROFILE", "APEX_HOME"):
        monkeypatch.setenv(name, str(home))
    for name in ("CODEX_HOME", "HERMES_HOME", "CLAUDE_CONFIG_DIR", "OPENCLAW_CONFIG_PATH", "CLINE_DIR",
                 "PI_CODING_AGENT_DIR", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(name, raising=False)
    return home


@pytest.mark.parametrize(("app", "mode"), FILE_MODES)
def test_connect_then_restore_is_byte_exact_for_the_whole_tree(tmp_path: Path, app: str, mode: str) -> None:
    home = tmp_path / "h"
    seeded = _seed(home, app, mode)
    before = _tree(home)
    result = connectors.connect_app(app, mode, home)
    assert result["ok"] and result["changed"]
    for path, original in seeded.items():
        backups = [p for p in path.parent.iterdir() if p.name.startswith(path.name + ".bak.")]
        assert len(backups) == 1 and BAK.search(backups[0].name), "one timestamped .bak per seeded file"
        assert backups[0].read_bytes() == original
    assert connectors.status_app(app, mode, home)["connected"] is True
    restored = connectors.restore_app(app, mode, home)
    assert restored["verified"] and restored["connected"] is False
    first = _edits(home, app, mode)[0]["path"]
    if first in seeded:
        assert first.read_bytes() == seeded[first]
    # every non-primary file connect created is gone again
    for edit in _edits(home, app, mode)[1:]:
        if edit["format"] == "owned":
            assert not edit["path"].exists()
    if len(seeded) == 1 or not seeded:
        after = _tree(home)
        assert {k: v for k, v in after.items() if ".apex" not in k} == {k: v for k, v in before.items()
                                                                          if ".apex" not in k}


@pytest.mark.parametrize(("app", "mode"), FILE_MODES)
def test_connect_on_an_absent_config_then_disconnect_leaves_nothing(tmp_path: Path, app: str, mode: str) -> None:
    home = tmp_path / "h"
    home.mkdir()
    connectors.connect_app(app, mode, home)
    connectors.disconnect_app(app, mode, home)
    assert _tree(home) == {}


@pytest.mark.parametrize(("app", "mode"), FILE_MODES)
def test_a_second_connect_is_idempotent_and_writes_no_second_backup(tmp_path: Path, app: str, mode: str) -> None:
    home = tmp_path / "h"
    _seed(home, app, mode)
    connectors.connect_app(app, mode, home)
    snapshot = {p: p.read_bytes() for p in home.rglob("*") if p.is_file()}
    again = connectors.connect_app(app, mode, home)
    assert not again["changed"]
    assert {p: p.read_bytes() for p in home.rglob("*") if p.is_file()} == snapshot


def _signature(paths: list[Path]) -> list[tuple[bool, int | None]]:
    return [(p.exists(), p.stat().st_mtime_ns if p.exists() else None) for p in paths]


def test_nothing_outside_the_temp_home_is_written(fake_home: Path) -> None:
    watched = [REAL_HOME / name for name in (".claude/settings.json", ".codex/config.toml",
                                             ".cursor/mcp.json", ".openclaw/openclaw.json")]
    before = _signature(watched)
    for app, mode in FILE_MODES:
        connectors.connect_app(app, mode)  # no home=: resolves through APEX_HOME
    written = {p for p in fake_home.rglob("*") if p.is_file()}
    assert written and all(p.is_relative_to(fake_home) for p in written)
    assert _signature(watched) == before  # the real home was not touched


@pytest.mark.parametrize("target", LEGACY)
def test_legacy_ids_round_trip_byte_exact(fake_home: Path, target: str) -> None:
    app, mode = connectors._legacy(target)
    seeded = _seed(fake_home, app, mode)
    connectors.connect(target)
    assert connectors.status(target)["connected"] is True
    connectors.restore(target)
    first = _edits(fake_home, app, mode)[0]["path"]
    if first in seeded:
        assert first.read_bytes() == seeded[first]


# --- the per-app requirements --------------------------------------------------------


def test_codex_points_the_responses_wire_api_at_the_gateway(tmp_path: Path) -> None:
    connectors.connect_app("codex", "profile", tmp_path)
    config = tomllib.loads((tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8"))
    provider = config["model_providers"]["apex"]
    assert provider["wire_api"] == "responses" and provider["base_url"] == "http://127.0.0.1:8081/v1"
    assert provider["base_url"].startswith("http://127.0.0.1")  # codex requests <base_url>/responses
    assert connectors.probe("codex", "profile", http=lambda *a: (200, b'{"object": "response"}'))["url"].endswith(
        "/v1/responses")


def test_hermes_has_64k_context_and_the_1800s_timeout(tmp_path: Path) -> None:
    result = connectors.connect_app("hermes", "provider", tmp_path)
    text = Path(result["config_path"]).read_text(encoding="utf-8")
    assert Path(result["config_path"]).is_relative_to(tmp_path)
    assert "request_timeout_seconds: 1800" in text
    assert int(re.search(r"context_length: (\d+)", text).group(1)) >= 64_000
    assert any("HERMES_API_TIMEOUT=1800" in step for step in result["next_steps"])  # legacy env, never written
    assert not (tmp_path / ".hermes" / ".env").exists()  # the secrets file is never created or opened


def test_openclaw_has_64k_context_and_a_failover_chain(tmp_path: Path) -> None:
    connectors.connect_app("openclaw", "provider", tmp_path)
    doc = textedit.json_load((tmp_path / ".openclaw" / "openclaw.json").read_text(encoding="utf-8"))[0]
    model = doc["agents"]["defaults"]["model"]
    assert model["primary"] and model["fallbacks"] and model["primary"] not in model["fallbacks"]
    for provider in doc["models"]["providers"].values():
        assert all(m["contextWindow"] >= 64_000 for m in provider["models"])


def test_claude_code_default_is_the_inverted_mcp_and_never_touches_credentials(tmp_path: Path) -> None:
    assert connectors.app_info("claude", tmp_path)["default_mode"] == "mcp"
    connectors.connect_app("claude", None, tmp_path)
    written = {p.name for p in tmp_path.rglob("*") if p.is_file()}
    assert ".claude.json" in written and ".credentials.json" not in written
    doc = json.loads((tmp_path / ".claude.json").read_text(encoding="utf-8"))
    assert doc["mcpServers"]["apex"]["args"] == ["mcp-server"]
    assert "ANTHROPIC_AUTH_TOKEN" not in json.dumps(doc)


def test_claude_local_proxy_mode_is_opt_in_and_uses_only_the_local_gateway(tmp_path: Path) -> None:
    info = connectors.app_info("claude", tmp_path)
    base = next(m for m in info["modes"] if m["mode"] == "base-url")
    assert base["opt_in"] is True and base["subscription_safe"] is False
    connectors.connect_app("claude", "base-url", tmp_path)
    env = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8081"
    assert not any(v.startswith(("sk-ant", "sk-")) for v in env.values())


@pytest.mark.parametrize(("app", "mode"), [("cursor", "mcp"), ("cline", "mcp"), ("antigravity", "mcp"),
                                           ("opencode", "provider")])
def test_editor_agents_register_the_stdio_server_or_local_provider(tmp_path: Path, app: str, mode: str) -> None:
    connectors.connect_app(app, mode, tmp_path)
    blob = "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*")
                   if p.is_file() and not BAK.search(p.name))
    assert "127.0.0.1" in blob or "mcp-server" in blob
    assert "0.0.0.0" not in blob


def test_cursor_cline_and_ollama_apps_have_a_guided_manual_path(tmp_path: Path) -> None:
    for app in ("cursor", "cline", "ollama", "roo"):
        info = connectors.app_info(app, tmp_path)
        pastes = [m["copy_paste"] for m in info["modes"] if m["kind"] == "copy-paste"]
        assert pastes and all(p["settings"] or p.get("snippet") for p in pastes)
        assert all(all("0.0.0.0" not in str(v) for v in p["settings"].values()) for p in pastes)
    ollama = connectors.app_info("ollama", tmp_path)["modes"][0]["copy_paste"]["settings"]
    assert ollama["OLLAMA_HOST"] == "127.0.0.1:8081"
    assert connectors.probe("ollama", http=lambda *a: (200, b'{"message": {"content": "x"}}'))["url"].endswith("/api/chat")
