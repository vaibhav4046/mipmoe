"""v2 connectors: every test runs against a temporary home, never the real one."""
from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

import pytest

from mipmoe import connectors
from mipmoe.connectors import apps as app_table
from mipmoe.connectors import textedit

SEEDS = {
    "json": '{\n  // user comment\n  "theme": "dark",\n  "keep": {"a": [1, 2]}\n}\n',
    "toml": '# my codex config\nmodel = "user-model"\nmodel_provider = "openai"\n\n'
            '[model_providers.other]\nname = "Other"  # keep me\n',
    "yaml": "# hermes config\nmodel: user-model\nproviders:\n  other:\n    api: http://example.invalid/v1\n",
    "env": "# mine\nKEEP=1\n",
}
CREDENTIAL_FILES = {".credentials.json", "auth.json", ".env", "credentials.json"}


def _file_modes() -> list[tuple[str, str]]:
    table = app_table.build(Path("."), {}, "m", "M", 0)
    return [
        (app, mode)
        for app, spec in table.items()
        if not spec.get("hidden")
        for mode, mode_spec in spec["modes"].items()
        if mode_spec["kind"] == "file"
    ]


def _copy_paste_modes() -> list[tuple[str, str]]:
    table = app_table.build(Path("."), {}, "m", "M", 0)
    return [
        (app, mode)
        for app, spec in table.items()
        for mode, mode_spec in spec["modes"].items()
        if mode_spec["kind"] == "copy-paste"
    ]


FILE_MODES = _file_modes()


def _edits(home: Path, app: str, mode: str) -> list[dict]:
    return connectors.specs(home)[1][app]["modes"][mode]["edits"]


def _seed(home: Path, app: str, mode: str) -> dict[Path, bytes]:
    """Write a realistic pre-existing config for every non-owned file of a mode."""
    seeded: dict[Path, bytes] = {}
    for edit in _edits(home, app, mode):
        if edit["format"] == "owned":
            continue
        path: Path = edit["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(SEEDS[edit["format"]].encode("utf-8"))
        seeded[path] = path.read_bytes()
    return seeded


def _tree(home: Path) -> dict[str, bytes]:
    return {str(p.relative_to(home)): p.read_bytes() for p in sorted(home.rglob("*")) if p.is_file()}


def _parse(path: Path) -> dict:
    return textedit.json_load(path.read_text(encoding="utf-8"))[0]


# --- the seven requirements, for every file connector ----------------------


def test_expected_apps_are_registered() -> None:
    assert set(connectors.APP_IDS) == {
        "claude", "codex", "hermes", "openclaw", "opencode", "antigravity",
        "cursor", "cline", "roo", "pi", "ollama", "openai", "anthropic",
    }
    assert ("codex", "profile") in FILE_MODES and ("claude", "mcp") in FILE_MODES


@pytest.mark.parametrize(("app", "mode"), FILE_MODES)
def test_every_path_stays_inside_the_injected_home(tmp_path: Path, monkeypatch, app: str, mode: str) -> None:
    for name in ("CODEX_HOME", "HERMES_HOME", "CLAUDE_CONFIG_DIR", "OPENCLAW_CONFIG_PATH",
                 "PI_CODING_AGENT_DIR", "CLINE_DIR"):
        monkeypatch.setenv(name, str(tmp_path.parent / "elsewhere"))
    for edit in _edits(tmp_path, app, mode):
        assert edit["path"].is_relative_to(tmp_path)
        assert edit["path"].name not in CREDENTIAL_FILES


@pytest.mark.parametrize(("app", "mode"), FILE_MODES)
def test_connect_backs_up_merges_and_is_idempotent(tmp_path: Path, app: str, mode: str) -> None:
    seeded = _seed(tmp_path, app, mode)

    first = connectors.connect_app(app, mode, tmp_path)

    assert first["ok"] and first["changed"] and first["connected"] is True
    for path, original in seeded.items():
        backups = sorted(path.parent.glob(path.name + ".bak.*"))
        assert len(backups) == 1 and backups[0].read_bytes() == original
        text = path.read_text(encoding="utf-8")
        for marker in ("user comment", "my codex config", "keep me", "hermes config", "KEEP=1"):
            assert (marker in original.decode()) == (marker in text)
    assert connectors.status_app(app, mode, tmp_path)["connected"] is True

    after_first = _tree(tmp_path)
    second = connectors.connect_app(app, mode, tmp_path)
    assert second["changed"] is False and second["backup_path"] is None
    assert _tree(tmp_path) == after_first


@pytest.mark.parametrize(("app", "mode"), FILE_MODES)
def test_dry_run_prints_the_diff_and_writes_nothing(tmp_path: Path, app: str, mode: str) -> None:
    _seed(tmp_path, app, mode)
    before = _tree(tmp_path)

    result = connectors.connect_app(app, mode, tmp_path, dry_run=True)

    assert _tree(tmp_path) == before
    assert result["dry_run"] is True and result["changed"] is True
    added = [line for line in result["diff"].splitlines() if line.startswith("+") and not line.startswith("+++")]
    assert added and "mipmoe" in result["diff"]
    assert result["message"].startswith("dry run")
    # The diff is exact: applying for real produces the very lines it showed.
    connectors.connect_app(app, mode, tmp_path)
    written = "".join(edit["path"].read_text(encoding="utf-8") for edit in _edits(tmp_path, app, mode))
    for line in added:
        assert line[1:] in written


@pytest.mark.parametrize(("app", "mode"), FILE_MODES)
def test_disconnect_removes_only_what_connect_added(tmp_path: Path, app: str, mode: str) -> None:
    seeded = _seed(tmp_path, app, mode)
    connectors.connect_app(app, mode, tmp_path)

    result = connectors.disconnect_app(app, mode, tmp_path)

    assert result["changed"] is True
    for path, original in seeded.items():
        assert path.read_bytes() == original
    for edit in _edits(tmp_path, app, mode):
        if edit["format"] == "owned":
            assert not edit["path"].exists()
    assert connectors.status_app(app, mode, tmp_path)["connected"] is False
    assert connectors.disconnect_app(app, mode, tmp_path)["changed"] is False


@pytest.mark.parametrize(("app", "mode"), FILE_MODES)
def test_connect_on_a_missing_file_then_disconnect_leaves_no_file(tmp_path: Path, app: str, mode: str) -> None:
    result = connectors.connect_app(app, mode, tmp_path)
    assert result["backup_path"] is None and Path(result["config_path"]).is_file()

    connectors.disconnect_app(app, mode, tmp_path)

    for edit in _edits(tmp_path, app, mode):
        assert not edit["path"].exists()


@pytest.mark.parametrize(("app", "mode"), FILE_MODES)
def test_restore_is_byte_for_byte_and_reports_the_hash(tmp_path: Path, app: str, mode: str) -> None:
    seeded = _seed(tmp_path, app, mode)
    path, original = next(iter(seeded.items()))
    connectors.connect_app(app, mode, tmp_path)

    preview = connectors.restore_app(app, mode, tmp_path, dry_run=True)
    assert preview["verified"] is False and path.read_bytes() != original

    result = connectors.restore_app(app, mode, tmp_path)

    assert path.read_bytes() == original
    assert result["verified"] is True
    assert result["sha256"] == hashlib.sha256(original).hexdigest() == preview["sha256"]
    assert result["sha256"] in result["message"]
    assert Path(result["pre_restore_copy"]).is_file()
    assert result["connected"] is False


@pytest.mark.parametrize(("app", "mode"), FILE_MODES)
def test_unparseable_config_is_refused_and_left_untouched(tmp_path: Path, app: str, mode: str) -> None:
    broken = {"json": b'{"theme": ', "toml": b"[unclosed\nx = = 1\n", "yaml": b"providers:\n\t- bad: [\n",
              "env": None}
    edit = _edits(tmp_path, app, mode)[0]
    data = broken[edit["format"]]
    if data is None:
        pytest.skip("a KEY=VALUE file has no unparseable form")
    edit["path"].parent.mkdir(parents=True, exist_ok=True)
    edit["path"].write_bytes(data)
    before = _tree(tmp_path)

    with pytest.raises(connectors.ConnectorError, match="left untouched"):
        connectors.connect_app(app, mode, tmp_path)

    assert _tree(tmp_path) == before
    status = connectors.status_app(app, mode, tmp_path)
    assert status["connected"] is False and status["error"]


@pytest.mark.parametrize(("app", "mode"), _copy_paste_modes())
def test_copy_paste_connectors_write_nothing_and_say_so(tmp_path: Path, app: str, mode: str) -> None:
    result = connectors.connect_app(app, mode, tmp_path)

    assert _tree(tmp_path) == {}
    assert result["kind"] == "copy-paste" and result["connected"] is None
    paste = result["copy_paste"]
    assert paste["where"] and (paste["settings"] or paste["snippet"])
    assert "UI" in result["message"]
    with pytest.raises(connectors.ConnectorError, match="copy-paste"):
        connectors.restore_app(app, mode, tmp_path)


def test_backups_are_never_overwritten_and_any_one_can_be_restored(tmp_path: Path) -> None:
    path = tmp_path / ".cursor" / "mcp.json"
    path.parent.mkdir()
    path.write_text('{"a": 1}\n', encoding="utf-8")
    first = connectors.connect_app("cursor", "mcp", tmp_path)["backup_path"]
    connectors.disconnect_app("cursor", "mcp", tmp_path)
    path.write_text('{"a": 2}\n', encoding="utf-8")
    second = connectors.connect_app("cursor", "mcp", tmp_path)["backup_path"]

    assert first != second
    assert Path(first).read_text(encoding="utf-8") == '{"a": 1}\n'
    assert Path(second).read_text(encoding="utf-8") == '{"a": 2}\n'

    oldest = connectors.restore_app("cursor", "mcp", tmp_path, backup="oldest")
    assert oldest["backup_path"] == first and path.read_text(encoding="utf-8") == '{"a": 1}\n'
    named = connectors.restore_app("cursor", "mcp", tmp_path, backup=Path(second).name)
    assert named["backup_path"] == second and path.read_text(encoding="utf-8") == '{"a": 2}\n'
    assert len(list(path.parent.glob("mcp.json.bak.*"))) == 2
    with pytest.raises(connectors.ConnectorError, match="no such backup"):
        connectors.restore_app("cursor", "mcp", tmp_path, backup="mcp.json.bak.nope")


def test_restore_without_a_backup_is_refused(tmp_path: Path) -> None:
    with pytest.raises(connectors.ConnectorError, match="no backup"):
        connectors.restore_app("cursor", "mcp", tmp_path)


def test_formatting_bom_and_crlf_survive_a_round_trip(tmp_path: Path) -> None:
    path = tmp_path / ".gemini" / "config" / "mcp_config.json"
    path.parent.mkdir(parents=True)
    original = b'\xef\xbb\xbf{\r\n    "mcpServers": {\r\n        "other": {"command": "x"}\r\n    }\r\n}'
    path.write_bytes(original)

    connectors.connect_app("antigravity", None, tmp_path)

    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and b"\n" not in raw.replace(b"\r\n", b"")
    assert _parse(path)["mcpServers"]["other"] == {"command": "x"}
    assert b'\r\n        "mipmoe"' in raw
    connectors.disconnect_app("antigravity", None, tmp_path)
    assert path.read_bytes() == original


def test_large_file_without_trailing_newline_and_one_line_crlf_file(tmp_path: Path) -> None:
    claude = tmp_path / ".claude.json"
    body = ",\n".join(f'  "key{i}": {{"n": {i}, "s": "v\\u00e9{i}"}}' for i in range(400))
    original = ('{\n' + body + ',\n  "mcpServers": {\n    "other": {\n      "command": "x"\n    }\n  }\n}').encode()
    claude.write_bytes(original)
    connectors.connect_app("claude", "mcp", tmp_path)
    assert set(_parse(claude)["mcpServers"]) == {"mipmoe", "other"}
    assert not claude.read_bytes().endswith(b"\n")
    connectors.disconnect_app("claude", "mcp", tmp_path)
    assert claude.read_bytes() == original

    opencode = tmp_path / ".config" / "opencode" / "opencode.json"
    opencode.parent.mkdir(parents=True)
    one_line = b'{"$schema":"https://opencode.ai/config.json","provider":{"x":{"name":"X"}}}\r\n'
    opencode.write_bytes(one_line)
    connectors.connect_app("opencode", "provider", tmp_path)
    assert opencode.read_bytes().count(b"\n") == 1 and set(_parse(opencode)["provider"]) == {"mipmoe", "x"}
    connectors.disconnect_app("opencode", "provider", tmp_path)
    assert opencode.read_bytes() == one_line


def test_dry_run_diff_never_echoes_an_existing_secret(tmp_path: Path) -> None:
    path = tmp_path / ".config" / "opencode" / "opencode.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"provider": {"x": {"options": {"apiKey": "sk-live-SENTINEL"}}}}', encoding="utf-8")

    result = connectors.connect_app("opencode", "provider", tmp_path, dry_run=True)

    assert "SENTINEL" not in json.dumps(result)
    assert "<redacted>" in result["diff"] and "mipmoe" in result["diff"]


# --- per-app shape ----------------------------------------------------------


def test_claude_default_is_the_mcp_registration_and_touches_no_login(tmp_path: Path) -> None:
    info = connectors.app_info("claude", tmp_path)
    assert info["default_mode"] == "mcp" and info["hybrid_mode"] == "mcp"

    result = connectors.connect_app("claude", None, tmp_path)

    assert result["mode"] == "mcp" and result["config_path"] == str(tmp_path / ".claude.json")
    assert _parse(tmp_path / ".claude.json")["mcpServers"]["mipmoe"] == {
        "type": "stdio", "command": "mipmoe", "args": ["mcp-server"],
    }
    assert not (tmp_path / ".claude").exists()


def test_claude_base_url_mode_is_opt_in_and_uses_a_placeholder_token(tmp_path: Path) -> None:
    status = connectors.status_app("claude", "base-url", tmp_path)
    assert status["opt_in"] is True and status["subscription_safe"] is False

    result = connectors.connect_app("claude", "base-url", tmp_path)

    env = _parse(tmp_path / ".claude" / "settings.json")["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8081"
    assert env["ANTHROPIC_AUTH_TOKEN"] == app_table.LOCAL_KEY
    assert any("does not support" in warning for warning in result["warnings"])


def test_claude_base_url_refuses_to_touch_an_existing_token(tmp_path: Path) -> None:
    path = tmp_path / ".claude" / "settings.json"
    path.parent.mkdir()
    original = '{"env": {"ANTHROPIC_AUTH_TOKEN": "user-token-SENTINEL"}}'
    path.write_text(original, encoding="utf-8")

    with pytest.raises(connectors.ConnectorError) as raised:
        connectors.connect_app("claude", "base-url", tmp_path)

    assert "SENTINEL" not in str(raised.value)
    assert path.read_text(encoding="utf-8") == original
    assert not list(path.parent.glob("settings.json.bak.*"))


def test_replaced_user_values_come_back_on_disconnect(tmp_path: Path) -> None:
    path = tmp_path / ".claude" / "settings.json"
    path.parent.mkdir()
    original = '{\n  "env": {\n    "ANTHROPIC_MODEL": "user-choice",\n    "OTHER": "1"\n  }\n}\n'
    path.write_text(original, encoding="utf-8")

    connectors.connect_app("claude", "base-url", tmp_path)
    assert _parse(path)["env"]["ANTHROPIC_MODEL"] == app_table.CLAUDE_ALIAS
    connectors.disconnect_app("claude", "base-url", tmp_path)

    assert path.read_text(encoding="utf-8") == original
    assert not (tmp_path / ".mipmoe" / "connector-state.json").exists()


def test_codex_provider_profile_and_untouched_default(tmp_path: Path) -> None:
    _seed(tmp_path, "codex", "profile")

    connectors.connect_app("codex", None, tmp_path)

    config = tomllib.loads((tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8"))
    assert config["model_provider"] == "openai" and config["model"] == "user-model"
    assert config["model_providers"]["other"] == {"name": "Other"}
    provider = config["model_providers"]["mipmoe"]
    assert provider["base_url"] == "http://127.0.0.1:8081/v1"
    assert provider["wire_api"] == "responses" and provider["env_key"] == "MIPMOE_API_KEY"
    assert "profiles" not in config
    profile = tomllib.loads((tmp_path / ".codex" / "mipmoe.config.toml").read_text(encoding="utf-8"))
    assert profile["model_provider"] == "mipmoe" and profile["model"] == connectors.model_id()
    assert profile["model_context_window"] >= 64_000


def test_codex_refuses_a_profile_file_it_did_not_create(tmp_path: Path) -> None:
    profile = tmp_path / ".codex" / "mipmoe.config.toml"
    profile.parent.mkdir()
    profile.write_text('model = "mine"\n', encoding="utf-8")

    with pytest.raises(connectors.ConnectorError, match="not created by MipMoE"):
        connectors.connect_app("codex", "profile", tmp_path)

    assert profile.read_text(encoding="utf-8") == 'model = "mine"\n'
    assert not (tmp_path / ".codex" / "config.toml").exists()


def test_codex_mcp_mode_registers_the_stdio_server(tmp_path: Path) -> None:
    connectors.connect_app("codex", "mcp", tmp_path)
    config = tomllib.loads((tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8"))
    assert config["mcp_servers"]["mipmoe"]["command"] == "mipmoe"
    assert config["mcp_servers"]["mipmoe"]["args"] == ["mcp-server"]


def test_hermes_yaml_provider_context_floor_timeout_and_mcp(tmp_path: Path) -> None:
    yaml = pytest.importorskip("yaml")
    path = Path(connectors.status_app("hermes", None, tmp_path)["config_path"])
    assert path.name == "config.yaml" and path.is_relative_to(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(SEEDS["yaml"].replace("\n", "\r\n").encode("utf-8"))

    connectors.connect_app("hermes", None, tmp_path)

    raw = path.read_bytes()
    assert b"\n" not in raw.replace(b"\r\n", b"")
    data = yaml.safe_load(raw.decode("utf-8"))
    assert data["model"] == "user-model" and data["providers"]["other"]["api"]
    provider = data["providers"]["mipmoe"]
    assert provider["api"] == "http://127.0.0.1:8081/v1"
    assert provider["request_timeout_seconds"] == 1800
    assert provider["models"][connectors.model_id()]["context_length"] >= 64_000
    assert data["mcp_servers"]["mipmoe"] == {"command": "mipmoe", "args": ["mcp-server"]}
    assert not list(path.parent.glob(".env*"))


def test_openclaw_providers_context_and_failover(tmp_path: Path) -> None:
    path = tmp_path / ".openclaw" / "openclaw.json"
    path.parent.mkdir()
    original = '{\n  "agents": {"defaults": {"model": {"primary": "vendor/big", "fallbacks": ["vendor/small"]}}}\n}\n'
    path.write_text(original, encoding="utf-8")
    model = connectors.model_id()

    connectors.connect_app("openclaw", None, tmp_path)

    data = _parse(path)
    openai = data["models"]["providers"]["mipmoe"]
    ollama = data["models"]["providers"]["mipmoe-ollama"]
    assert openai["baseUrl"] == "http://127.0.0.1:8081/v1" and openai["api"] == "openai-completions"
    assert openai["models"][0]["contextTokens"] >= 64_000
    assert ollama["baseUrl"] == "http://127.0.0.1:8081" and ollama["api"] == "ollama"
    assert ollama["models"][0]["params"]["num_ctx"] >= 64_000
    assert ollama["models"][0]["contextTokens"] >= 64_000
    assert data["agents"]["defaults"]["model"] == {
        "primary": f"mipmoe/{model}",
        "fallbacks": [f"mipmoe-ollama/{model}", "vendor/big", "vendor/small"],
    }
    assert "contextTokens" not in data["agents"]["defaults"]
    assert connectors.connect_app("openclaw", None, tmp_path)["changed"] is False

    connectors.disconnect_app("openclaw", None, tmp_path)
    assert path.read_text(encoding="utf-8") == original


def test_openclaw_mcp_mode_uses_the_documented_key(tmp_path: Path) -> None:
    connectors.connect_app("openclaw", "mcp", tmp_path)
    data = _parse(tmp_path / ".openclaw" / "openclaw.json")
    assert data == {"mcp": {"servers": {"mipmoe": {"command": "mipmoe", "args": ["mcp-server"]}}}}


def test_opencode_provider_timeouts_and_context_metadata(tmp_path: Path) -> None:
    connectors.connect_app("opencode", None, tmp_path)
    provider = _parse(tmp_path / ".config" / "opencode" / "opencode.json")["provider"]["mipmoe"]
    assert provider["options"] == {
        "baseURL": "http://127.0.0.1:8081/v1", "headerTimeout": 600000, "chunkTimeout": False,
    }
    assert provider["models"][connectors.model_id()]["limit"]["context"] == connectors.context_length()


def test_opencode_v2_providers_shape_is_refused_not_guessed(tmp_path: Path) -> None:
    path = tmp_path / ".config" / "opencode" / "opencode.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"providers": {}}', encoding="utf-8")
    with pytest.raises(connectors.ConnectorError, match="V2"):
        connectors.connect_app("opencode", "provider", tmp_path)
    assert path.read_text(encoding="utf-8") == '{"providers": {}}'


def test_opencode_mcp_follows_the_shape_already_in_the_file(tmp_path: Path) -> None:
    path = tmp_path / ".config" / "opencode" / "opencode.json"
    connectors.connect_app("opencode", "mcp", tmp_path)
    assert _parse(path)["mcp"]["mipmoe"] == {
        "type": "local", "command": ["mipmoe", "mcp-server"], "enabled": True,
    }
    path.write_text('{"mcp": {"servers": {"x": {"type": "local", "command": ["x"]}}}}', encoding="utf-8")
    connectors.connect_app("opencode", "mcp", tmp_path)
    assert _parse(path)["mcp"]["servers"]["mipmoe"] == {"type": "local", "command": ["mipmoe", "mcp-server"]}


def test_opencode_jsonc_file_is_used_when_it_is_the_one_that_exists(tmp_path: Path) -> None:
    path = tmp_path / ".config" / "opencode" / "opencode.jsonc"
    path.parent.mkdir(parents=True)
    path.write_text('{\n  /* block */ "theme": "x" // trailing\n}\n', encoding="utf-8")
    result = connectors.connect_app("opencode", "provider", tmp_path)
    assert result["config_path"] == str(path)
    assert "/* block */" in path.read_text(encoding="utf-8") and "// trailing" in path.read_text(encoding="utf-8")


def test_json5_only_syntax_is_refused_rather_than_rewritten(tmp_path: Path) -> None:
    path = tmp_path / ".openclaw" / "openclaw.json"
    path.parent.mkdir()
    original = "{\n  agents: { defaults: {} },\n}\n"
    path.write_text(original, encoding="utf-8")
    with pytest.raises(connectors.ConnectorError, match="left untouched"):
        connectors.connect_app("openclaw", None, tmp_path)
    assert path.read_text(encoding="utf-8") == original and len(list(path.parent.iterdir())) == 1


def test_small_mcp_files_for_antigravity_cursor_cline_pi(tmp_path: Path) -> None:
    expected = {
        ("antigravity", "mcp"): tmp_path / ".gemini" / "config" / "mcp_config.json",
        ("cursor", "mcp"): tmp_path / ".cursor" / "mcp.json",
        ("cline", "mcp"): tmp_path / ".cline" / "data" / "settings" / "cline_mcp_settings.json",
        ("pi", "mcp"): tmp_path / ".pi" / "agent" / "mcp.json",
    }
    for (app, mode), path in expected.items():
        result = connectors.connect_app(app, mode, tmp_path)
        assert result["config_path"] == str(path)
        entry = _parse(path)["mcpServers"]["mipmoe"]
        assert entry["command"] == "mipmoe" and entry["args"] == ["mcp-server"]
    pi = connectors.connect_app("pi", "provider", tmp_path)
    provider = _parse(Path(pi["config_path"]))["providers"]["mipmoe"]
    assert provider["api"] == "openai-completions" and provider["models"][0]["contextWindow"] >= 64_000


def test_every_app_lists_sources_and_unverified_keys_are_not_written(tmp_path: Path) -> None:
    for info in connectors.list_apps(tmp_path):
        assert info["sources"] and all(url.startswith("https://") for url in info["sources"])
        assert {mode["mode"] for mode in info["modes"]} >= {info["default_mode"]}
    for app, mode in FILE_MODES:
        connectors.connect_app(app, mode, tmp_path)
    written = "\n".join(data.decode("utf-8") for data in _tree(tmp_path).values())
    for dropped in ("[profiles.", "HERMES_API_TIMEOUT", '"package"', '"chat"'):
        assert dropped not in written


# --- live probe (HTTP client and process spawn are injected) ----------------

REPLIES = {
    "openai-chat": {"choices": [{"message": {"role": "assistant", "content": "p"}}]},
    "openai-responses": {"object": "response", "output": []},
    "anthropic-messages": {"type": "message", "content": []},
    "ollama": {"message": {"role": "assistant", "content": "p"}},
}
ROUTES = {
    "openai-chat": "/v1/chat/completions",
    "openai-responses": "/v1/responses",
    "anthropic-messages": "/v1/messages",
    "ollama": "/api/chat",
}


@pytest.mark.parametrize(
    ("app", "mode", "protocol"),
    [
        ("codex", "profile", "openai-responses"),
        ("opencode", "provider", "openai-chat"),
        ("hermes", "provider", "openai-chat"),
        ("claude", "base-url", "anthropic-messages"),
        ("anthropic", None, "anthropic-messages"),
        ("ollama", None, "ollama"),
    ],
)
def test_probe_speaks_the_protocol_the_app_will_use(app: str, mode: str | None, protocol: str) -> None:
    calls: list[tuple] = []

    def http(method: str, url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, bytes]:
        calls.append((method, url, headers, json.loads(body)))
        return 200, json.dumps(REPLIES[protocol]).encode()

    report = connectors.probe(app, mode, base_url="http://probe.test:9", http=http)

    assert report["protocol"] == protocol
    assert report["reachable"] is True and report["protocol_ok"] is True and report["error"] is None
    (method, url, headers, body), = calls
    assert method == "POST" and url == "http://probe.test:9" + ROUTES[protocol]
    assert body["model"]
    secrets = {v for k, v in headers.items() if k.lower() in ("authorization", "x-api-key")}
    assert secrets <= {app_table.LOCAL_KEY, f"Bearer {app_table.LOCAL_KEY}"}


def test_probe_reports_unreachable_and_wrong_protocol_separately() -> None:
    def refused(*_args) -> tuple[int, bytes]:
        raise ConnectionRefusedError("connection refused")

    down = connectors.probe("opencode", http=refused)
    assert down["reachable"] is False and down["protocol_ok"] is False
    assert "ConnectionRefusedError" in down["error"]

    wrong = connectors.probe("opencode", http=lambda *_a: (404, b'{"detail": "Not Found"}'))
    assert wrong["reachable"] is True and wrong["protocol_ok"] is False and "HTTP 404" in wrong["error"]

    garbage = connectors.probe("opencode", http=lambda *_a: (200, b"<html>"))
    assert garbage["reachable"] is True and garbage["protocol_ok"] is False

    assert connectors.probe("opencode", base_url="file:///etc")["error"].startswith("base URL must be http")


def test_probe_mcp_sends_initialize_over_stdio() -> None:
    seen: list[tuple] = []

    def spawn(argv: list, stdin: bytes, timeout: float) -> bytes:
        seen.append((argv, json.loads(stdin)))
        reply = {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-06-18", "serverInfo": {}}}
        return (json.dumps(reply) + "\n").encode()

    report = connectors.probe("claude", spawn=spawn)

    assert report["protocol"] == "mcp-stdio" and report["reachable"] and report["protocol_ok"]
    (argv, request), = seen
    assert argv == ["mipmoe", "mcp-server"] and request["method"] == "initialize"

    silent = connectors.probe("claude", spawn=lambda *_a: b"")
    assert silent["reachable"] is False and silent["protocol_ok"] is False and silent["error"]


# --- legacy surface stays frozen --------------------------------------------


def test_legacy_ids_are_frozen_and_new_apps_are_v2_only() -> None:
    assert connectors.CONNECTOR_IDS == ("opencode", "claude", "antigravity", "openai-ide", "hermes", "openclaw")
    assert "hermes-legacy" not in connectors.APP_IDS and "openclaw-legacy" not in connectors.APP_IDS
    with pytest.raises(connectors.ConnectorError, match="unknown connector"):
        connectors.connect("codex")
    with pytest.raises(connectors.ConnectorError, match="unknown mode"):
        connectors.connect_app("codex", "nope")
