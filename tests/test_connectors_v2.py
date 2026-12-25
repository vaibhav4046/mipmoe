"""v2 connectors: every test runs against a temporary home, never the real one."""
from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

import pytest

from apex_harness import connectors
from apex_harness.connectors import apps as app_table
from apex_harness.connectors import textedit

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
        "cursor", "cline", "roo", "pi", "ollama", "openai", "anthropic", "dsh",
    }
    assert ("codex", "profile") in FILE_MODES and ("claude", "mcp") in FILE_MODES and ("dsh", "provider") in FILE_MODES


@pytest.mark.parametrize(("app", "mode"), FILE_MODES)
def test_every_path_stays_inside_the_injected_home(tmp_path: Path, monkeypatch, app: str, mode: str) -> None:
    for name in ("CODEX_HOME", "HERMES_HOME", "CLAUDE_CONFIG_DIR", "OPENCLAW_CONFIG_PATH",
                 "PI_CODING_AGENT_DIR", "CLINE_DIR", "DSH_HOME"):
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
    assert added and "apex" in result["diff"]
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
    assert b'\r\n        "apex"' in raw
    connectors.disconnect_app("antigravity", None, tmp_path)
    assert path.read_bytes() == original


def test_large_file_without_trailing_newline_and_one_line_crlf_file(tmp_path: Path) -> None:
    claude = tmp_path / ".claude.json"
    body = ",\n".join(f'  "key{i}": {{"n": {i}, "s": "v\\u00e9{i}"}}' for i in range(400))
    original = ('{\n' + body + ',\n  "mcpServers": {\n    "other": {\n      "command": "x"\n    }\n  }\n}').encode()
    claude.write_bytes(original)
    connectors.connect_app("claude", "mcp", tmp_path)
    assert set(_parse(claude)["mcpServers"]) == {"apex", "other"}
    assert not claude.read_bytes().endswith(b"\n")
    connectors.disconnect_app("claude", "mcp", tmp_path)
    assert claude.read_bytes() == original

    opencode = tmp_path / ".config" / "opencode" / "opencode.json"
    opencode.parent.mkdir(parents=True)
    one_line = b'{"$schema":"https://opencode.ai/config.json","provider":{"x":{"name":"X"}}}\r\n'
    opencode.write_bytes(one_line)
    connectors.connect_app("opencode", "provider", tmp_path)
    assert opencode.read_bytes().count(b"\n") == 1 and set(_parse(opencode)["provider"]) == {"apex", "x"}
    connectors.disconnect_app("opencode", "provider", tmp_path)
    assert opencode.read_bytes() == one_line


def test_dry_run_diff_never_echoes_an_existing_secret(tmp_path: Path) -> None:
    path = tmp_path / ".config" / "opencode" / "opencode.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"provider": {"x": {"options": {"apiKey": "sk-live-SENTINEL"}}}}', encoding="utf-8")

    result = connectors.connect_app("opencode", "provider", tmp_path, dry_run=True)

    assert "SENTINEL" not in json.dumps(result)
    assert "<redacted>" in result["diff"] and "apex" in result["diff"]


# --- per-app shape ----------------------------------------------------------


def test_claude_default_is_the_mcp_registration_and_touches_no_login(tmp_path: Path) -> None:
    info = connectors.app_info("claude", tmp_path)
    assert info["default_mode"] == "mcp" and info["hybrid_mode"] == "mcp"

    result = connectors.connect_app("claude", None, tmp_path)

    assert result["mode"] == "mcp" and result["config_path"] == str(tmp_path / ".claude.json")
    assert _parse(tmp_path / ".claude.json")["mcpServers"]["apex"] == {
        "type": "stdio", "command": "apex", "args": ["mcp-server"],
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
    assert not (tmp_path / ".apex" / "connector-state.json").exists()


def test_codex_provider_profile_and_untouched_default(tmp_path: Path) -> None:
    _seed(tmp_path, "codex", "profile")

    connectors.connect_app("codex", None, tmp_path)

    config = tomllib.loads((tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8"))
    assert config["model_provider"] == "openai" and config["model"] == "user-model"
    assert config["model_providers"]["other"] == {"name": "Other"}
    provider = config["model_providers"]["apex"]
    assert provider["base_url"] == "http://127.0.0.1:8081/v1"
    assert provider["wire_api"] == "responses" and provider["env_key"] == "APEX_API_KEY"
    assert "profiles" not in config
    profile = tomllib.loads((tmp_path / ".codex" / "apex_harness.config.toml").read_text(encoding="utf-8"))
    assert profile["model_provider"] == "apex" and profile["model"] == connectors.model_id()
    assert profile["model_context_window"] >= 64_000


def test_codex_refuses_a_profile_file_it_did_not_create(tmp_path: Path) -> None:
    profile = tmp_path / ".codex" / "apex_harness.config.toml"
    profile.parent.mkdir()
    profile.write_text('model = "mine"\n', encoding="utf-8")

    with pytest.raises(connectors.ConnectorError, match="not created by Apex"):
        connectors.connect_app("codex", "profile", tmp_path)

    assert profile.read_text(encoding="utf-8") == 'model = "mine"\n'
    assert not (tmp_path / ".codex" / "config.toml").exists()


def test_codex_mcp_mode_registers_the_stdio_server(tmp_path: Path) -> None:
    connectors.connect_app("codex", "mcp", tmp_path)
    config = tomllib.loads((tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8"))
    assert config["mcp_servers"]["apex"]["command"] == "apex"
    assert config["mcp_servers"]["apex"]["args"] == ["mcp-server"]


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
    provider = data["providers"]["apex"]
    assert provider["api"] == "http://127.0.0.1:8081/v1"
    assert provider["request_timeout_seconds"] == 1800
    assert provider["models"][connectors.model_id()]["context_length"] >= 64_000
    assert data["mcp_servers"]["apex"] == {"command": "apex", "args": ["mcp-server"]}
    assert not list(path.parent.glob(".env*"))


def test_openclaw_providers_context_and_failover(tmp_path: Path) -> None:
    path = tmp_path / ".openclaw" / "openclaw.json"
    path.parent.mkdir()
    original = '{\n  "agents": {"defaults": {"model": {"primary": "vendor/big", "fallbacks": ["vendor/small"]}}}\n}\n'
    path.write_text(original, encoding="utf-8")
    model = connectors.model_id()

    connectors.connect_app("openclaw", None, tmp_path)

    data = _parse(path)
    openai = data["models"]["providers"]["apex"]
    ollama = data["models"]["providers"]["apex-ollama"]
    assert openai["baseUrl"] == "http://127.0.0.1:8081/v1" and openai["api"] == "openai-completions"
    assert openai["models"][0]["contextTokens"] >= 64_000
    assert ollama["baseUrl"] == "http://127.0.0.1:8081" and ollama["api"] == "ollama"
    assert ollama["models"][0]["params"]["num_ctx"] >= 64_000
    assert ollama["models"][0]["contextTokens"] >= 64_000
    assert data["agents"]["defaults"]["model"] == {
        "primary": f"apex/{model}",
        "fallbacks": [f"apex-ollama/{model}", "vendor/big", "vendor/small"],
    }
    assert "contextTokens" not in data["agents"]["defaults"]
    assert connectors.connect_app("openclaw", None, tmp_path)["changed"] is False

    connectors.disconnect_app("openclaw", None, tmp_path)
    assert path.read_text(encoding="utf-8") == original


def test_openclaw_mcp_mode_uses_the_documented_key(tmp_path: Path) -> None:
    connectors.connect_app("openclaw", "mcp", tmp_path)
    data = _parse(tmp_path / ".openclaw" / "openclaw.json")
    assert data == {"mcp": {"servers": {"apex": {"command": "apex", "args": ["mcp-server"]}}}}


def test_opencode_provider_timeouts_and_context_metadata(tmp_path: Path) -> None:
    connectors.connect_app("opencode", None, tmp_path)
    provider = _parse(tmp_path / ".config" / "opencode" / "opencode.json")["provider"]["apex"]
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
    assert _parse(path)["mcp"]["apex"] == {
        "type": "local", "command": ["apex", "mcp-server"], "enabled": True,
    }
    path.write_text('{"mcp": {"servers": {"x": {"type": "local", "command": ["x"]}}}}', encoding="utf-8")
    connectors.connect_app("opencode", "mcp", tmp_path)
    assert _parse(path)["mcp"]["servers"]["apex"] == {"type": "local", "command": ["apex", "mcp-server"]}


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
        entry = _parse(path)["mcpServers"]["apex"]
        assert entry["command"] == "apex" and entry["args"] == ["mcp-server"]
    pi = connectors.connect_app("pi", "provider", tmp_path)
    provider = _parse(Path(pi["config_path"]))["providers"]["apex"]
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


# --- DeepSeek Harness: settings.yaml, section llm-pi-ai -----------------------

DSH_USER = (
    "# my dsh settings\n"
    "agent-default-model:\n"
    "  provider: deepseek-official\n"
    "  model: deepseek-v4-flash\n"
    "llm-pi-ai:\n"
    "  providers:\n"
    "    other:\n"
    "      apiKeyEnv: OTHER_KEY  # keep me\n"
    "ui:\n"
    "  theme: dark\n"
)


def _dsh_file(home: Path, text: str) -> Path:
    path = home / ".dsh" / "settings.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def test_dsh_provider_has_the_served_model_window_and_output_limit(tmp_path: Path, monkeypatch) -> None:
    yaml = pytest.importorskip("yaml")
    from apex_harness.connectors import core

    monkeypatch.setattr(core, "served", lambda home=None: ("cascade3-30b-a3b", "Cascade 3", 8192))
    path = _dsh_file(tmp_path, DSH_USER.replace("\n", "\r\n"))

    result = connectors.connect_app("dsh", None, tmp_path)

    raw = path.read_bytes()
    assert result["config_path"] == str(path) and b"\n" not in raw.replace(b"\r\n", b"")
    data = yaml.safe_load(raw.decode("utf-8"))
    before = yaml.safe_load(DSH_USER)
    assert data["agent-default-model"] == before["agent-default-model"] and data["ui"] == before["ui"]
    assert data["llm-pi-ai"]["providers"]["other"] == {"apiKeyEnv": "OTHER_KEY"}
    assert data["llm-pi-ai"]["providers"]["apex"] == {
        "displayName": "Apex Local",
        "api": "openai-completions",
        "baseURL": "http://127.0.0.1:8081/v1",
        "headers": {"Authorization": f"Bearer {app_table.LOCAL_KEY}"},
        "timeoutMs": 1_800_000,
        "streamIdleTimeoutMs": 1_800_000,
        "models": [{"id": "cascade3-30b-a3b", "name": "Cascade 3", "contextWindow": 8192, "maxTokens": 2048}],
    }
    assert any("cascade3-30b-a3b" in step for step in result["next_steps"])
    assert not (tmp_path / ".dsh" / ".credentials.yaml").exists()
    assert connectors.connect_app("dsh", None, tmp_path)["changed"] is False

    connectors.disconnect_app("dsh", None, tmp_path)
    assert path.read_bytes() == DSH_USER.replace("\n", "\r\n").encode("utf-8")


@pytest.mark.parametrize("original", [
    "llm-pi-ai:\n",
    "llm-pi-ai:\n  # nothing yet\nui:\n  theme: dark\n",
    "llm-pi-ai:\n    other: 1\n",
    "llm-pi-ai:\n  providers:\nui:\n  theme: dark\n",
    "llm-pi-ai:\n  providers:",
])
def test_dsh_creates_only_the_levels_that_are_missing(tmp_path: Path, original: str) -> None:
    yaml = pytest.importorskip("yaml")
    path = _dsh_file(tmp_path, original)

    connectors.connect_app("dsh", None, tmp_path)

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["llm-pi-ai"]["providers"]["apex"]["api"] == "openai-completions"
    assert connectors.connect_app("dsh", None, tmp_path)["changed"] is False
    connectors.disconnect_app("dsh", None, tmp_path)
    after = path.read_text(encoding="utf-8")
    assert after == original if original.endswith("\n") else after == original + "\n"


def test_dsh_disconnect_keeps_a_provider_that_the_user_added_later(tmp_path: Path) -> None:
    yaml = pytest.importorskip("yaml")
    connectors.connect_app("dsh", None, tmp_path)
    path = tmp_path / ".dsh" / "settings.yaml"
    text = path.read_text(encoding="utf-8")
    assert "  providers:\n" in text
    path.write_text(text.replace("  providers:\n", "  providers:\n    mine:\n      api: x\n"), encoding="utf-8")

    connectors.disconnect_app("dsh", None, tmp_path)

    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {"llm-pi-ai": {"providers": {"mine": {"api": "x"}}}}


@pytest.mark.parametrize("original", [
    "llm-pi-ai: {}\n",
    "llm-pi-ai:\n  providers: {}\n",
    "llm-pi-ai:\n  providers:\n  - a\n",
])
def test_dsh_refuses_a_shape_that_it_cannot_merge(tmp_path: Path, original: str) -> None:
    path = _dsh_file(tmp_path, original)

    with pytest.raises(connectors.ConnectorError, match="left untouched"):
        connectors.connect_app("dsh", None, tmp_path)

    assert path.read_text(encoding="utf-8") == original and len(list(path.parent.iterdir())) == 1


def test_dsh_home_override_and_the_key_after_rotate(tmp_path: Path, monkeypatch) -> None:
    from apex_harness.connectors import core

    table = app_table.build(tmp_path, {"DSH_HOME": str(tmp_path / "elsewhere")}, "m", "M", 32768)
    assert table["dsh"]["modes"]["provider"]["edits"][0]["path"] == tmp_path / "elsewhere" / "settings.yaml"

    key = "apex-" + "k" * 43
    monkeypatch.setattr(core, "_key", lambda: key)
    result = connectors.connect_app("dsh", None, tmp_path)

    assert key in (tmp_path / ".dsh" / "settings.yaml").read_text(encoding="utf-8")
    assert key not in json.dumps(result) and key not in json.dumps(connectors.app_info("dsh", tmp_path))
    assert connectors.apps_with_key(key, tmp_path) == ["connect dsh --mode provider"]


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
        ("dsh", "provider", "openai-chat"),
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
    assert argv == ["apex", "mcp-server"] and request["method"] == "initialize"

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


def test_connect_writes_the_model_and_window_that_are_served(tmp_path: Path, monkeypatch) -> None:
    """A tool that is told a larger window than the engine has sends requests that do not fit."""
    from apex_harness.connectors import core

    monkeypatch.setattr(core, "served", lambda home=None: ("cascade3-30b-a3b", "Nemotron-Labs-Cascade-3-30B-A3B", 32768))
    table = connectors.specs(tmp_path)[1]

    def value(app: str, key: str):
        for edit in table[app]["modes"]["provider"]["edits"]:
            for op in edit["ops"]:
                if isinstance(op, tuple) and len(op) > 2 and isinstance(op[2], dict) and key in repr(op[2]):
                    return op[2]
        raise AssertionError(f"no {key} for {app}")

    opencode = value("opencode", "limit")["models"]["cascade3-30b-a3b"]
    assert opencode["limit"] == {"context": 32768, "output": 8192} and "(32K context)" in opencode["name"]
    assert value("openclaw", "contextWindow")["models"][0]["contextWindow"] == 32768
    hermes = table["hermes"]["modes"]["provider"]
    assert any("64,000" in line for line in hermes.get("warnings", []))


def test_the_served_model_comes_from_the_running_engine(monkeypatch) -> None:
    from apex_harness.connectors import core

    monkeypatch.delenv("APEX_HOME", raising=False)
    monkeypatch.setattr(core, "running_engine", lambda: ("Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0.gguf", 16384))
    assert core.served() == ("cascade3-30b-a3b", "Nemotron-Labs-Cascade-3-30B-A3B", 16384)
    monkeypatch.setattr(core, "running_engine", lambda: ("my-own-model.gguf", 8192))
    assert core.served() == ("my-own-model", "my-own-model", 8192)



# --- found with a real Hermes (25 Dec 2026): a clean install took the provider and still had no model --------------------------


@pytest.mark.parametrize("before", [None, "providers:\n  other:\n    api: http://example.invalid/v1\n"], ids=["no file", "no model"])
def test_hermes_with_no_model_gets_ours_and_disconnect_takes_it_away(tmp_path: Path, before: str | None) -> None:
    yaml = pytest.importorskip("yaml")
    path = Path(connectors.status_app("hermes", None, tmp_path)["config_path"])
    path.parent.mkdir(parents=True)
    if before:
        path.write_bytes(before.encode())
    connectors.connect_app("hermes", None, tmp_path)
    assert yaml.safe_load(path.read_text("utf-8"))["model"] == {"provider": "apex", "default": connectors.model_id()}
    connectors.connect_app("hermes", None, tmp_path)      # twice: the same file, not two model keys
    assert path.read_text("utf-8").count("\nmodel:") <= 1 and yaml.safe_load(path.read_text("utf-8"))["model"]["provider"] == "apex"
    connectors.disconnect_app("hermes", None, tmp_path)
    assert "model" not in (yaml.safe_load(path.read_text("utf-8")) or {}) if path.exists() else True


def test_connect_says_when_nothing_answers_and_when_apex_is_not_a_command(monkeypatch) -> None:
    import httpx

    from apex_harness.connectors import core

    def refuse(*_args, **_kwargs):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", refuse)
    monkeypatch.setattr(core.shutil, "which", lambda _name: None)
    assert "apex serve-api" in core.gateway_warning() and "PATH" in core.mcp_warning()
    monkeypatch.setattr(httpx, "get", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(core.shutil, "which", lambda _name: "apex")
    assert core.gateway_warning() == "" == core.mcp_warning()
