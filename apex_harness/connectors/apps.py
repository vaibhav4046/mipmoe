"""Connector table: which file each app reads and exactly what Apex adds.

Key names were checked against each project's current docs/source on
2026-12-21 (``SOURCES``). Keys that could not be confirmed are not written;
they are listed in ``UNVERIFIED`` so the CLI/UI can say so.

An app has one or more modes. A mode is either ``file`` (a list of edits the
engine in ``core`` applies reversibly) or ``copy-paste`` (configuration lives
in the app's UI, so the connector only returns the exact values to paste).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Mapping

from ..auth import PLACEHOLDER_KEY, SHOW_COMMAND, TOKEN_RE, token_path
from .textedit import MARK, SECTION_MARK

API_BASE = "http://127.0.0.1:8081"
OPENAI_BASE = f"{API_BASE}/v1"
LOCAL_KEY = PLACEHOLDER_KEY  # not a secret: written only while sign-in is off
API_KEY_ENV = "APEX_API_KEY"
MIN_CONTEXT_TOKENS = 64_000
MAX_OUTPUT_TOKENS = 32_768
REQUEST_TIMEOUT_S = 1800
CLAUDE_ALIAS = "claude-sonnet-4-5"
CLAUDE_FAST_ALIAS = "claude-haiku-4-5"
CLAUDE_OPUS_ALIAS = "claude-opus-4-1"
MCP_COMMAND = "apex"
MCP_ARGS = ["mcp-server"]
MCP_ENTRY = {"command": MCP_COMMAND, "args": MCP_ARGS}

SOURCES = {
    "claude": [
        "https://code.claude.com/docs/en/mcp",
        "https://code.claude.com/docs/en/settings",
        "https://code.claude.com/docs/en/authentication",
        "https://code.claude.com/docs/en/llm-gateway",
    ],
    "codex": [
        "https://learn.chatgpt.com/docs/config-file/config-reference",
        "https://learn.chatgpt.com/docs/config-file/config-advanced",
    ],
    "hermes": [
        "https://hermesagent.com/docs/integrations/providers",
        "https://hermesagent.com/docs/reference/environment-variables",
        "https://hermesagent.com/docs/reference/mcp-config-reference",
    ],
    "openclaw": [
        "https://docs.openclaw.ai/gateway/config-tools/custom-providers",
        "https://docs.openclaw.ai/gateway/config-agents/models",
        "https://docs.openclaw.ai/providers/ollama/advanced",
        "https://docs.openclaw.ai/gateway/config-extensions",
    ],
    "opencode": ["https://opencode.ai/docs/config/", "https://opencode.ai/config.json"],
    "dsh": ["https://github.com/deepseek-ai/deepseek-harness"],  # keys read from the installed 0.1.1-rc.2 (MIT)
    "antigravity": ["https://antigravity.google/docs/mcp"],
    "cursor": ["https://docs.grok.com/build/agents-window/mcp"],
    "cline": [
        "https://docs.cline.bot/mcp/configuring-mcp-servers",
        "https://docs.cline.bot/provider-config/openai-compatible",
    ],
    "roo": [
        "https://roocodeinc.github.io/Roo-Code/features/mcp/using-mcp-in-roo",
        "https://roocodeinc.github.io/Roo-Code/providers/openai-compatible",
    ],
    "pi": [
        "https://raw.githubusercontent.com/badlogic/pi-mono/main/packages/coding-agent/docs/models.md",
        "https://raw.githubusercontent.com/badlogic/pi-mono/main/packages/coding-agent/docs/mcp.md",
    ],
    "ollama": ["https://docs.ollama.com/faq"],
    "openai": ["https://raw.githubusercontent.com/openai/openai-python/main/README.md"],
    "anthropic": [
        "https://raw.githubusercontent.com/anthropics/anthropic-sdk-python/main/src/anthropic/_client.py"
    ],
}

# Requested settings that were NOT written because no official source confirmed them.
UNVERIFIED = {
    "codex": [
        "[profiles.apex] in config.toml: no longer read since Codex 0.134.0; "
        "the profile is the separate file apex_harness.config.toml",
        'wire_api = "chat": removed, "responses" is the only value',
    ],
    "hermes": [
        "HERMES_API_TIMEOUT: real but legacy and read from the process env or the "
        "secrets file .env, which Apex never edits; "
        "providers.apex.request_timeout_seconds is written instead",
    ],
    "openclaw": [
        "agents.defaults.contextTokens: not in the docs and OpenClaw rejects unknown "
        "keys; contextTokens is written per model instead",
        "a 64,000-token minimum: OpenClaw documents no such rule (it is still used here as a floor)",
    ],
    "opencode": [
        "V2 'providers.<id>.package' string: two spellings in the docs; the V1 "
        "'provider' shape (still supported) is written",
    ],
    "antigravity": [
        "custom model endpoint: only Gemini-API endpoints are documented, so no model card is written"
    ],
    "cursor": ["'Override OpenAI Base URL': not in the current docs; copy-paste only"],
    "cline": [
        "VS Code extension path of cline_mcp_settings.json (community-sourced only); "
        "the documented Cline CLI path is written",
        "provider settings file schema (providers.json): undocumented; copy-paste only",
    ],
    "roo": [
        "per-OS path of the global mcp_settings.json and the settings-export key names; copy-paste only"
    ],
    "pi": ["the Pi version that introduced built-in MCP (mcp.json)"],
}


def _other_model_refs(existing) -> list[str]:
    """Model refs already configured in OpenClaw, minus Apex's own."""
    if isinstance(existing, str):
        refs = [existing]
    elif isinstance(existing, dict):
        refs = [existing.get("primary"), *(existing.get("fallbacks") or [])]
    else:
        refs = []
    return [ref for ref in refs if isinstance(ref, str) and not ref.startswith("apex")]


def _paste(where: str, settings: dict, snippet: str | None = None, note: str | None = None) -> dict:
    return {"where": where, "settings": settings, "snippet": snippet, "note": note}


def _mcp_snippet(entry: dict) -> str:
    return json.dumps({"mcpServers": {"apex": entry}}, indent=2)


def _json(path: Path, *ops) -> dict:
    return {"path": path, "format": "json", "ops": list(ops)}


def _no_model_of_the_person(path: Path) -> bool:
    """True when this settings file has no top-level ``model``, or only the block that connect wrote."""
    try:
        text = path.read_text("utf-8-sig")
    except FileNotFoundError:
        return True
    except (OSError, UnicodeDecodeError):
        return False
    ours = re.search(rf"(?m)^{re.escape(SECTION_MARK)}\r?\nmodel:", text)
    return bool(ours) or not re.search(r"(?m)^model\s*:", text)


def _set(path: tuple, value, owned: bool = True) -> tuple:
    return ("set", path, value, owned)


def _mcp_mode(title: str, edits: list, **extra) -> dict:
    return {
        "title": title, "kind": "file", "protocol": "mcp-stdio", "subscription_safe": True,
        "summary": "Registers the stdio MCP server 'apex' (apex mcp-server); "
                   "the app keeps its own model and login.",
        "edits": edits, **extra,
    }


def build(home: Path, env: Mapping[str, str], model_id: str, model_name: str, context: int,
          key: str = LOCAL_KEY) -> dict:
    """All connector specs for one config root. Reads no file contents.

    ``key`` is the API key for the gateway. Tools that can fetch it themselves (Codex, OpenCode) get a reference, so
    they follow `apex auth rotate`. The others get the key in their settings file in the user's profile; an
    environment reference would stop them from starting in a shell that does not have the variable.
    """
    signed = key != LOCAL_KEY
    paste_key = f"the token that `{SHOW_COMMAND}` prints" if signed else LOCAL_KEY   # shown on screen, so never the token
    # The true window goes into every tool. Hermes does not start below 64,000, so it alone gets the floor and a warning.
    floored = max(MIN_CONTEXT_TOKENS, context)
    output = min(MAX_OUTPUT_TOKENS, context // 4)
    window = f"{context // 1_000_000}M" if context >= 1_000_000 else f"{context // 1024}K"
    zero_cost = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}

    def env_path(name: str, default: Path) -> Path:
        return Path(env[name]).expanduser() if env.get(name) else default

    claude_dir = env.get("CLAUDE_CONFIG_DIR")
    claude_json = Path(claude_dir) / ".claude.json" if claude_dir else home / ".claude.json"
    claude_settings = env_path("CLAUDE_CONFIG_DIR", home / ".claude") / "settings.json"
    codex_dir = env_path("CODEX_HOME", home / ".codex")
    # Hermes keeps its data dir under %LOCALAPPDATA% on Windows, ~/.hermes elsewhere.
    # (``env`` is empty for an injected home, so tests never see the real LOCALAPPDATA.)
    local_appdata = env_path("LOCALAPPDATA", home / "AppData" / "Local")
    hermes_default = local_appdata / "hermes" if os.name == "nt" else home / ".hermes"
    hermes_yaml = env_path("HERMES_HOME", hermes_default) / "config.yaml"
    openclaw_json = env_path("OPENCLAW_CONFIG_PATH", home / ".openclaw" / "openclaw.json")
    opencode_dir = home / ".config" / "opencode"
    opencode_json = opencode_dir / "opencode.json"
    if not opencode_json.is_file() and (opencode_dir / "opencode.jsonc").is_file():
        opencode_json = opencode_dir / "opencode.jsonc"
    pi_dir = env_path("PI_CODING_AGENT_DIR", home / ".pi" / "agent")
    dsh_yaml = env_path("DSH_HOME", home / ".dsh") / "settings.yaml"
    cline_dir = env_path("CLINE_DIR", home / ".cline")
    cline_mcp = cline_dir / "data" / "settings" / "cline_mcp_settings.json"

    claude_env = {
        "ANTHROPIC_BASE_URL": API_BASE,
        # Without an explicit token Claude Code would send the saved claude.ai
        # login to the base URL; the local key keeps that login off the wire.
        "ANTHROPIC_AUTH_TOKEN": key,
        "ANTHROPIC_MODEL": CLAUDE_ALIAS,
        "ANTHROPIC_SMALL_FAST_MODEL": CLAUDE_FAST_ALIAS,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": CLAUDE_ALIAS,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": CLAUDE_FAST_ALIAS,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": CLAUDE_OPUS_ALIAS,
    }

    def claude_guard(doc: dict) -> str | None:
        env_block = doc.get("env")
        token = env_block.get("ANTHROPIC_AUTH_TOKEN") if isinstance(env_block, dict) else None
        if token not in (None, key) and not (isinstance(token, str) and (token == LOCAL_KEY or TOKEN_RE.fullmatch(token))):
            return (
                "settings.json already defines ANTHROPIC_AUTH_TOKEN; Apex never overwrites or "
                "copies a credential. Remove it yourself or use the default 'mcp' mode"
            )
        return None

    def openclaw_model(existing) -> dict:
        return {
            "primary": f"apex/{model_id}",
            "fallbacks": [f"apex-ollama/{model_id}", *_other_model_refs(existing)],
        }

    def opencode_provider_guard(doc: dict) -> str | None:
        if "providers" in doc:
            return (
                "this opencode config uses the V2 'providers' shape, whose 'package' value "
                "Apex could not verify; add the provider by hand or use the 'mcp' mode"
            )
        return None

    def opencode_mcp_ops(doc: dict) -> list:
        command = [MCP_COMMAND, *MCP_ARGS]
        mcp = doc.get("mcp")
        if isinstance(mcp, dict) and isinstance(mcp.get("servers"), dict):  # V2 shape
            return [_set(("mcp", "servers", "apex"), {"type": "local", "command": command})]
        return [_set(("mcp", "apex"), {"type": "local", "command": command, "enabled": True})]

    openai_values = {
        "Base URL": OPENAI_BASE, "API key": paste_key, "Model ID": model_id,
        "Context window": context, "Max output tokens": output,
    }
    openai_env = {
        "OPENAI_BASE_URL": OPENAI_BASE,
        "OPENAI_API_KEY": key,
        "OPENAI_MODEL": model_id,
        "APEX_CONTEXT_LENGTH": str(context),
    }
    legacy_hermes = {
        "provider": "openai-compatible", "base_url": OPENAI_BASE, "api_key": key,
        "model": model_id, "context_length": max(65_536, context),
    }
    legacy_claw = {
        "provider": "apex", "model": model_id, "base_url": OPENAI_BASE,
        "api_key": key, "context_length": context,
    }
    stdio_typed = {"type": "stdio", **MCP_ENTRY}
    cline_entry = {**MCP_ENTRY, "disabled": False, "autoApprove": []}
    codex_provider = {
        "name": "Apex Local", "base_url": OPENAI_BASE, "wire_api": "responses",
        # Codex runs the command when it needs the key, so the token is not in its settings
        **({"auth": {"command": MCP_COMMAND, "args": ["auth", "show"], "timeout_ms": 15000}} if signed else {"env_key": API_KEY_ENV}),
        "stream_idle_timeout_ms": REQUEST_TIMEOUT_S * 1000,
    }
    codex_profile = "\n".join([
        f"{MARK} (created by: apex connect codex; use: codex --profile apex)",
        f"model = {json.dumps(model_id)}",
        'model_provider = "apex"',
        f"model_context_window = {context}",
        "",
    ])
    hermes_provider = {
        "name": "Apex Local", "api": OPENAI_BASE, "transport": "chat_completions", **({"api_key": key} if signed else {}),
        "default_model": model_id, "request_timeout_seconds": REQUEST_TIMEOUT_S,
        "models": {model_id: {"context_length": floored}},
    }
    hermes_mcp = ("child", "mcp_servers", "apex", dict(MCP_ENTRY))
    # Hermes is "not configured" without a model, whatever providers it lists. Set ours only when it has none (or ours).
    hermes_model = [("child", "model", "provider", "apex"), ("child", "model", "default", model_id)] if _no_model_of_the_person(hermes_yaml) else []
    claw_openai = {
        "baseUrl": OPENAI_BASE, "apiKey": key, "api": "openai-completions",
        "timeoutSeconds": REQUEST_TIMEOUT_S,
        "models": [{"id": model_id, "name": model_name, "reasoning": False, "input": ["text"],
                    "cost": zero_cost, "contextWindow": context, "contextTokens": context,
                    "maxTokens": output}],
    }
    claw_ollama = {
        "baseUrl": API_BASE, "apiKey": key, "api": "ollama",
        "models": [{"id": model_id, "name": model_name, "contextWindow": context,
                    "contextTokens": context, "params": {"num_ctx": context}}],
    }
    opencode_provider = {
        "npm": "@ai-sdk/openai-compatible", "name": "Apex Local",
        "options": {"baseURL": OPENAI_BASE, **({"apiKey": f"{{file:{token_path().as_posix()}}}"} if signed else {}), "headerTimeout": 600000, "chunkTimeout": False},
        "models": {model_id: {"name": f"{model_name} ({window} context)",
                              "limit": {"context": context, "output": output}}},
    }
    # A provider of @deepseek-ai/dsh-llm-pi-ai. The key is a header: `apiKeyEnv` fails in a shell without the
    # variable, and the file that can hold it (.credentials.yaml) is a credential store, which Apex never opens.
    dsh_provider = {
        "displayName": "Apex Local", "api": "openai-completions", "baseURL": OPENAI_BASE,
        "headers": {"Authorization": f"Bearer {key}"},
        "timeoutMs": REQUEST_TIMEOUT_S * 1000, "streamIdleTimeoutMs": REQUEST_TIMEOUT_S * 1000,
        "models": [{"id": model_id, "name": model_name, "contextWindow": context, "maxTokens": output}],
    }
    pi_provider = {
        "baseUrl": OPENAI_BASE, "api": "openai-completions", "apiKey": key,
        "models": [{"id": model_id, "name": model_name, "reasoning": False, "input": ["text"],
                    "contextWindow": context, "maxTokens": output, "cost": zero_cost}],
    }

    return {
        "claude": {
            "title": "Claude Code", "frontier": True, "executables": ("claude",),
            "dirs": (home / ".claude",), "default_mode": "mcp", "hybrid_mode": "mcp",
            "modes": {
                "mcp": _mcp_mode(
                    "MCP server (subscription-safe)",
                    [_json(claude_json, _set(("mcpServers", "apex"), stdio_typed))],
                    next_steps=[
                        "Close running Claude Code sessions first: Claude Code rewrites this file itself.",
                        "Equivalent official command: claude mcp add --scope user apex -- apex mcp-server",
                    ],
                ),
                "base-url": {
                    "title": "Local Anthropic endpoint (opt-in, fully local)", "kind": "file",
                    "protocol": "anthropic-messages", "subscription_safe": False, "opt_in": True,
                    "summary": "Sets settings.json env so Claude Code sends every request to the local gateway.",
                    "edits": [_json(claude_settings, ("guard", claude_guard),
                                    *[_set(("env", key), value, False) for key, value in claude_env.items()])],
                    "warnings": [
                        "Anthropic does not support routing Claude Code to non-Claude models through a gateway.",
                        "Your claude.ai login is not used or sent in this mode "
                        "(ANTHROPIC_AUTH_TOKEN is the key of the local gateway).",
                    ],
                },
            },
        },
        "codex": {
            "title": "Codex CLI", "frontier": True, "executables": ("codex",),
            "dirs": (codex_dir,), "default_mode": "profile", "hybrid_mode": "mcp",
            "modes": {
                "profile": {
                    "title": "Provider + profile 'apex'", "kind": "file",
                    "protocol": "openai-responses", "subscription_safe": True,
                    "summary": "Adds model provider 'apex' (Responses API) and profile file "
                               "apex_harness.config.toml; your default provider is untouched.",
                    "edits": [
                        {"path": codex_dir / "config.toml", "format": "toml",
                         "ops": [("table", "model_providers.apex", codex_provider)]},
                        {"path": codex_dir / "apex_harness.config.toml", "format": "owned",
                         "ops": [("file", codex_profile)]},
                    ],
                    "next_steps": [
                        "Run: codex --profile apex" if signed else
                        f"Set {API_KEY_ENV} to any non-empty value (for example {LOCAL_KEY}), "
                        "then run: codex --profile apex",
                        "Profile files need Codex 0.134.0 or newer.",
                    ],
                },
                "mcp": _mcp_mode("MCP server (subscription-safe)", [
                    {"path": codex_dir / "config.toml", "format": "toml",
                     "ops": [("table", "mcp_servers.apex", {**MCP_ENTRY, "startup_timeout_sec": 20})]},
                ]),
            },
        },
        "hermes": {
            "title": "Hermes Agent", "frontier": False, "executables": ("hermes",),
            "dirs": (hermes_yaml.parent,), "default_mode": "provider", "hybrid_mode": "mcp",
            "modes": {
                "provider": {
                    "title": "Custom provider + MCP", "kind": "file", "protocol": "openai-chat",
                    "subscription_safe": True,
                    "summary": f"Adds providers.apex ({OPENAI_BASE}, context {context}, "
                               f"{REQUEST_TIMEOUT_S} s request timeout) and mcp_servers.apex to config.yaml.",
                    "edits": [{"path": hermes_yaml, "format": "yaml",
                               "ops": [("child", "providers", "apex", hermes_provider), hermes_mcp, *hermes_model]}],
                    "warnings": [] if context >= MIN_CONTEXT_TOKENS else [
                        f"Hermes needs a window of 64,000 tokens or more. This model has {context:,}: a long chat will not fit. "
                        "Start the engine with a larger window before you use Hermes."],
                    "next_steps": [
                        f"Select the model in Hermes with: /model custom:apex:{model_id}",
                        f"Optional, legacy: HERMES_API_TIMEOUT={REQUEST_TIMEOUT_S} in your shell "
                        "(Apex does not edit Hermes' .env secrets file).",
                    ],
                },
                "mcp": _mcp_mode("MCP server only",
                                 [{"path": hermes_yaml, "format": "yaml", "ops": [hermes_mcp]}]),
            },
        },
        "openclaw": {
            "title": "OpenClaw", "frontier": False, "executables": ("openclaw",),
            "dirs": (openclaw_json.parent,), "default_mode": "provider", "hybrid_mode": "mcp",
            "modes": {
                "provider": {
                    "title": "Providers + primary/fallback model", "kind": "file",
                    "protocol": "openai-chat", "subscription_safe": True,
                    "summary": "Adds providers 'apex' (OpenAI-compatible) and 'apex-ollama' "
                               "(Ollama-native, num_ctx set) and makes them primary and first fallback; "
                               "your previous models stay as later fallbacks.",
                    "edits": [_json(
                        openclaw_json,
                        _set(("models", "providers", "apex"), claw_openai),
                        _set(("models", "providers", "apex-ollama"), claw_ollama),
                        _set(("agents", "defaults", "model"), openclaw_model, False),
                    )],
                    "manual": "A JSON5 openclaw.json (comments, unquoted keys) is not edited; "
                              "use `openclaw config set <path> <value>` instead.",
                },
                "mcp": _mcp_mode(
                    "MCP server only",
                    [_json(openclaw_json, _set(("mcp", "servers", "apex"), dict(MCP_ENTRY)))],
                    manual="openclaw mcp set apex '" + json.dumps(MCP_ENTRY) + "'",
                ),
            },
        },
        "opencode": {
            "title": "OpenCode", "frontier": False, "executables": ("opencode",),
            "dirs": (opencode_dir,), "default_mode": "provider", "hybrid_mode": "mcp",
            "modes": {
                "provider": {
                    "title": "Provider 'apex'", "kind": "file", "protocol": "openai-chat",
                    "subscription_safe": True,
                    "summary": f"Adds provider 'apex' (baseURL {OPENAI_BASE}, headerTimeout 600000 ms, "
                               "chunkTimeout off) with the registry model and its context limit.",
                    "edits": [_json(opencode_json, ("guard", opencode_provider_guard),
                                    _set(("provider", "apex"), opencode_provider))],
                },
                "mcp": _mcp_mode("MCP server only",
                                 [{"path": opencode_json, "format": "json", "ops": opencode_mcp_ops}]),
            },
        },
        "dsh": {
            "title": "DeepSeek Harness", "frontier": False, "executables": ("dsh",),
            "dirs": (dsh_yaml.parent,), "default_mode": "provider", "hybrid_mode": None,
            "modes": {"provider": {
                "title": "Provider 'apex'", "kind": "file", "protocol": "openai-chat", "subscription_safe": True,
                "summary": f"Adds provider 'apex' (OpenAI-compatible, {OPENAI_BASE}) to the llm-pi-ai section of "
                           "settings.yaml; your default model is untouched.",
                "edits": [{"path": dsh_yaml, "format": "yaml",
                           "ops": [("child", ("llm-pi-ai", "providers"), "apex", dsh_provider)]}],
                "next_steps": [
                    f"In `dsh web`, select the model {model_id} of 'Apex Local'.",
                    "For `dsh --profile headless`, set the default model in settings.yaml: "
                    f"agent-default-model: {{provider: apex, model: {json.dumps(model_id)}}}",
                ],
            }},
        },
        "antigravity": {
            "title": "Antigravity", "frontier": True, "executables": (),
            "dirs": (home / ".gemini" / "config",), "default_mode": "mcp", "hybrid_mode": "mcp",
            "modes": {
                "mcp": _mcp_mode("MCP server (subscription-safe)", [
                    _json(home / ".gemini" / "config" / "mcp_config.json",
                          _set(("mcpServers", "apex"), dict(MCP_ENTRY))),
                ]),
            },
        },
        "cursor": {
            "title": "Cursor", "frontier": True, "executables": ("cursor",),
            "dirs": (home / ".cursor",), "default_mode": "mcp", "hybrid_mode": "mcp",
            "modes": {
                "mcp": _mcp_mode("MCP server (subscription-safe)", [
                    _json(home / ".cursor" / "mcp.json", _set(("mcpServers", "apex"), stdio_typed)),
                ]),
                "models": {
                    "title": "Custom model (copy-paste, UI only)", "kind": "copy-paste",
                    "protocol": "openai-chat", "subscription_safe": True,
                    "summary": "Cursor stores model settings in its UI only; paste these values.",
                    "copy_paste": _paste("Settings > Models", openai_values, note=(
                        "Unverified: the current docs no longer describe a custom OpenAI base URL "
                        "field, and it is unknown whether Cursor can reach a 127.0.0.1 endpoint.")),
                },
            },
        },
        "cline": {
            "title": "Cline", "frontier": False, "executables": ("cline",),
            "dirs": (cline_dir,), "default_mode": "provider", "hybrid_mode": "mcp",
            "modes": {
                "provider": {
                    "title": "OpenAI Compatible provider (copy-paste, UI only)", "kind": "copy-paste",
                    "protocol": "openai-chat", "subscription_safe": True,
                    "summary": "Cline's provider settings live in its UI; paste these values.",
                    "copy_paste": _paste("Cline settings > API Provider > OpenAI Compatible", openai_values),
                },
                "mcp": _mcp_mode(
                    "MCP server (Cline CLI settings file)",
                    [_json(cline_mcp, _set(("mcpServers", "apex"), cline_entry))],
                    next_steps=[
                        "VS Code extension: MCP Servers > Configure > Configure MCP Servers, then paste:",
                        _mcp_snippet(cline_entry),
                    ],
                ),
            },
        },
        "roo": {
            "title": "Roo Code", "frontier": False, "executables": (), "dirs": (),
            "default_mode": "provider", "hybrid_mode": "mcp",
            "modes": {
                "provider": {
                    "title": "OpenAI Compatible provider (copy-paste, UI only)", "kind": "copy-paste",
                    "protocol": "openai-chat", "subscription_safe": True,
                    "summary": "Roo Code's provider settings live in its UI; paste these values.",
                    "copy_paste": _paste("Roo Code settings > Providers > OpenAI Compatible", openai_values,
                                         note="The model must support native OpenAI tool calling."),
                },
                "mcp": {
                    "title": "MCP server (copy-paste)", "kind": "copy-paste", "protocol": "mcp-stdio",
                    "subscription_safe": True,
                    "summary": "Paste into the global MCP file (MCP view > Edit Global MCP) "
                               "or <project>/.roo/mcp.json.",
                    "copy_paste": _paste("MCP view > Edit Global MCP", {},
                                         snippet=_mcp_snippet(dict(MCP_ENTRY))),
                },
            },
        },
        "pi": {
            "title": "Pi", "frontier": False, "executables": ("pi",),
            "dirs": (pi_dir,), "default_mode": "provider", "hybrid_mode": "mcp",
            "modes": {
                "provider": {
                    "title": "Provider 'apex'", "kind": "file", "protocol": "openai-chat",
                    "subscription_safe": True, "summary": "Adds provider 'apex' to models.json.",
                    "edits": [_json(pi_dir / "models.json", _set(("providers", "apex"), pi_provider))],
                },
                "mcp": _mcp_mode("MCP server only", [
                    _json(pi_dir / "mcp.json", _set(("mcpServers", "apex"), dict(MCP_ENTRY))),
                ]),
            },
        },
        "ollama": {
            "title": "Ollama-compatible apps", "frontier": False, "executables": ("ollama",),
            "dirs": (), "default_mode": "copy-paste", "hybrid_mode": None,
            "modes": {"copy-paste": {
                "title": "Ollama host (copy-paste)", "kind": "copy-paste", "protocol": "ollama",
                "subscription_safe": True, "summary": "Point any Ollama client at the Apex gateway.",
                "copy_paste": _paste(
                    "the app's Ollama host / base URL setting",
                    {"Ollama host": API_BASE, "OLLAMA_HOST": "127.0.0.1:8081", "Model": model_id},
                    note="OLLAMA_HOST is also the bind address of `ollama serve`; "
                         "set it per app or per shell, not system-wide."),
            }},
        },
        "openai": {
            "title": "OpenAI-compatible apps", "frontier": False, "executables": (), "dirs": (),
            "default_mode": "copy-paste", "hybrid_mode": None,
            "modes": {
                "copy-paste": {
                    "title": "OpenAI base URL (copy-paste)", "kind": "copy-paste",
                    "protocol": "openai-chat", "subscription_safe": True,
                    "summary": "Point any OpenAI-compatible client at the Apex gateway.",
                    "copy_paste": _paste(
                        "the app's OpenAI-compatible provider settings, or these env vars",
                        {**openai_values, "OPENAI_BASE_URL": OPENAI_BASE, "OPENAI_API_KEY": paste_key}),
                },
                "env-file": {
                    "title": "Env template file", "kind": "file", "protocol": "openai-chat",
                    "subscription_safe": True,
                    "summary": f"Writes an env template: OPENAI_BASE_URL={OPENAI_BASE}, model {model_id}. "
                               "Point any OpenAI-compatible IDE at these values.",
                    "edits": [{"path": home / ".config" / "apex" / "openai-ide.env", "format": "env",
                               "ops": [("env", openai_env)]}],
                },
            },
        },
        "anthropic": {
            "title": "Anthropic-compatible apps", "frontier": False, "executables": (), "dirs": (),
            "default_mode": "copy-paste", "hybrid_mode": None,
            "modes": {"copy-paste": {
                "title": "Anthropic base URL (copy-paste)", "kind": "copy-paste",
                "protocol": "anthropic-messages", "subscription_safe": True,
                "summary": "Point any Anthropic-SDK client at the Apex gateway (never your real API key).",
                "copy_paste": _paste(
                    "the app's Anthropic provider settings, or these env vars",
                    {"ANTHROPIC_BASE_URL": API_BASE, "ANTHROPIC_API_KEY": paste_key, "Model": CLAUDE_ALIAS}),
            }},
        },
        # Frozen pre-v2 formats, kept only because tests/test_apex_connectors.py
        # pins them. Neither app reads them: use the 'hermes' / 'openclaw' apps.
        "hermes-legacy": {
            "title": "Hermes (legacy JSON)", "hidden": True, "frontier": False, "executables": (),
            "dirs": (), "default_mode": "json", "hybrid_mode": None,
            "modes": {"json": {
                "title": "Legacy JSON block", "kind": "file", "protocol": "openai-chat",
                "subscription_safe": True,
                "summary": "DEPRECATED legacy format: writes a JSON 'apex' block to ~/.hermes/config, "
                           "which Hermes does not read. Use connect_app('hermes') (config.yaml).",
                "edits": [_json(home / ".hermes" / "config",
                                *[_set(("apex", key), value) for key, value in legacy_hermes.items()])],
            }},
        },
        "openclaw-legacy": {
            "title": "OpenClaw (legacy keys)", "hidden": True, "frontier": False, "executables": (),
            "dirs": (), "default_mode": "json", "hybrid_mode": None,
            "modes": {"json": {
                "title": "Legacy keys", "kind": "file", "protocol": "openai-chat",
                "subscription_safe": True,
                "summary": "DEPRECATED legacy format: writes models.primary/fallback and mcpServers, "
                           "which OpenClaw's strict config validation rejects. Use connect_app('openclaw').",
                "edits": [_json(home / ".openclaw" / "openclaw.json",
                                _set(("models", "primary"), legacy_claw),
                                _set(("models", "fallback"), legacy_claw),
                                _set(("mcpServers", "apex"), dict(MCP_ENTRY)))],
            }},
        },
    }
