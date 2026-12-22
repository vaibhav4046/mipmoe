"""Command-line entry points: headless JSON runs and an interactive REPL.

    python -m mipmoe agent -p "fix the failing test" --output-format stream-json
    python -m mipmoe agent                      # interactive; asks before risky tools

Headless (``-p``) has no human to ask: anything that needs approval is
denied, including every destructive action, and the denials are listed in the
final ``result`` event. There is deliberately no flag that approves them.
Exit code 0 on success, 1 when the run ended in an error.

``register(subparsers)`` adds the ``agent`` command; ``mipmoe/cli.py`` calls it.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

from mipmoe.context_pager.slots import backend_context_tokens

from .client import ChatClient, HttpChatClient, find_local_server
from .config import load_settings
from .hooks import HookRegistry
from .loop import Agent, AgentConfig
from .mcp_client import McpStdioClient, attach_mcp_tools
from .permissions import MODES, Approver
from .terminal import Terminal

OUTPUT_FORMATS = ("text", "json", "stream-json")


def build_agent(
    client: ChatClient, workspace: str | Path, *, mode: str = "default", approver: Approver | None = None,
    trust_project: bool = False, emit: Callable[[dict], None] | None = None, session_id: str = "session",
    max_turns: int = 25, home: str | Path | None = None, context_tokens: int | None = None,
) -> tuple[Agent, list[McpStdioClient]]:
    """Agent wired from settings files; the caller closes the returned MCP clients.

    ``context_tokens`` is the model's window. History is compacted at half of it, one tool result may fill about an
    eighth and one reply a third, so the tool schemas still fit.
    """
    settings = load_settings(workspace, home or Path.home(), trust_project)
    hooks = HookRegistry()
    settings.install_hooks(hooks)
    config = AgentConfig(max_turns=max_turns)
    if context_tokens:
        config.compact_tokens = min(config.compact_tokens, context_tokens // 2)
        config.params["max_tokens"] = context_tokens // 3      # a runaway reply must not fill the window
    work = Path(os.environ.get("MIPMOE_WORK_DIR", ".mipmoe_work")) / "sessions"
    agent = Agent(
        client, workspace, mode=mode, approver=approver,
        allow=tuple(settings.allow), deny=tuple(settings.deny), ask=tuple(settings.ask), hooks=hooks,
        config=config, emit=emit, session_dir=work, session_id=session_id)
    if context_tokens:
        agent.registry.output_chars = min(agent.registry.output_chars, context_tokens // 2)
    servers = []
    for name, spec in settings.mcp_servers.items():
        server = McpStdioClient(spec["command"], cwd=workspace, env={**os.environ, **(spec.get("env") or {})}).start()
        servers.append(server)
        attach_mcp_tools(agent.registry, name, server, spec.get("read_only_tools") or ())
    return agent, servers


def run_headless(
    prompt: str, client: ChatClient, workspace: str | Path, *, mode: str = "default",
    output_format: str = "stream-json", out=None, resume: bool = False, session_id: str = "session",
    trust_project: bool = False, max_turns: int = 25, home: str | Path | None = None, context_tokens: int | None = None,
) -> int:
    out = out or sys.stdout
    lines = output_format == "stream-json"
    emit = (lambda event: print(json.dumps(event, ensure_ascii=False), file=out, flush=True)) if lines else None
    agent, servers = build_agent(client, workspace, mode=mode, trust_project=trust_project,
                                 emit=emit, session_id=session_id, max_turns=max_turns, home=home, context_tokens=context_tokens)
    try:
        result = asyncio.run(agent.run(prompt, resume=resume))
    finally:
        for server in servers:
            server.close()
    if output_format == "json":
        print(json.dumps(result, ensure_ascii=False), file=out)
    elif output_format == "text":
        print(result["result"], file=out)
    return 1 if result["is_error"] else 0


def run_repl(client: ChatClient, workspace: str | Path, *, mode: str = "default", trust_project: bool = False,
             session_id: str = "session", context_tokens: int | None = None) -> int:
    terminal = Terminal()
    if isinstance(client, HttpChatClient):
        client.on_stream = terminal.stream
    agent, servers = build_agent(client, workspace, mode=mode, approver=terminal.approve, trust_project=trust_project,
                                 emit=terminal.show, session_id=session_id, context_tokens=context_tokens)
    try:
        resume = False
        while True:
            terminal.close_line()
            try:
                line = input("> ").strip()
            except EOFError:
                return 0
            if line in ("exit", "quit", "/exit", "/quit"):
                return 0
            if line:
                try:
                    result = asyncio.run(agent.run(line, resume=resume))
                except KeyboardInterrupt:
                    terminal.line("(stopped)")
                    continue
                resume = True
                if result["is_error"]:
                    terminal.line(f"[{result['subtype']}] {result['result']}")
    finally:
        for server in servers:
            server.close()


def register(subparsers) -> None:
    parser = subparsers.add_parser("agent", help="run the local coding agent (interactive, or headless with -p)")
    parser.add_argument("-p", "--prompt", help="run once without a terminal and exit")
    parser.add_argument("--output-format", choices=OUTPUT_FORMATS, default="stream-json")
    parser.add_argument("--permission-mode", choices=MODES, default=None,
                        help="default: 'default' interactively, 'dontAsk' with -p")
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (default: the local gateway on 8081, else the engine on 8080)")
    parser.add_argument("--model", default="mipmoe")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--session-id", default="session")
    parser.add_argument("--max-turns", type=int, default=25)
    parser.add_argument("--trust-project", action="store_true",
                        help="honour the project's allow rules, command hooks and MCP servers")

    def _run(args) -> int:
        for stream in (sys.stdout, sys.stderr):     # a Windows pipe defaults to cp1252, which cannot hold "\u2192"
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        base_url = args.base_url or os.environ.get("MIPMOE_GATEWAY_URL") or find_local_server()
        if base_url is None:
            print("error: no model server is running on this machine. Start one and wait for \"ready\":\n"
                  "  python -m mipmoe serve --mode resident-full --run\n"
                  "or name an OpenAI-compatible endpoint with --base-url.", file=sys.stderr)
            return 1
        client = HttpChatClient(base_url, args.model)
        window = backend_context_tokens(client.base_url)     # None when the endpoint does not say
        if args.prompt is None:
            return run_repl(client, args.workspace, mode=args.permission_mode or "default",
                            trust_project=args.trust_project, session_id=args.session_id, context_tokens=window)
        return run_headless(args.prompt, client, args.workspace, mode=args.permission_mode or "dontAsk",
                            output_format=args.output_format, resume=args.resume, session_id=args.session_id,
                            trust_project=args.trust_project, max_turns=args.max_turns, context_tokens=window)

    parser.set_defaults(func=_run)
