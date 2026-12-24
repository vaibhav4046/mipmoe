"""Command-line entry points: headless JSON runs and an interactive REPL.

    apex agent -p "fix the failing test" --output-format stream-json
    apex agent                      # interactive; asks before risky tools

Headless (``-p``) has no human to ask: anything that needs approval is
denied, including every destructive action, and the denials are listed in the
final ``result`` event. There is deliberately no flag that approves them.

``--browser`` attaches ``apex_harness.browser.mcp`` for the session. Its approval
questions go to ``PermissionEngine.require_human``, so only a person at the
terminal can approve a download or a click that sends or deletes something.
Exit code 0 on success, 1 when the run ended in an error.

``register(subparsers)`` adds the ``agent`` command; ``apex_harness/cli.py`` calls it.
"""
from __future__ import annotations

import asyncio
import queue
import threading
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

import apex_harness
from apex_harness import offline
from apex_harness.context_pager.slots import backend_context_tokens

from .chart import chart_tool
from .client import ChatClient, HttpChatClient, find_local_server
from .cloud import ask_cloud_tool
from .config import load_settings
from .hooks import HookRegistry
from .longmemory import MemoryStore, learn
from .loop import Agent, AgentConfig
from .mcp_client import McpStdioClient, attach_mcp_tools
from .permissions import MODES, Approver, PermissionEngine, ToolRefused
from .terminal import DIM, Terminal
from .web import web_tools

OUTPUT_FORMATS = ("text", "json", "stream-json")
BROWSER_READS = tuple(f"browser_{name}" for name in ("navigate", "read", "snapshot", "find", "screenshot", "tabs"))
ACT_THINK_TOKENS = 256          # after a repeated call the model should use the reasoning it has
BROWSER_TIMEOUT_S = 90.0        # the first call starts Chromium


class BrowserUnavailable(RuntimeError):
    """The browser was asked for and is not installed."""


class Console:
    """One thread reads the keyboard, so that a line typed while the agent works reaches it as a message.

    Piped input has no typing: with ``listen=False`` each line is read only when it is asked for.
    """

    def __init__(self, tell: Callable[[str], None], sent: Callable[[str], None], listen: bool = True) -> None:
        self.busy, self._asking, self._tell, self._sent, self._listen = False, False, tell, sent, listen
        self._lines: queue.Queue[str | None] = queue.Queue()
        if listen:
            threading.Thread(target=self._read, name="keyboard", daemon=True).start()

    def _read(self) -> None:
        while True:
            try:
                line = input().strip()
            except (EOFError, OSError):
                self._lines.put(None)
                return
            if self.busy and not self._asking:
                if line:
                    self._tell(line)
                    self._sent(line)
            else:
                self._lines.put(line)

    def prompt(self) -> str | None:
        """The next line, or None at the end of the input."""
        if not self._listen:
            try:
                return input().strip()
            except EOFError:
                return None
        while True:
            try:
                return self._lines.get(timeout=0.2)         # with a limit, so that Ctrl+C works on Windows
            except queue.Empty:
                continue

    def answer(self) -> str:
        """A line typed after this call. Nothing typed earlier can approve anything."""
        while not self._lines.empty():
            self._lines.get()
        self._asking = True
        try:
            line = self.prompt()
        finally:
            self._asking = False
        if line is None:
            raise EOFError
        return line


def human_approval(engine: PermissionEngine) -> Callable[[str], bool]:
    """Answers the browser server's approval questions through the permission engine."""
    def ask(message: str) -> bool:
        try:
            engine.require_human("browser", {"action": message}, "the browser wants to do something that needs your approval")
        except ToolRefused:
            return False
        return True
    return ask


def _browser_server(agent: Agent, client: ChatClient) -> McpStdioClient:
    ports = {urlsplit(url).port for url in (getattr(client, "base_url", None), os.environ.get("APEX_GATEWAY_URL"), os.environ.get("APEX_BACKEND_URL")) if url}
    argv = [sys.executable, "-m", "apex_harness.browser.mcp", "--enable-downloads", *(f"--block-port={port}" for port in sorted(filter(None, ports)))]
    # Not the workspace: `python -m` imports from its working directory, so a file json.py there would run in the server.
    env = {**os.environ, "APEX_WORK_DIR": str(Path(os.environ.get("APEX_WORK_DIR", ".apex_work")).resolve())}
    return McpStdioClient(argv, cwd=Path(apex_harness.__file__).parents[1], env=env, timeout=BROWSER_TIMEOUT_S, on_elicit=human_approval(agent.engine))


def build_agent(
    client: ChatClient, workspace: str | Path, *, mode: str = "default", approver: Approver | None = None,
    trust_project: bool = False, emit: Callable[[dict], None] | None = None, session_id: str = "session",
    max_turns: int = 25, home: str | Path | None = None, context_tokens: int | None = None, browser: bool = False,
    check: str = "", think: int | None = None, session_dir: str | Path | None = None,
    asker: Callable[[str, str], str | None] | None = None, replay: bool = False,
) -> tuple[Agent, list[McpStdioClient]]:
    """Agent wired from settings files; the caller closes the returned MCP clients.

    ``context_tokens`` is the model's window. History is compacted at half of it, one tool result may fill about an
    eighth and one reply a third, so the tool schemas still fit.

    ``replay`` is for an unattended run that no person watches: the built-in tools only, with no allow rules, so that
    nothing but an edit inside the folder happens. Deny rules, ask rules and hooks of the person stay.
    """
    settings = load_settings(workspace, home or Path.home(), trust_project)
    if replay:
        settings.allow, settings.mcp_servers, settings.browser, browser = [], {}, False, False
    if offline.on():    # programs that Apex cannot check are not started
        if browser:
            raise BrowserUnavailable("private mode is on (APEX_OFFLINE or setup.json): Apex starts no browser, because it cannot check what a browser sends.")
        if settings.mcp_servers or settings.browser:
            print("private mode is on: no MCP server and no browser from the settings is started", file=sys.stderr)
        settings.mcp_servers, settings.browser = {}, False
    browser = browser or settings.browser
    if browser:
        from apex_harness.browser import driver

        if not driver.playwright_available():
            raise BrowserUnavailable(f"the browser needs Playwright, which is not installed; {driver.INSTALL_HINT}")
    hooks = HookRegistry()
    settings.install_hooks(hooks)
    config = AgentConfig(max_turns=max_turns, check=check, think=think)
    if context_tokens:
        config.compact_tokens = min(config.compact_tokens, context_tokens // 2)
        config.act_params["thinking_budget_tokens"] = ACT_THINK_TOKENS
        config.params["max_tokens"] = context_tokens // 3      # a runaway reply must not fill the window
    work = session_dir or Path(os.environ.get("APEX_WORK_DIR", ".apex_work")) / "sessions"
    agent = Agent(
        client, workspace, mode=mode, approver=approver,
        allow=tuple(settings.allow), deny=tuple(settings.deny), ask=tuple(settings.ask), hooks=hooks,
        config=config, emit=emit, session_dir=work, session_id=session_id,
        memory=MemoryStore(Path(home) / ".apex" / "memory.json" if home else None))
    if context_tokens:
        agent.registry.output_chars = min(agent.registry.output_chars, context_tokens // 2)
    for tool in (*(() if offline.on() or replay else web_tools(agent.registry)), chart_tool(agent.registry)):
        agent.registry.register(tool)
    if asker and not offline.on():       # only where a person can read the question
        agent.registry.register(ask_cloud_tool(agent.registry.workspace, asker))
    from apex_harness import library

    servers = []
    for name, spec in settings.mcp_servers.items():
        server = McpStdioClient(spec["command"], cwd=workspace, env={**os.environ, **(spec.get("env") or {})}).start()
        servers.append(server)
        attach_mcp_tools(agent.registry, name, server, spec.get("read_only_tools") or ())
    servers += [] if replay else library.attach(agent, home)     # the skills and connectors that are on
    if browser:
        server = _browser_server(agent, client).start()
        servers.append(server)
        attach_mcp_tools(agent.registry, "browser", server, BROWSER_READS)
    return agent, servers


def run_headless(
    prompt: str, client: ChatClient, workspace: str | Path, *, mode: str = "default",
    output_format: str = "stream-json", out=None, resume: bool = False, session_id: str = "session",
    trust_project: bool = False, max_turns: int = 25, home: str | Path | None = None, context_tokens: int | None = None,
    browser: bool = False, check: str = "", think: int | None = None,
) -> int:
    out = out or sys.stdout
    lines = output_format == "stream-json"
    emit = (lambda event: print(json.dumps(event, ensure_ascii=False), file=out, flush=True)) if lines else None
    agent, servers = build_agent(client, workspace, mode=mode, trust_project=trust_project,
                                 emit=emit, session_id=session_id, max_turns=max_turns, home=home, context_tokens=context_tokens, browser=browser,
                                 check=check, think=think)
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
             session_id: str = "session", context_tokens: int | None = None, browser: bool = False) -> int:
    terminal = Terminal()
    if isinstance(client, HttpChatClient):
        client.on_stream = terminal.stream
    agent, servers = build_agent(client, workspace, mode=mode, approver=terminal.approve, trust_project=trust_project,
                                 emit=terminal.show, session_id=session_id, context_tokens=context_tokens, browser=browser)
    console = Console(agent.tell, lambda _text: terminal.line("  (sent to the agent)", DIM), listen=sys.stdin.isatty())
    terminal.read = console.answer
    try:
        resume = False
        while True:
            terminal.close_line()
            print("> ", end="", flush=True)
            line = console.prompt()
            if line is None or line in ("exit", "quit", "/exit", "/quit"):
                return 0
            if line:
                console.busy = True
                try:
                    result = asyncio.run(agent.run(line, resume=resume))
                except KeyboardInterrupt:
                    terminal.line("(stopped)")
                    continue
                finally:
                    console.busy, resume = False, True      # a stopped task stays part of the chat
                if result["is_error"]:
                    terminal.line(f"[{result['subtype']}] {result['result']}")
    finally:
        _remember(client, agent, terminal)
        for server in servers:
            server.close()


def _remember(client: ChatClient, agent: Agent, terminal: Terminal) -> None:
    """At the end of the chat: keep what is useful for later chats."""
    if not agent.memory.on() or not any(role == "assistant" for role, _ in agent.said):
        return
    terminal.line("(saving memory; Ctrl+C skips)", DIM)
    if isinstance(client, HttpChatClient):
        client.on_stream = None
    try:
        asyncio.run(learn(client, agent.memory, agent.scope, agent.session_id, agent.said, agent.outside))
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - leaving must always work
        terminal.line(f"(memory not saved: {type(exc).__name__})", DIM)


def register(subparsers) -> None:
    parser = subparsers.add_parser("agent", help="run the local coding agent (interactive, or headless with -p)")
    parser.add_argument("-p", "--prompt", help="run once without a terminal and exit")
    parser.add_argument("--output-format", choices=OUTPUT_FORMATS, default="stream-json")
    parser.add_argument("--permission-mode", choices=MODES, default=None,
                        help="default: 'default' interactively, 'dontAsk' with -p")
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (default: the local gateway on 8081, else the engine on 8080)")
    parser.add_argument("--model", default="apex")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--session-id", default="session")
    parser.add_argument("--max-turns", type=int, default=25)
    parser.add_argument("--check", default="", metavar="COMMAND",
                        help='with -p: a command that must pass before the work counts as done, for example "python -m pytest -q"')
    parser.add_argument("--think", type=int, default=None, metavar="TOKENS", help="with -p: reasoning tokens for one attempt (default: the limit of the server for each reply)")
    parser.add_argument("--trust-project", action="store_true",
                        help="honour the project's allow rules, command hooks and MCP servers")
    parser.add_argument("--browser", action="store_true",
                        help="give the agent a browser for pages on this machine; APEX_BROWSER_ALLOW=https://site,... adds others "
                             "(needs Playwright; you approve downloads and clicks that send or delete)")

    def _run(args) -> int:
        for stream in (sys.stdout, sys.stderr):     # a Windows pipe defaults to cp1252, which cannot hold "\u2192"
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        base_url = args.base_url or os.environ.get("APEX_GATEWAY_URL") or find_local_server()
        if base_url is None:
            print("error: no model server is running on this machine. Start one and wait for \"ready\":\n"
                  "  apex serve --mode resident-full --run\n"
                  "or name an OpenAI-compatible endpoint with --base-url.", file=sys.stderr)
            return 1
        client = HttpChatClient(base_url, args.model)
        window = backend_context_tokens(client.base_url)     # None when the endpoint does not say
        try:
            if args.prompt is None:
                return run_repl(client, args.workspace, mode=args.permission_mode or "default", browser=args.browser,
                                trust_project=args.trust_project, session_id=args.session_id, context_tokens=window)
            return run_headless(args.prompt, client, args.workspace, mode=args.permission_mode or "dontAsk", browser=args.browser,
                                output_format=args.output_format, resume=args.resume, session_id=args.session_id,
                                trust_project=args.trust_project, max_turns=args.max_turns, context_tokens=window, check=args.check, think=args.think)
        except BrowserUnavailable as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    parser.set_defaults(func=_run)
