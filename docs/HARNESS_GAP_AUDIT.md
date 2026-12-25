# Agent harness gap audit

Scope: what the code in `apex_harness/` does today, checked by reading the modules. It compares against features that
public documentation describes for coding agents. It does not claim parity with any product.

Method: clean-room. The feature list comes only from public documentation and the open MCP specification. No proprietary
application binary, bundle or source was decompiled, deobfuscated or copied. Design and code are original.

## Sources fetched

- https://code.claude.com/docs/en/permissions (modes; deny, then ask, then allow; a hook cannot get past a deny rule; plan mode read-only)
- https://code.claude.com/docs/en/hooks (events, matchers, exit code 2 blocks, JSON decision fields)
- https://code.claude.com/docs/en/sub-agents (isolated context, tool allowlist, parent mode wins, nesting limit)
- https://code.claude.com/docs/en/memory (instruction files, directory walk, `@` imports, local files, rules directory)
- https://code.claude.com/docs/en/slash-commands (markdown commands, `$ARGUMENTS`, positional arguments)
- https://code.claude.com/docs/en/headless (non-interactive run, text/json/stream-json output, resume, denied-by-default prompts)
- https://code.claude.com/docs/en/checkpointing (edit-level rewind; shell side effects not tracked)
- https://modelcontextprotocol.io/specification/2025-06-18/basic/transports (stdio framing: newline-delimited JSON-RPC)

Not fetched, so not claimed: the Agent Skills format page (the existing `skills.py` already follows the SKILL.md layout),
and the MCP lifecycle and tools pages (the client uses `initialize`, `notifications/initialized`, `tools/list`,
`tools/call`, and the fake server in the tests encodes my reading of them, not a conformance suite).

## Table

Module paths are under `apex_harness/`.

| # | Capability | Status | Where, and limits |
|---|---|---|---|
| 1 | Read, glob, grep tools | HAVE | `agent/tools.py`; `read_file` and `grep` also read PDF and .docx |
| 2 | Write and edit tools | HAVE | `agent/tools.py`; edit needs a unique exact match unless `replace_all` |
| 3 | Shell tool | HAVE | `agent/tools.py`; `classify_bash` sets the risk |
| 4 | Web fetch and search | PARTIAL | `agent/web.py`; public addresses only; search covers Wikipedia and arXiv, not the general web |
| 5 | Permission modes, including plan mode | HAVE | `agent/permissions.py`: `default`, `plan`, `acceptEdits`, `dontAsk` |
| 6 | Allow, deny and ask rules for each tool | HAVE | `agent/permissions.py`; deny, then ask, then allow |
| 7 | Human approval for destructive tools, denied in headless runs | HAVE | `agent/permissions.py`, `governance/` |
| 8 | Sessions and resume | HAVE | `agent/loop.py`, `agent/entry.py` (`--resume`) |
| 9 | Project instruction files | HAVE | `agent/memory.py`: `APEX.md`, `AGENTS.md`, `CLAUDE.md`, local files, rules; a subfolder's file loads with the first file read there |
| 10 | Auto memory (the agent writes its own notes) | MISSING | not built |
| 11 | Skills with progressive disclosure | HAVE | `agent/skills.py`, `load_skill` in `agent/tools.py` |
| 12 | Sub-agents with isolated context and tool limits | HAVE | `agent/subagent.py`, `agent/loop.py`; the mode never loosens |
| 13 | Parallel or background sub-agents | PARTIAL | `task` runs one sub-agent at a time; only `team` (row 25) runs workers in parallel |
| 14 | Hooks | HAVE | `agent/hooks.py`; project command hooks need `--trust-project`; a `Stop` hook that exits 2 sends the agent back, at most 3 times |
| 15 | Slash commands | HAVE | `agent/commands.py`: templates, skills, `/plan`, `/compact`, `/rewind`, `/help` |
| 16 | MCP client for external tool servers | PARTIAL | `agent/mcp_client.py`: stdio and tools only; no Streamable HTTP, resources, prompts or OAuth |
| 17 | Context compaction | HAVE | `agent/compaction.py` |
| 18 | Todo tracking | HAVE | `todo_write` in `agent/tools.py` |
| 19 | Checkpoint and rewind | HAVE | `agent/tools.py`; shell side effects are not tracked |
| 20 | Non-interactive mode with JSON events | HAVE | `agent/entry.py`: `text`, `json`, `stream-json` |
| 21 | Streaming output | HAVE | `agent/client.py`, `agent/terminal.py`; the interactive terminal streams words, headless runs emit one event per step |
| 22 | Browser tool in the agent | HAVE | `apex agent --browser`, `browser/`; needs Playwright; this machine only unless `APEX_BROWSER_ALLOW` names a site |
| 23 | Research report with checked quotes | HAVE | `apex research`, `research.py`, `agent/research.py`; a found quote does not prove the claim |
| 24 | Swarm: several prompts at once | HAVE | `apex swarm`, `swarm/scheduler.py`; prompts only, no tools |
| 25 | Team: a planner and workers on private copies | HAVE | `apex team`, `swarm/team.py`; the project changes only when the result is applied |
| 26 | Sign-in for the local servers | HAVE | `auth.py`, `apex auth`; it does not stop a program that runs as the same user |
| 27 | Setup from a fresh install | PARTIAL | `apex start` and `apex setup`, `setup_wizard.py`; asks before each download; no engine release yet, so you build the engine once |
| 28 | Chart tool | HAVE | `agent/chart.py`: line, bar or scatter chart as SVG |
| 29 | Messages while the agent works | HAVE | `agent/loop.py`; terminal and web chat |
| 30 | Background commands | HAVE | `agent/jobs.py`; each one reports its end; all stop when the run ends |
| 31 | PDF and Word reading | HAVE | `vault/text.py`; no scanned pages, no .doc, Excel or PowerPoint |
| 32 | Web chat that runs the agent | HAVE | `server/agent_api.py`; tested with a stand-in model only |
| 33 | Question for a cloud model, sent by a person | HAVE | `agent/cloud.py`; web chat only; the check cannot find a name or a rephrased secret |
| 34 | Scheduled tasks and notifications | MISSING | not built |

Counts: 28 HAVE, 4 PARTIAL (rows 4, 13, 16, 27), 2 MISSING (rows 10, 34).

HAVE means the code exists. It does not say how well a local model uses it.

## Design notes

- Local models call tools badly, so every assistant message goes through `workflows.shield.shield_message`. A call that
  cannot be repaired is not run and the model is told why, up to `max_tool_retries` in a row. A model that prints a JSON
  call as text is accepted when the name is a tool it was offered. Prompts are canonicalised with `stabilize_request`
  so the cached prefix stays valid across turns.
- Governance is the first check, and it is final. `enforce()` (builtin tools) and `guard_mcp_call()` (MCP tools) run before
  rules, hooks or approvals. No rule, hook or human approval overrides a governance denial. Because `HIGH_RISK` actions
  can never be allowed by a manifest, destructive tools are refused outright under any manifest, and need a human
  approval only when no manifest is active.
- Destructive means: write outside the repository or inside `.git` / `.apex`, delete-class commands, shell that uses
  the network, git push or publish. No mode, allow rule or hook approves them. With no approver they raise
  `ApprovalRequired`. Headless runs have no approver, and there is no flag that adds one.
- Hooks cannot weaken anything. A hook "allow" substitutes only for a user approval on an ordinary call. Rewritten
  arguments are classified again after the hook, so a hook cannot turn a harmless call into a destructive one unseen.
  A hook that crashes is recorded and skipped (non-blocking, as documented); enforcement belongs in deny rules.
- MCP server annotations are untrusted. An MCP tool asks for approval, is refused in plan mode, and is returned to the
  model labelled as third-party data, unless the user's own settings list it as `read_only_tools` or allow it.
- Project settings cannot loosen the agent. A repository's `.apex/settings.json` contributes `deny` and `ask` rules
  always. Its `allow` rules, command hooks and MCP servers (all of which run or approve things a cloned repo chose) apply
  only with `--trust-project`.
- A subagent starts with an empty conversation, uses the intersection of its allowlist and its parent's tools, takes the
  stricter of its own and its parent's permission mode, cannot call `exit_plan_mode`, and returns only a final report.

## Known limits

- Edits to files by shell commands are not rewindable.
- Bash runs through the platform shell with a timeout. A command is free only when it is a known read command and every
  argument is a known flag or a plain relative path; quotes, wildcards and variables always ask. An allow rule for a test
  runner also allows the code that the agent writes into tests. It is a guardrail, not a sandbox.
- A headless run defaults to `dontAsk`, so a call that needs approval is refused.
- The tests use a deterministic scripted model. With the unpruned Qwen4-35B-A3B the agent passed 24 of 24 runs of eight
  small tasks with a 32K window, and 23 of 24 with 8K (`benchmarks/results/agent_tasks.json`, 22 December, before later changes to the agent loop). That covers read, edit, write, glob, grep and bash. It does not cover
  web tools, the browser, sub-agents, team, hooks, plan mode or MCP servers; tool-calling
  quality of a given local model is a separate measurement.
