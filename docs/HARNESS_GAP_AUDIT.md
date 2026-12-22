# Agent harness gap audit

Scope: what a local, open coding-agent harness is publicly documented to do, against what `mipmoe/agent` implemented
before this pass and after it. Method: clean-room. The feature list comes only from public documentation and the
open MCP specification, read as ordinary web pages. No proprietary application binary, bundle or source was
decompiled, deobfuscated or copied. Design and code are original.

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

Status before / after. File:line is the current location.

| # | Capability | Before | After | Where |
|---|---|---|---|---|
| 1 | Read, glob, grep tools | PARTIAL: corpus retrieval only, `research.py:54` | HAVE | `tools.py` `_read_file`, `_glob`, `_grep` |
| 2 | Write and edit tools | PARTIAL: anchor edits on a work copy inside the coding loop, `coding.py:157` | HAVE | `tools.py` `_write_file`, `_edit_file` (unique exact match) |
| 3 | Shell tool | PARTIAL: caller-supplied check command only, `coding.py:68` | HAVE | `tools.py:249` `_bash`, risk from `tools.py:64` `classify_bash` |
| 4 | Web fetch and search | MISSING | MISSING | needs a network-egress and SSRF design; not built |
| 5 | Permission modes incl. plan mode | MISSING | HAVE | `permissions.py:84`; modes `default`, `plan`, `acceptEdits`, `dontAsk` |
| 6 | Per-tool allow, deny, ask rules | MISSING | HAVE | `permissions.py:155` (deny, then ask, then allow; chained shell commands never match an allow rule) |
| 7 | Human approval for destructive tools, denied in headless | PARTIAL: policy manifests and `HIGH_RISK`, `enforce.py:44,102`, not applied to agent tools | HAVE | `permissions.py:176`; write outside repo, delete, network shell, git push |
| 8 | Sessions and resume | PARTIAL: `Checkpointer`, `checkpoint.py:37`, not used by an agent | HAVE | `loop.py:217` `run(resume=True)` |
| 9 | Project instruction files | MISSING | HAVE | `memory.py:64` (MIPMOE.md, AGENTS.md, CLAUDE.md, `.local`, rules, confined `@` imports) |
| 10 | Auto memory (agent writes its own notes) | MISSING | MISSING | not built |
| 11 | Skills with progressive disclosure | PARTIAL: `skills.py:123,184`; `render_skills` `skills.py:208` injects whole bodies | HAVE | `loop.py:111` lists names and descriptions; `tools.py:271` `load_skill` reads one on demand |
| 12 | Subagents: isolated context, tool limits | PARTIAL: `delegate`, `client.py:97`, plain prompts with no tools or permissions | HAVE | `loop.py:133` `_run_task`, `subagent.py:38`; allowlist narrows, mode never loosens |
| 13 | Parallel or background subagents | PARTIAL: `delegate` fan-out | PARTIAL | `task` runs one subagent at a time; fan-out through `run_many` has no tool access |
| 14 | Hooks | MISSING | HAVE | `hooks.py:56`; `command_hook` `hooks.py:98`; project command hooks need `--trust-project` |
| 15 | Slash commands | MISSING | HAVE | `commands.py:59`; markdown templates, skills as commands, `/plan /compact /rewind /help` |
| 16 | MCP client for external tool servers | MISSING (`mcp_server.py` is the server side) | PARTIAL | `mcp_client.py:32,118`; stdio and tools only. No Streamable HTTP, resources, prompts or OAuth |
| 17 | Context compaction | PARTIAL: `compact`, `checkpoint.py:65`, deterministic, unused by an agent | HAVE | `compaction.py:32`, triggered in `loop.py` by token estimate |
| 18 | Todo tracking | MISSING | HAVE | `tools.py:264` `todo_write` (state only, no UI) |
| 19 | Checkpoint and rewind | PARTIAL: work-copy isolation, promote on pass, `coding.py:157` | HAVE | `tools.py:170` `rewind`, `/rewind`; shell side effects are not tracked |
| 20 | Non-interactive mode with JSON events | MISSING | HAVE | `entry.py:60` `run_headless`, formats `text`, `json`, `stream-json` |
| 21 | Streaming output | MISSING: `HttpChatClient` sends `stream: false`, `client.py:48` | PARTIAL | one event per step; no token deltas |

Counts: before 0 HAVE / 10 PARTIAL / 11 MISSING. After 16 HAVE / 3 PARTIAL / 2 MISSING.

## Design notes

- Local models call tools badly, so every assistant message goes through `workflows.shield.shield_message`. A call that
  cannot be repaired is not run and the model is told why, up to `max_tool_retries` in a row. A model that prints a JSON
  call as text is accepted when the name is a tool it was offered. Prompts are canonicalised with `stabilize_request`
  so the cached prefix stays valid across turns.
- Governance is the first check, and it is final. `enforce()` (builtin tools) and `guard_mcp_call()` (MCP tools) run before
  rules, hooks or approvals. No rule, hook or human approval overrides a governance denial. Because `HIGH_RISK` actions
  can never be allowed by a manifest, destructive tools are refused outright under any manifest, and need a human
  approval only when no manifest is active.
- Destructive means: write outside the repository or inside `.git` / `.mipmoe`, delete-class commands, shell that uses
  the network, git push or publish. No mode, allow rule or hook approves them. With no approver they raise
  `ApprovalRequired`. Headless runs have no approver, and there is no flag that adds one.
- Hooks cannot weaken anything. A hook "allow" substitutes only for a user approval on an ordinary call. Rewritten
  arguments are classified again after the hook, so a hook cannot turn a harmless call into a destructive one unseen.
  A hook that crashes is recorded and skipped (non-blocking, as documented); enforcement belongs in deny rules.
- MCP server annotations are untrusted. An MCP tool asks for approval, is refused in plan mode, and is returned to the
  model labelled as third-party data, unless the user's own settings list it as `read_only_tools` or allow it.
- Project settings cannot loosen the agent. A repository's `.mipmoe/settings.json` contributes `deny` and `ask` rules
  always. Its `allow` rules, command hooks and MCP servers (all of which run or approve things a cloned repo chose) apply
  only with `--trust-project`.
- A subagent starts with an empty conversation, uses the intersection of its allowlist and its parent's tools, takes the
  stricter of its own and its parent's permission mode, cannot call `exit_plan_mode`, and returns only a final report.

## Known limits

- Edits to files by shell commands are not rewindable.
- Bash runs through the platform shell with a timeout. A command is free only when it is a known read command and every
  argument is a known flag or a plain relative path; quotes, wildcards and variables always ask. An allow rule for a test
  runner also allows the code that the agent writes into tests. It is a guardrail, not a sandbox.
- The tests use a deterministic scripted model. With the unpruned Qwen4-35B-A3B the agent passed 24 of 24 runs of eight
  small tasks with a 32K window, and 23 of 24 with 8K (`benchmarks/results/agent_tasks.json`). That covers read, edit, write, glob, grep and bash, not subagents,
  hooks, plan mode or MCP servers; tool-calling
  quality of a given local model is a separate measurement.
