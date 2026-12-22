# doom-harness report

Built a tool-using agent harness in `mipmoe/agent/` (clean-room, from public docs; sources listed in
`docs/HARNESS_GAP_AUDIT.md`). CPU-only, no model loaded; all behaviour is proven against a scripted fake model.

Audit: before 0 HAVE / 10 PARTIAL / 11 MISSING, after 16 / 3 / 2 (21 capabilities).

New modules: `permissions.py` (modes, plan mode, deny > ask > allow, destructive approval, governance first),
`tools.py` (read/write/edit/glob/grep/bash/todo/load_skill/exit_plan_mode, rewind), `hooks.py`, `memory.py`,
`commands.py`, `config.py`, `mcp_client.py` (stdio), `compaction.py`, `subagent.py`, `loop.py`, `entry.py`.

Tests: `tests/test_agent_harness.py` (29), `tests/test_agent_mcp.py` (6).

Not done: web fetch/search, auto memory, MCP over HTTP/resources/prompts, token streaming, background subagents.
`mipmoe/cli.py` is not wired; see the wiring lines in the lead report.
