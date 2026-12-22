"""One enforcement point shared by the HTTP middleware and the MCP server.

``enforce(agent_id, action, ...)`` returns the allow decision or raises
``PolicyDenied``; either way one provenance record is written. The MCP server
calls it before running a tool::

    from mipmoe.governance import enforce, PolicyDenied
    enforce(agent_id, "search", tool="pager", body=json.dumps(arguments))

Mode (env ``MIPMOE_GOVERNANCE``): ``off`` | ``audit`` (log, never block) |
``enforce`` (block) | ``auto`` (default: enforce for requests that name an
agent or when manifests exist, pass anonymous traffic through unlogged).
"""
from __future__ import annotations

import os
from pathlib import Path

from .policy import ANONYMOUS, Decision, Manifest, PolicyStore, default_dir
from .provenance import ProvenanceLog

MODES = ("off", "audit", "enforce", "auto")


class PolicyDenied(PermissionError):
    def __init__(self, decision: Decision) -> None:
        super().__init__(f"{decision.action}: {decision.reason} (agent {decision.agent_id})")
        self.decision = decision


def mode() -> str:
    value = os.environ.get("MIPMOE_GOVERNANCE", "auto").strip().lower()
    return value if value in MODES else "auto"


def log_path(root: Path | None = None) -> Path:
    return (root or default_dir()) / "provenance.jsonl"


def _verbose() -> bool:
    return os.environ.get("MIPMOE_GOVERNANCE_VERBOSE", "") == "1"


def enforce(
    agent_id: str | None,
    action: str,
    *,
    tool: str | None = None,
    body: bytes | str | None = None,
    endpoint: str | None = None,
    store: PolicyStore | None = None,
    log: ProvenanceLog | None = None,
    force: bool = False,
) -> Decision:
    """Decide, log, and raise ``PolicyDenied`` when blocked.

    ``force`` ignores ``MIPMOE_GOVERNANCE=off/auto`` pass-through (used by
    tests and by callers that always want a decision).
    """
    current = mode()
    ident = (agent_id or "").strip() or ANONYMOUS
    store = store or PolicyStore()
    if not force and (current == "off" or (current == "auto" and ident == ANONYMOUS and not store.has_any())):
        return Decision(True, action, f"governance {current}: not enforced", ident)
    manifest: Manifest | None = store.load(ident) if ident != ANONYMOUS else None
    if manifest is None:
        decision = Decision(False, action, "default-deny: no manifest for this agent", ident)
    else:
        decision = manifest.decide(action)
    log = log or ProvenanceLog(log_path(store.root), verbose=_verbose())
    log.append(
        {
            "agent_id": decision.agent_id,
            "delegating_user_id": decision.delegating_user_id,
            "task": manifest.task if manifest else "",
            "action": action,
            "tool": tool,
            "endpoint": endpoint,
            "decision": "allow" if decision.allowed else "deny",
            "reason": decision.reason,
            "mode": current,
        },
        body,
    )
    if not decision.allowed and current != "audit":
        raise PolicyDenied(decision)
    return decision


# MCP tool -> action it performs. Unlisted tools are denied by default (unknown action).
MCP_TOOL_ACTIONS = {
    "mipmoe_model_status": "read", "models": "read",
    "mipmoe_pager_1m_query": "search", "pager_1m": "search",
    "mipmoe_deep_research": "search",
    "mipmoe_code_verify": "bench", "verify_edit": "bench",
    "mipmoe_spawn_swarm": "draft", "spawn_swarm": "draft",
    "mipmoe_skill_evolve": "draft",
    "vault_search": "search", "job_match": "read", "job_suggest_bullets": "draft",
}


def guard_mcp_call(tool: str, arguments: dict | None = None, *, agent_id: str | None = None) -> Decision:
    """One-liner for ``McpServer._call_tool``: raises ``PolicyDenied`` or returns the decision.

    ``agent_id`` defaults to env ``MIPMOE_AGENT_ID`` (stdio MCP has no headers). With no
    agent id and no manifests configured this is a pass-through (auto mode).
    """
    import json

    ident = agent_id or os.environ.get("MIPMOE_AGENT_ID")
    action = MCP_TOOL_ACTIONS.get(tool, f"unknown:{tool}")
    return enforce(ident, action, tool=tool, body=json.dumps(arguments or {}, sort_keys=True), endpoint="mcp")
