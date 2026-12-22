"""MipMoE agent: runtime modes (chat, research, coding) and the tool-using harness (loop, permissions, hooks, MCP)."""
from .commands import CommandRegistry
from .compaction import compact_with_model
from .config import Settings, load_settings
from .hooks import HookRegistry, HookResult, command_hook
from .loop import Agent, AgentConfig
from .mcp_client import McpError, McpStdioClient, attach_mcp_tools
from .memory import Instructions, load_instructions
from .permissions import (
    ApprovalRequest,
    ApprovalRequired,
    PermissionDenied,
    PermissionEngine,
    Risk,
    ToolRefused,
)
from .subagent import SubagentSpec, load_subagents
from .tools import ToolError, ToolRegistry
from .client import ChatClient, ChatError, HttpChatClient, delegate, extract_json
from .coding import run_coding
from .paths import PathEscape, confine, resolve_inside
from .research import deep_research
from .runtime import MODES, AgentRuntime
from .skills import Skill, SkillError, SkillStore, distil_skill

__all__ = [
    "Agent",
    "AgentConfig",
    "ApprovalRequest",
    "ApprovalRequired",
    "CommandRegistry",
    "HookRegistry",
    "HookResult",
    "Instructions",
    "McpError",
    "McpStdioClient",
    "PermissionDenied",
    "PermissionEngine",
    "Risk",
    "Settings",
    "SubagentSpec",
    "ToolError",
    "ToolRefused",
    "ToolRegistry",
    "attach_mcp_tools",
    "command_hook",
    "compact_with_model",
    "load_instructions",
    "load_settings",
    "load_subagents",
    "MODES",
    "AgentRuntime",
    "ChatClient",
    "ChatError",
    "HttpChatClient",
    "PathEscape",
    "Skill",
    "SkillError",
    "SkillStore",
    "confine",
    "deep_research",
    "delegate",
    "distil_skill",
    "extract_json",
    "resolve_inside",
    "run_coding",
]
