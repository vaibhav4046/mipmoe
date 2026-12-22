"""Request/response middleware for the MipMoE gateway (pure functions).

* ``prefix``        canonical prefix stabiliser + cache_control slot mapping
* ``repair``        tool-call / JSON repair shield, schema subset validator
* ``diffcheck``     unified-diff hunk checker
* ``counters``      counters behind GET /metrics/middleware
* ``responses_api`` OpenAI Responses <-> chat-completions translation

``MIPMOE_MIDDLEWARE=0`` turns the stabiliser, the shield and the counters off.
"""
from __future__ import annotations

import os

from . import responses_api
from .counters import COUNTERS, upstream_cache_report
from .diffcheck import DiffReport, check_unified_diff, looks_like_unified_diff
from .prefix import (
    cache_fields,
    canonical_json,
    canonical_tools,
    common_prefix_len,
    has_cache_control,
    prefix_text,
    stabilize,
)
from .repair import (
    RepairError,
    ShieldedCall,
    ToolCallBuffer,
    match_tool_name,
    repair_json,
    shield_call,
    shield_calls,
    tool_schemas,
    validate_schema,
)

DISABLED = "0"


def enabled() -> bool:
    return os.environ.get("MIPMOE_MIDDLEWARE", "1") != DISABLED


def strict_schema() -> bool:
    """MIPMOE_TOOL_SCHEMA_STRICT=1 rejects schema-invalid tool arguments.

    Off by default: the client's own tool runner reports a schema error back
    to the model, which is a better recovery than failing the whole response.
    """
    return os.environ.get("MIPMOE_TOOL_SCHEMA_STRICT", "0") == "1"


__all__ = [
    "COUNTERS",
    "DiffReport",
    "RepairError",
    "ShieldedCall",
    "ToolCallBuffer",
    "cache_fields",
    "canonical_json",
    "canonical_tools",
    "check_unified_diff",
    "common_prefix_len",
    "enabled",
    "has_cache_control",
    "looks_like_unified_diff",
    "match_tool_name",
    "prefix_text",
    "repair_json",
    "responses_api",
    "shield_call",
    "shield_calls",
    "stabilize",
    "strict_schema",
    "tool_schemas",
    "upstream_cache_report",
    "validate_schema",
]
