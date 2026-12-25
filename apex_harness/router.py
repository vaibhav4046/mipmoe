"""Adaptive workload profiler and routing plan for chat/completions.

``classify()`` labels a request as coding, research or chat from cheap,
deterministic features: tool names, code fences, file paths, diff markers,
document length and question shape. ``route()`` turns the label plus an
estimated context size into a serving plan (virtual pager, pager budget,
prefix cache, suffix verifier, preferred backend).

Scoring (documented so it stays reviewable):

  coding   = 2 per code fence (max 4)
           + 1 per distinct file path (max 3)
           + 3 per coding tool name (max 3)
           + 2 for a diff header
  research = 2 per strong research term, e.g. paper/arxiv/literature (max 4)
           + 1 per soft term, e.g. summarize/explain/compare (max 3)
           + 2 for a long document
           + 1 when a long document is also phrased as a question

coding wins when it is >= 2 and >= research, then research when >= 2,
otherwise chat. Ties prefer coding because code text also reads as prose.
"""
from __future__ import annotations

import json
import re

WORKLOADS = ("coding", "research", "chat")

# Pager sizing: 32 KiB..128 KiB of source, see context_pager/pager.py.
PAGER_MIN_TOKENS = 32768
PAGER_MAX_TOKENS = 131072
LONG_INPUT_TOKENS = 32768
BYTES_PER_TOKEN = 4

BACKEND_NAMES = (
    "llama", "mantissa", "polystrata", "strata",
    "betelgeuse", "magnitude", "pithos",
)

CODE_TOOL_NAMES = frozenset(
    {
        "read", "write", "edit", "multiedit", "bash", "shell", "grep", "glob",
        "apply_patch", "str_replace", "todowrite", "notebookedit",
    }
)

_STRONG_RESEARCH_TERMS = (
    "research", "paper", "papers", "arxiv", "literature", "survey",
    "citation", "sources", "study",
)
_SOFT_RESEARCH_TERMS = (
    "summarize", "summary", "explain", "compare", "analysis", "report",
    "document", "essay",
)

_FILE_PATH_RE = re.compile(
    r"[A-Za-z]:\\[^\s:*?\"<>|]+"
    r"|(?<![\w.-])(?<![\w.-]/)(?:[\w.-]+/)+[\w.-]+\.\w{1,8}"      # a match starts only where a name starts, else a long
    r"|(?<![\w-])[\w-]+\.(?:py|ts|tsx|js|jsx|go|rs|java|kt|cs|cpp|cc|c|h|hpp"
    r"|json|ya?ml|toml|md|sh|ps1|sql|html|css)\b"
)
_DIFF_RE = re.compile(r"^(?:diff --git|@@|\+\+\+ |--- )", re.MULTILINE)
_QUESTION_START = (
    "who", "what", "when", "where", "why", "how", "which",
    "can", "could", "should", "is", "are", "does", "do",
)
LONG_DOC_CHARS = 8000


def _block_text(content) -> str:
    """Flatten OpenAI/Anthropic content (string, block list or dict) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if content.get("type") == "tool_use":
            return (
                f"{content.get('name', '')} "
                f"{json.dumps(content.get('input', {}), sort_keys=True)}"
            )
        for key in ("text", "content"):
            if key in content:
                return _block_text(content[key])
        return ""
    if isinstance(content, list):
        return "\n".join(_block_text(item) for item in content)
    return str(content)


def message_text(messages: list[dict]) -> str:
    """All text and tool arguments in the conversation, in order."""
    parts: list[str] = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        parts.append(_block_text(message.get("content")))
        parts.append(_block_text(message.get("reasoning_content")))
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict):
                parts.append(str(function.get("name") or ""))
                parts.append(str(function.get("arguments") or ""))
    return "\n".join(part for part in parts if part)


def tool_names(messages: list[dict]) -> set[str]:
    """Lowercased tool names from OpenAI tool_calls and Anthropic blocks."""
    names: set[str] = set()
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict) and function.get("name"):
                names.add(str(function["name"]).lower())
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_use"
                    and block.get("name")
                ):
                    names.add(str(block["name"]).lower())
        if message.get("role") == "tool" and message.get("name"):
            names.add(str(message["name"]).lower())
    return names


def _is_question(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.endswith("?"):
        return True
    first = stripped.split(None, 1)[0].lower().strip(",:;")
    return first in _QUESTION_START


def features(messages: list[dict]) -> dict:
    """Cheap deterministic feature counts and scores for one request."""
    text = message_text(messages)
    lowered = text.lower()
    tools = tool_names(messages)

    fences = text.count("```") // 2
    file_paths = len(set(_FILE_PATH_RE.findall(text)))
    code_tools = len(tools & CODE_TOOL_NAMES)
    has_diff = bool(_DIFF_RE.search(text))
    strong_terms = sum(lowered.count(term) for term in _STRONG_RESEARCH_TERMS)
    soft_terms = sum(lowered.count(term) for term in _SOFT_RESEARCH_TERMS)
    long_document = len(text) >= LONG_DOC_CHARS
    question = _is_question(text)

    coding_score = (
        min(fences * 2, 4)
        + min(file_paths, 3)
        + min(code_tools * 3, 3)
        + (2 if has_diff else 0)
    )
    research_score = (
        min(strong_terms * 2, 4)
        + min(soft_terms, 3)
        + (2 if long_document else 0)
        + (1 if question and long_document else 0)
    )
    return {
        "chars": len(text),
        "code_fences": fences,
        "file_paths": file_paths,
        "code_tools": code_tools,
        "has_diff": has_diff,
        "strong_terms": strong_terms,
        "soft_terms": soft_terms,
        "long_document": long_document,
        "question": question,
        "coding_score": coding_score,
        "research_score": research_score,
    }


def classify(messages: list[dict]) -> str:
    """Workload label: "coding", "research" or "chat" (see module docstring)."""
    profiled = features(messages)
    if profiled["coding_score"] >= 2 and (
        profiled["coding_score"] >= profiled["research_score"]
    ):
        return "coding"
    if profiled["research_score"] >= 2:
        return "research"
    return "chat"


def estimate_tokens(messages: list[dict]) -> int:
    """Rough prompt size at 4 bytes per token; enough for routing."""
    return len(message_text(messages)) // BYTES_PER_TOKEN


def pager_budget(ctx_tokens: int) -> int:
    """A quarter of the context, power-of-two, clamped to 32K..128K tokens."""
    target = max(1, int(ctx_tokens)) // 4
    budget = PAGER_MIN_TOKENS
    while budget < target and budget < PAGER_MAX_TOKENS:
        budget *= 2
    return min(budget, PAGER_MAX_TOKENS)


def backend_preference() -> str:
    """First available backend in detect_backends() order, else llama."""
    try:
        from apex_harness.backends import detect_backends

        for backend in detect_backends():
            if backend.available():
                return backend.name
    except Exception:  # routing must never fail on a backend probe
        pass
    return "llama"


def route(workload: str, ctx_tokens: int) -> dict:
    """Serving plan for a workload and an estimated context size."""
    if workload not in WORKLOADS:
        raise ValueError(f"unknown workload: {workload!r} (choose from {', '.join(WORKLOADS)})")
    ctx_tokens = max(0, int(ctx_tokens))
    long_input = ctx_tokens >= LONG_INPUT_TOKENS
    return {
        "workload": workload,
        "ctx_tokens": ctx_tokens,
        "virtual_pager": bool(long_input and workload in ("coding", "research")),
        # The budget the pager would use; virtual_pager says if it is engaged.
        "pager_budget": pager_budget(ctx_tokens),
        "prefix_cache": True,
        "suffix_verifier": True,
        "backend": backend_preference(),
    }


def compact_plan(plan: dict) -> str:
    """Stable one-line JSON for the X-Apex-Route header."""
    return json.dumps(plan, separators=(",", ":"), sort_keys=True)
