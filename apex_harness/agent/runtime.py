"""Agent runtime: mode selection, the three modes, skills and delegation.

Modes are ``chat`` (one turn, tools optional), ``research`` (cited answers
over a local corpus) and ``coding`` (edit/check loop). The mode is forced by
the caller or chosen by the branch router. After a research or coding task
whose check passed, the working pattern is distilled into a skill; skills
matching the next task are fed into its context.
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from apex_harness import router

from .client import ChatClient, delegate, reply_message, reply_text
from .coding import DEFAULT_CHECK_TIMEOUT_S, _run_check, run_coding
from .paths import confine
from .research import deep_research
from .skills import SkillStore, distil_skill, extra_skill_dirs_from_env, render_skills

MODES = ("chat", "research", "coding")
EVIDENCE_CHARS = 6000
BRANCH_MODES = {
    "chat_fast_tools": "chat",
    "research_1m_retrieval": "research",
    "coding_long_horizon": "coding",
}
RunMany = Callable[[list[str]], Awaitable[list]]


def _classifier_route(messages: list[dict]) -> dict:
    """Fallback when meta_harness.branch_router is not importable (not packaged)."""
    workload = router.classify(messages)
    branch = next(b for b, mode in BRANCH_MODES.items() if mode == workload)
    return {"branch": branch, "workload": workload, "config": {},
            "config_source": "none (meta_harness.branch_router not importable)"}


def default_branch_router() -> Callable[[list[dict]], dict]:
    try:
        from meta_harness.branch_router import route_request
    except ImportError:
        return _classifier_route
    return route_request


def _as_messages(request: str | list[dict]) -> list[dict]:
    return [{"role": "user", "content": request}] if isinstance(request, str) else list(request)


def _last_user_text(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return router.message_text([message])
    return router.message_text(messages)


class AgentRuntime:
    """Runs requests against an injected chat client inside one workspace."""

    def __init__(
        self,
        client: ChatClient,
        workspace: str | Path,
        *,
        run_many: RunMany | None = None,
        branch_router: Callable[[list[dict]], dict] | None = None,
    ) -> None:
        self.client = client
        self.workspace = Path(workspace).resolve()
        self.run_many = run_many
        self.branch_router = branch_router or default_branch_router()
        self.skills = SkillStore(self.workspace, extra_roots=extra_skill_dirs_from_env())

    def choose_mode(self, messages: list[dict], mode: str | None = None) -> dict:
        """Forced mode, or the branch router's pick with its explanation."""
        if mode is not None:
            if mode not in MODES:
                raise ValueError(f"unknown mode: {mode!r} (choose from {', '.join(MODES)})")
            return {"mode": mode, "forced": True, "route": None}
        route = self.branch_router(messages)
        return {"mode": BRANCH_MODES[route["branch"]], "forced": False, "route": route}

    async def chat(
        self, messages: list[dict], tools: list[dict] | None = None, **params: Any
    ) -> dict:
        """One model turn. Tool calls are returned to the caller, not executed."""
        payload = {"messages": messages, **params}
        if tools:
            payload["tools"] = tools
        response = await self.client(payload)
        return {
            "mode": "chat",
            "content": reply_text(response),
            "tool_calls": reply_message(response).get("tool_calls") or [],
        }

    async def delegate(self, prompts: list[str]) -> list[dict]:
        """Run prompts as parallel sub-agents through the injected ``run_many``."""
        if self.run_many is None:
            raise RuntimeError("no run_many coroutine was injected")
        return await delegate(self.run_many, prompts)

    async def research(
        self, question: str, corpus: str = ".", *, learn: bool = True, **options: Any
    ) -> dict:
        used = self.skills.search(question)
        result = await deep_research(
            self.client, confine(self.workspace, corpus), question,
            run_many=self.run_many, skills_text=render_skills(used), **options,
        )
        result["skills_used"] = [skill.name for skill in used]
        if learn:
            evidence = "\n".join(
                f"- {c['claim']} [{c['source']}]" for c in result["claims"] if c["verified"]
            )
            result["skill"] = await distil_skill(
                self.client, self.skills, task=question,
                evidence=f"Verified claims and their sources:\n{evidence}",
                verified=result["verified"],
            )
        return result

    async def code(
        self, task: str, check_command: Sequence[str], *, learn: bool = True, **options: Any
    ) -> dict:
        used = self.skills.search(task)
        result = await run_coding(
            self.client, self.workspace, task, check_command,
            skills_text=render_skills(used), **options,
        )
        result["skills_used"] = [skill.name for skill in used]
        if learn:
            result["skill"] = await distil_skill(
                self.client, self.skills, task=task,
                evidence=(
                    f"Check command: {list(check_command)}\n"
                    f"Diff that passed:\n{result['diff'][:EVIDENCE_CHARS]}"
                ),
                verified=result["success"],
                failure=result["last_failure"], fix_diff=result["fix_diff"],
            )
        return result

    async def learn_from_check(
        self, task: str, check_command: Sequence[str], notes: str = "",
        timeout: float = DEFAULT_CHECK_TIMEOUT_S,
    ) -> dict:
        """Distil a skill for work done elsewhere, gated on running its check here."""
        check = await asyncio.to_thread(_run_check, list(check_command), self.workspace, timeout)
        skill = await distil_skill(
            self.client, self.skills, task=task,
            evidence=f"Check command: {list(check_command)} (exit 0)\nNotes:\n{notes}",
            verified=check["ok"],
        )
        return {"check": check, "skill": skill}

    async def run(
        self,
        request: str | list[dict],
        *,
        mode: str | None = None,
        tools: list[dict] | None = None,
        check_command: Sequence[str] | None = None,
        corpus: str = ".",
        **options: Any,
    ) -> dict:
        """Route a request to a mode and run it."""
        messages = _as_messages(request)
        choice = self.choose_mode(messages, mode)
        text = _last_user_text(messages)
        if choice["mode"] == "coding" and not check_command:
            # The coding loop is defined by its check; without one this is a chat turn.
            result = await self.chat(messages, tools)
            choice = {**choice, "downgraded": "coding mode needs a check_command"}
        elif choice["mode"] == "coding":
            result = await self.code(text, check_command, **options)
        elif choice["mode"] == "research":
            result = await self.research(text, corpus, **options)
        else:
            result = await self.chat(messages, tools, **options)
        return {**result, "selection": choice}
