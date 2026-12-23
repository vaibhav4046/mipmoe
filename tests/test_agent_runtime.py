"""Agent runtime: modes, verified citations, coding loop, skills, confinement.

Every model call goes through ``FakeClient``; nothing here starts a server.
"""
from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from apex_harness.agent import (
    AgentRuntime,
    ChatError,
    PathEscape,
    SkillError,
    SkillStore,
    confine,
    deep_research,
    delegate,
    distil_skill,
    extract_json,
    resolve_inside,
    run_coding,
)
from apex_harness.agent.coding import CODING_SYSTEM, parse_edits
from apex_harness.agent.research import ANSWER_SYSTEM, PLAN_SYSTEM
from apex_harness.agent.skills import DISTIL_SYSTEM, normalize_name, parse_skill_md

CORPUS = {
    "docs/storage.md": (
        "# Storage\n\n## Index format\n\n"
        "The index is written atomically with a temporary file and a rename.\n"
        "Each file record stores a sha256 content hash.\n"
    ),
    "docs/limits.md": (
        "# Limits\n\n## Hot window\n\nThe hot window is clamped between 32K and 128K tokens.\n"
    ),
}
CALC = "def add(a, b):\n    return a - b\n\n\ndef twice(a):\n    return a - a\n"
CHECK = [sys.executable, "-c", "import calc; assert calc.add(2, 3) == 5, calc.add(2, 3)"]
SKILL_REPLY = json.dumps(
    {
        "name": "fix-arithmetic-operator",
        "description": "Fix a wrong arithmetic operator found by a failing assertion.",
        "instructions": "1. Read the failing assertion.\n2. Correct the operator.\n3. Re-run the check.",
    }
)


def write_tree(root: Path, files: dict[str, str]) -> Path:
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    return root


def completion(content: str, tool_calls: list | None = None) -> dict:
    message: dict = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}


class FakeClient:
    """Scripted chat client: one reply (or reply factory) per system prompt, in order."""

    def __init__(self, scripts: dict[str, list] | None = None, default: str = "ok") -> None:
        self.scripts = {key: list(value) for key, value in (scripts or {}).items()}
        self.default = default
        self.calls: list[dict] = []

    def system(self, payload: dict) -> str:
        first = payload["messages"][0]
        return first["content"] if first["role"] == "system" else ""

    def count(self, system_prefix: str) -> int:
        return sum(1 for call in self.calls if self.system(call).startswith(system_prefix))

    async def __call__(self, payload: dict) -> dict:
        self.calls.append(payload)
        system = self.system(payload)
        for prefix, replies in self.scripts.items():
            if system.startswith(prefix) and replies:
                reply = replies.pop(0)
                return completion(reply(payload) if callable(reply) else reply)
        return completion(self.default)


def edit(path: str, anchor: str, replacement: str) -> str:
    return json.dumps({"edits": [{"path": path, "anchor": anchor, "replacement": replacement}]})


def claims(*items: tuple[str, str, str]) -> Callable[[dict], str]:
    """Reply factory: claims cite the first passage id the prompt offers unless given one."""

    def build(payload: dict) -> str:
        prompt = payload["messages"][-1]["content"]
        first_id = prompt.split("[", 1)[1].split("]", 1)[0]
        return json.dumps(
            [{"claim": c, "source": s or first_id, "quote": q} for c, s, q in items]
        )

    return build


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    return write_tree(tmp_path / "corpus", CORPUS)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return write_tree(tmp_path / "repo", {"calc.py": CALC, "README.md": "# Calc\n\nAdds numbers.\n"})


# --- mode selection and chat ------------------------------------------------


def test_branch_router_picks_the_mode_unless_forced(tmp_path: Path) -> None:
    runtime = AgentRuntime(FakeClient(), tmp_path)

    coding = runtime.choose_mode(
        [{"role": "user", "content": "Fix src/app.py\n```py\nx = 1\n```"}]
    )
    research = runtime.choose_mode(
        [{"role": "user", "content": "Research the literature and summarize the papers"}]
    )
    chat = runtime.choose_mode([{"role": "user", "content": "hello there"}])

    assert (coding["mode"], research["mode"], chat["mode"]) == ("coding", "research", "chat")
    assert coding["route"]["branch"] == "coding_long_horizon"
    assert coding["forced"] is False
    forced = runtime.choose_mode([{"role": "user", "content": "hello"}], mode="research")
    assert forced == {"mode": "research", "forced": True, "route": None}
    with pytest.raises(ValueError, match="unknown mode"):
        runtime.choose_mode([], mode="agentic")


def test_chat_is_a_single_turn_with_optional_tools(tmp_path: Path) -> None:
    tool_call = {"id": "c1", "type": "function", "function": {"name": "clock", "arguments": "{}"}}

    class ToolClient(FakeClient):
        async def __call__(self, payload: dict) -> dict:
            self.calls.append(payload)
            return completion("<think>plan</think>It is noon.", [tool_call])

    client = ToolClient()
    tools = [{"type": "function", "function": {"name": "clock", "parameters": {"type": "object"}}}]
    result = asyncio.run(AgentRuntime(client, tmp_path).run("what time is it", tools=tools))

    assert len(client.calls) == 1
    assert client.calls[0]["tools"] == tools
    assert result["mode"] == "chat"
    assert result["content"] == "It is noon."  # reasoning block stripped
    assert result["tool_calls"] == [tool_call]  # returned, not executed
    assert result["selection"]["mode"] == "chat"

    plain = FakeClient(default="hi")
    asyncio.run(AgentRuntime(plain, tmp_path).run("hello", mode="chat"))
    assert "tools" not in plain.calls[0]


def test_coding_request_without_a_check_is_downgraded_to_chat(tmp_path: Path) -> None:
    result = asyncio.run(AgentRuntime(FakeClient(), tmp_path).run("fix it", mode="coding"))

    assert result["mode"] == "chat"
    assert "check_command" in result["selection"]["downgraded"]


def test_malformed_completion_is_a_chat_error(tmp_path: Path) -> None:
    async def broken(payload: dict) -> dict:
        return {"choices": []}

    with pytest.raises(ChatError):
        asyncio.run(AgentRuntime(broken, tmp_path).run("hello", mode="chat"))


def test_extract_json_handles_fences_and_prose() -> None:
    assert extract_json('Sure:\n```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    assert extract_json("no json here") is None
    assert extract_json('text {broken then [1, 2] end') == [1, 2]


# --- deep research ----------------------------------------------------------


def test_fabricated_citation_is_caught_and_removed(corpus: Path) -> None:
    client = FakeClient(
        {
            PLAN_SYSTEM: ["1. How is the index written?"],
            ANSWER_SYSTEM: [
                claims(
                    ("The index is written atomically.", "",
                     "written atomically with a temporary file and a rename"),
                    ("The index is compressed with zstd.", "",
                     "the index is compressed with zstd level 19"),
                )
            ],
        }
    )

    result = asyncio.run(deep_research(client, corpus, "How is the index stored?"))

    assert result["sub_questions"] == ["How is the index written?"]
    assert result["citations_checked"] == 2
    assert result["citations_failed"] == 1
    assert result["verified"] is False
    assert "written atomically" in result["answer"]
    assert "zstd" not in result["answer"]  # the unsupported claim was removed
    failed = [claim for claim in result["claims"] if not claim["verified"]]
    assert failed[0]["reason"] == "quote not found in the cited passage"
    assert "docs/storage.md" in result["answer"]  # real source location, not model text


def test_unsupported_claims_can_be_marked_instead(corpus: Path) -> None:
    client = FakeClient(
        {
            PLAN_SYSTEM: ["How is the index written?"],
            ANSWER_SYSTEM: [claims(("The index is encrypted.", "", "the index is encrypted at rest"))],
        }
    )

    result = asyncio.run(
        deep_research(client, corpus, "How is the index stored?", unsupported="mark")
    )

    assert "- [unverified] The index is encrypted." in result["answer"]
    assert (result["citations_checked"], result["citations_failed"]) == (1, 1)


def test_citation_must_point_at_a_provided_passage_and_quote_it(corpus: Path) -> None:
    client = FakeClient(
        {
            PLAN_SYSTEM: ["How is the index written?"],
            ANSWER_SYSTEM: [
                claims(
                    ("Cites a passage that was never shown.", "S99", "written atomically with"),
                    ("Quote too short to prove anything.", "", "index"),
                    ("Whitespace differences are tolerated.", "",
                     "written atomically   with a\ntemporary file"),
                )
            ],
        }
    )

    result = asyncio.run(deep_research(client, corpus, "How is the index stored?"))

    reasons = [claim["reason"] for claim in result["claims"]]
    assert reasons == [
        "cited source was not among the provided passages",
        "quote is shorter than 8 characters",
        "quote found in the cited passage",
    ]
    assert (result["citations_checked"], result["citations_failed"]) == (3, 2)


def test_research_plans_sub_questions_and_retrieves_through_the_pager(corpus: Path) -> None:
    client = FakeClient(
        {
            PLAN_SYSTEM: ["- What is the index format?\n- What is the hot window?"],
            ANSWER_SYSTEM: [
                claims(("Records store a hash.", "", "stores a sha256 content hash")),
                claims(("The window is clamped.", "", "clamped between 32K and 128K tokens")),
            ],
        }
    )

    result = asyncio.run(deep_research(client, corpus, "Describe index and window"))

    assert result["sub_questions"] == ["What is the index format?", "What is the hot window?"]
    assert {p["path"] for p in result["passages"]} == {"docs/storage.md", "docs/limits.md"}
    assert result["verified"] is True and result["citations_failed"] == 0
    assert (corpus / ".apex" / "context_index.json").is_file()
    answer_prompts = [c["messages"][-1]["content"] for c in client.calls[1:]]
    assert "sha256 content hash" in answer_prompts[0]
    assert "clamped between" in answer_prompts[1]


def test_research_without_evidence_reports_nothing_verified(corpus: Path) -> None:
    client = FakeClient({PLAN_SYSTEM: [""], ANSWER_SYSTEM: ["I think it is fine."]})

    result = asyncio.run(deep_research(client, corpus, "index format"))

    assert result["plan_fallback"] is True
    assert result["sub_questions"] == ["index format"]
    assert result["citations_checked"] == 0
    assert result["verified"] is False
    assert result["answer"] == ""
    assert result["errors"] == ["index format: reply was not a JSON array of claims"]


def test_research_delegates_sub_questions_through_run_many(corpus: Path) -> None:
    seen: list[list[str]] = []

    async def run_many(prompts: list[str]) -> list:
        seen.append(prompts)
        quote = "stores a sha256 content hash"
        return [
            json.dumps([{"claim": "Records store a hash.", "source": "S1", "quote": quote}]),
            {"text": "", "error": "slot timed out"},
        ]

    client = FakeClient({PLAN_SYSTEM: ["What is the index format?\nWhat is the hot window?"]})
    result = asyncio.run(
        deep_research(client, corpus, "Describe index and window", run_many=run_many)
    )

    assert result["delegated"] is True
    assert len(seen) == 1 and len(seen[0]) == 2
    assert client.count(ANSWER_SYSTEM) == 0  # answers came from the sub-agents
    assert result["citations_checked"] == 1 and result["citations_failed"] == 0
    assert result["errors"] == ["sub-agent 1: slot timed out"]


def test_delegate_requires_one_result_per_prompt() -> None:
    async def short(prompts: list[str]) -> list:
        return ["only one"]

    async def good(prompts: list[str]) -> list:
        return ["<think>x</think>a", {"content": "b"}, 3]

    with pytest.raises(ChatError, match="one result per prompt"):
        asyncio.run(delegate(short, ["a", "b"]))
    results = asyncio.run(delegate(good, ["a", "b", "c"]))
    assert [r["text"] for r in results] == ["a", "b", ""]
    assert results[2]["error"] == "unsupported result type: int"

    runtime = AgentRuntime(FakeClient(), ".", run_many=good)
    assert len(asyncio.run(runtime.delegate(["a", "b", "c"]))) == 3
    with pytest.raises(RuntimeError, match="run_many"):
        asyncio.run(AgentRuntime(FakeClient(), ".").delegate(["a"]))


# --- long-horizon coding ----------------------------------------------------


def test_coding_loop_fixes_the_bug_on_a_working_copy(repo: Path) -> None:
    client = FakeClient({CODING_SYSTEM: [edit("calc.py", "    return a - b\n", "    return a + b\n")]})

    result = asyncio.run(run_coding(client, repo, "make add() in calc.py add", CHECK))

    sent = client.calls[0]["messages"][1]["content"]
    assert sent.startswith("<files>") and "make add()" in sent.split("</files>")[-1]  # the task stands after the border

    assert result["success"] is True
    assert result["steps_used"] == 1
    assert result["changed_files"] == ["calc.py"]
    assert "+    return a + b" in result["diff"]
    assert result["promoted"] is False
    assert (repo / "calc.py").read_text(encoding="utf-8") == CALC  # repo untouched
    assert result["anchor_backend"] == "python"
    prompt = client.calls[0]["messages"][-1]["content"]
    assert "def add(a, b):" in prompt and "## Memory ledger" in prompt  # pager context


def test_coding_loop_promotes_only_on_request_and_success(repo: Path) -> None:
    client = FakeClient({CODING_SYSTEM: [edit("calc.py", "    return a - b\n", "    return a + b\n")]})

    result = asyncio.run(run_coding(client, repo, "fix add in calc.py", CHECK, promote=True))

    assert result["promoted"] is True
    assert "return a + b" in (repo / "calc.py").read_text(encoding="utf-8")


def test_ambiguous_anchor_is_rejected_and_fed_back(repo: Path) -> None:
    client = FakeClient(
        {
            CODING_SYSTEM: [
                edit("calc.py", "    return a - ", "    return a + "),  # matches twice
                edit("calc.py", "    return a - b\n", "    return a + b\n"),
            ]
        }
    )

    result = asyncio.run(run_coding(client, repo, "fix add in calc.py", CHECK))

    first, second = result["steps"]
    assert first["error"] == "calc.py: anchor is ambiguous: it matches 2 times"
    assert first["check"] is None and first["edits"] == []  # nothing applied, nothing run
    assert "rejected and nothing was applied" in client.calls[1]["messages"][-1]["content"]
    assert second["check"]["ok"] is True
    assert result["success"] is True


def test_check_failure_is_fed_back_until_fixed(repo: Path) -> None:
    client = FakeClient(
        {
            CODING_SYSTEM: [
                edit("calc.py", "    return a - b\n", "    return a * b\n"),
                edit("calc.py", "    return a * b\n", "    return a + b\n"),
            ]
        }
    )

    result = asyncio.run(run_coding(client, repo, "fix add in calc.py", CHECK))

    assert [step["check"]["ok"] for step in result["steps"]] == [False, True]
    feedback = client.calls[1]["messages"][-1]["content"]
    assert "The check failed" in feedback and "AssertionError" in feedback
    assert "return a * b" in client.calls[1]["messages"][-1]["content"]  # replanned context
    assert result["fixed_after_failure"] is True
    assert "AssertionError" in result["last_failure"]
    assert "+    return a + b" in result["fix_diff"]


def test_coding_loop_stops_at_the_step_limit(repo: Path) -> None:
    wrong = [edit("calc.py", "def add(a, b):", "def add(a, b):  # tried") for _ in range(5)]
    wrong[1] = edit("calc.py", "def add(a, b):  # tried", "def add(a, b):  # again")
    client = FakeClient({CODING_SYSTEM: wrong})

    result = asyncio.run(run_coding(client, repo, "fix add in calc.py", CHECK, max_steps=2))

    assert result["success"] is False
    assert result["steps_used"] == 2 and result["max_steps"] == 2
    assert client.count(CODING_SYSTEM) == 2
    assert (repo / "calc.py").read_text(encoding="utf-8") == CALC


@pytest.mark.parametrize(
    "path",
    ["../outside.py", "sub/../../outside.py", "/abs/outside.py", "C:/outside.py",
     ".git/hooks/pre-commit", ".GIT./config", ".apex/skills/x/SKILL.md"],
)
def test_edits_outside_the_repo_root_are_rejected(repo: Path, path: str) -> None:
    client = FakeClient({CODING_SYSTEM: [edit(path, "", "pwned\n")]})

    result = asyncio.run(
        run_coding(client, repo, "write a file", CHECK, max_steps=1, promote=True)
    )

    assert result["success"] is False
    assert result["steps"][0]["error"]
    assert result["steps"][0]["check"] is None
    assert result["changed_files"] == []
    assert not (repo.parent / "outside.py").exists()
    assert not (repo / ".git").exists()
    assert not (repo / ".apex" / "skills").exists()


def test_check_command_must_be_an_argument_list(repo: Path) -> None:
    for bad in ("pytest -q", [], ["pytest", 1]):
        with pytest.raises(ValueError, match="check_command"):
            asyncio.run(run_coding(FakeClient(), repo, "task", bad))  # type: ignore[arg-type]


def test_new_files_and_crlf_files_are_handled(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_bytes(b"def add(a, b):\r\n    return a - b\r\n")
    reply = json.dumps(
        {
            "edits": [
                {"path": "calc.py", "anchor": "def add(a, b):\n    return a - b\n",
                 "replacement": "def add(a, b):\n    return a + b\n"},
                {"path": "pkg/extra.py", "anchor": "", "replacement": "VALUE = 1\n"},
            ]
        }
    )
    client = FakeClient({CODING_SYSTEM: [reply]})

    result = asyncio.run(run_coding(client, repo, "fix add", CHECK, promote=True))

    assert result["success"] is True
    assert result["changed_files"] == ["calc.py", "pkg/extra.py"]
    assert (repo / "calc.py").read_bytes() == b"def add(a, b):\r\n    return a + b\r\n"
    assert (repo / "pkg/extra.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_parse_edits_rejects_malformed_replies() -> None:
    assert parse_edits('{"path": "a.py", "anchor": "x", "replacement": "y"}')[0]["path"] == "a.py"
    for bad in ("no json", '{"edits": []}', '{"edits": [{"path": "a.py"}]}', "[1, 2]"):
        with pytest.raises(ValueError):
            parse_edits(bad)


# --- path confinement -------------------------------------------------------


def test_resolve_inside_and_confine(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()

    assert resolve_inside(root, "src/a.py") == (root / "src" / "a.py").resolve()
    assert resolve_inside(root, ".") == root.resolve()
    for bad in ("../elsewhere", "src/../../elsewhere", str(outside), "C:\\x", "a\x00b"):
        with pytest.raises(PathEscape):
            resolve_inside(root, bad)
    with pytest.raises(PathEscape):
        resolve_inside(root, ".git/config", protect=True)
    assert resolve_inside(root, ".git/config") == (root / ".git" / "config").resolve()

    assert confine(root, str(root / "src")) == (root / "src").resolve()
    with pytest.raises(PathEscape, match="outside the workspace"):
        confine(root, str(outside))
    with pytest.raises(PathEscape):
        confine(root, "../elsewhere")


def test_symlink_out_of_the_root_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    try:
        (root / "link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not available to this user")

    with pytest.raises(PathEscape, match="outside the root"):
        resolve_inside(root, "link/secret.txt")


# --- skills -----------------------------------------------------------------


def test_skill_store_writes_the_agentskills_layout(tmp_path: Path) -> None:
    store = SkillStore(tmp_path)

    store.write("index-repair", 'Repair a "broken" index: rebuild it.', "1. Delete it.\n2. Re-run.",
                verified=True)

    path = tmp_path / ".apex" / "skills" / "index-repair" / "SKILL.md"
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\nname: index-repair\ndescription: ")
    meta, body = parse_skill_md(text)
    assert meta == {"name": "index-repair", "description": 'Repair a "broken" index: rebuild it.'}
    assert body == "1. Delete it.\n2. Re-run."
    assert store.read("index-repair").description == 'Repair a "broken" index: rebuild it.'
    assert [skill.name for skill in store.list()] == ["index-repair"]


def test_skill_is_refused_without_verification(tmp_path: Path) -> None:
    store = SkillStore(tmp_path)

    for flag in (False, None, 1, "yes"):
        with pytest.raises(SkillError, match="verification did not pass"):
            store.write("some-skill", "desc", "body", verified=flag)  # type: ignore[arg-type]
    assert not (tmp_path / ".apex").exists()


@pytest.mark.parametrize(
    "name",
    ["../evil", "..", "a/b", "a\\b", "C:evil", ".hidden", "trailing-", "-leading", "two--hyphens",
     "UPPER", "with space", "dot.name", "", "x" * 65, "nul\x00byte"],
)
def test_skill_names_cannot_escape_the_skills_directory(tmp_path: Path, name: str) -> None:
    store = SkillStore(tmp_path)

    with pytest.raises(SkillError):
        store.write(name, "desc", "body", verified=True)
    with pytest.raises(SkillError):
        store.read(name)
    assert not (tmp_path / ".apex").exists()
    assert not (tmp_path / "evil").exists()


def test_normalize_name_refuses_path_like_names() -> None:
    assert normalize_name("  Fix Arithmetic_Operator ") == "fix-arithmetic-operator"
    for bad in ("../../etc/passwd", "skills/../../x", "a.b", None, 7):
        with pytest.raises(SkillError):
            normalize_name(bad)


def test_model_chosen_skill_name_cannot_escape(tmp_path: Path) -> None:
    reply = json.dumps({"name": "../../evil", "description": "d", "instructions": "do it"})
    client = FakeClient({DISTIL_SYSTEM: [reply]})

    outcome = asyncio.run(
        distil_skill(client, SkillStore(tmp_path / "ws"), task="t", evidence="e", verified=True)
    )

    assert outcome["written"] is False and "invalid skill name" in outcome["reason"]
    assert not (tmp_path / "evil").exists()
    assert not (tmp_path / "ws").exists()


def test_skill_search_is_lexical(tmp_path: Path) -> None:
    store = SkillStore(tmp_path)
    store.write("fix-arithmetic-operator", "Fix a wrong arithmetic operator.", "Read the assertion.",
                verified=True)
    store.write("write-changelog", "Write a changelog entry.", "List the changes.", verified=True)

    assert [s.name for s in store.search("fix the arithmetic in calc")] == ["fix-arithmetic-operator"]
    assert store.search("completely unrelated words") == []
    assert [s.name for s in store.search("write changelog operator", limit=1)] == ["write-changelog"]


def test_skill_is_written_after_a_passing_coding_task(repo: Path) -> None:
    client = FakeClient(
        {
            CODING_SYSTEM: [edit("calc.py", "    return a - b\n", "    return a + b\n")],
            DISTIL_SYSTEM: [SKILL_REPLY],
        }
    )

    result = asyncio.run(AgentRuntime(client, repo).code("fix add in calc.py", CHECK))

    assert result["skill"] == {
        "written": True, "name": "fix-arithmetic-operator",
        "path": ".apex/skills/fix-arithmetic-operator/SKILL.md", "fix_recorded": False,
    }
    skill = SkillStore(repo).read("fix-arithmetic-operator")
    assert "Correct the operator" in skill.body
    distil_prompt = [c for c in client.calls if client.system(c) == DISTIL_SYSTEM][0]
    assert "+    return a + b" in distil_prompt["messages"][-1]["content"]  # real diff as evidence


def test_skill_is_not_written_when_the_check_fails(repo: Path) -> None:
    client = FakeClient(
        {
            CODING_SYSTEM: [edit("calc.py", "    return a - b\n", "    return a * b\n")],
            DISTIL_SYSTEM: [SKILL_REPLY],
        }
    )

    result = asyncio.run(
        AgentRuntime(client, repo).code("fix add in calc.py", CHECK, max_steps=1)
    )

    assert result["success"] is False
    assert result["skill"] == {"written": False, "reason": "verification did not pass"}
    assert client.count(DISTIL_SYSTEM) == 0  # the model was not even asked
    assert not (repo / ".apex" / "skills").exists()


def test_fix_after_failure_is_recorded_in_the_skill(repo: Path) -> None:
    client = FakeClient(
        {
            CODING_SYSTEM: [
                edit("calc.py", "    return a - b\n", "    return a * b\n"),
                edit("calc.py", "    return a * b\n", "    return a + b\n"),
            ],
            DISTIL_SYSTEM: [SKILL_REPLY],
        }
    )

    result = asyncio.run(AgentRuntime(client, repo).code("fix add in calc.py", CHECK))

    assert result["skill"]["written"] is True and result["skill"]["fix_recorded"] is True
    body = SkillStore(repo).read("fix-arithmetic-operator").body
    assert "## Failure that was fixed" in body
    assert "AssertionError" in body  # the real check output
    assert "+    return a + b" in body  # the real fixing diff


def test_retrieved_skills_feed_the_next_task(repo: Path) -> None:
    SkillStore(repo).write(
        "fix-arithmetic-operator", "Fix a wrong arithmetic operator in calc.",
        "Check the operator first.", verified=True,
    )
    client = FakeClient({CODING_SYSTEM: [edit("calc.py", "    return a - b\n", "    return a + b\n")]})

    result = asyncio.run(
        AgentRuntime(client, repo).code("fix the arithmetic in calc.py", CHECK, learn=False)
    )

    assert result["skills_used"] == ["fix-arithmetic-operator"]
    prompt = client.calls[0]["messages"][-1]["content"]
    assert "## Relevant skills" in prompt and "Check the operator first." in prompt
    assert "skill" not in result  # learn=False


def test_research_skill_is_written_only_when_every_citation_verifies(corpus: Path) -> None:
    good = claims(("Records store a hash.", "", "stores a sha256 content hash"))
    bad = claims(("The index is compressed.", "", "compressed with zstd level 19"))
    reply = json.dumps({"name": "research-index-format", "description": "Find index facts.",
                        "instructions": "Search the storage docs."})

    failing = FakeClient({PLAN_SYSTEM: ["index format"], ANSWER_SYSTEM: [bad], DISTIL_SYSTEM: [reply]})
    result = asyncio.run(AgentRuntime(failing, corpus).research("What is the index format?"))
    assert result["skill"]["written"] is False
    assert failing.count(DISTIL_SYSTEM) == 0
    assert not (corpus / ".apex" / "skills").exists()

    passing = FakeClient({PLAN_SYSTEM: ["index format"], ANSWER_SYSTEM: [good], DISTIL_SYSTEM: [reply]})
    result = asyncio.run(AgentRuntime(passing, corpus).research("What is the index format?"))
    assert result["skill"]["written"] is True
    assert SkillStore(corpus).exists("research-index-format")


def test_research_corpus_is_confined_to_the_workspace(corpus: Path) -> None:
    runtime = AgentRuntime(FakeClient(), corpus)

    with pytest.raises(PathEscape):
        asyncio.run(runtime.research("question", corpus=".."))
    with pytest.raises(PathEscape):
        asyncio.run(runtime.research("question", corpus=str(corpus.parent)))


def test_learn_from_check_writes_only_when_the_check_passes(repo: Path) -> None:
    passing = [sys.executable, "-c", "raise SystemExit(0)"]
    failing = [sys.executable, "-c", "raise SystemExit(3)"]
    client = FakeClient({DISTIL_SYSTEM: [SKILL_REPLY, SKILL_REPLY]})
    runtime = AgentRuntime(client, repo)

    failed = asyncio.run(runtime.learn_from_check("fix add", failing))
    assert failed["check"]["returncode"] == 3
    assert failed["skill"]["written"] is False
    assert not (repo / ".apex" / "skills").exists()

    passed = asyncio.run(runtime.learn_from_check("fix add", passing, notes="operator was wrong"))
    assert passed["skill"]["written"] is True
    assert SkillStore(repo).exists("fix-arithmetic-operator")


def test_existing_skill_gains_a_section_instead_of_being_replaced(tmp_path: Path) -> None:
    store = SkillStore(tmp_path)
    store.write("fix-arithmetic-operator", "Original description.", "Original steps.", verified=True)
    client = FakeClient({DISTIL_SYSTEM: [SKILL_REPLY]})

    outcome = asyncio.run(distil_skill(client, store, task="t", evidence="e", verified=True))

    skill = store.read("fix-arithmetic-operator")
    assert outcome["written"] is True
    assert skill.description == "Original description."
    assert skill.body.startswith("Original steps.")
    assert "## Update (" in skill.body and "Correct the operator" in skill.body
