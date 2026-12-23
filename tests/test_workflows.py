"""Workflows: neuro-router, checkpointed loop, shield, grading/export, versioned skills."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from apex_harness import workflows as wf
from apex_harness.agent.skills import SkillError
from apex_harness.workflows import cli as wf_cli
from apex_harness.workflows import neuro_router as nr


def msgs(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


# --- neuro-router -----------------------------------------------------------


def test_trivial_prompt_goes_fast_and_no_thinking() -> None:
    d = wf.route_task(msgs("What is 2+2?"))
    assert d.route == "fast" and not d.thinking and not d.parallel and d.score < 0.25


def test_score_is_continuous_and_monotonic_in_length() -> None:
    scores = [wf.route_task(msgs("word " * n)).score for n in (10, 500, 2000, 8000)]
    assert scores == sorted(scores) and len(set(scores)) == 4


def test_multi_file_ambiguous_tooling_request_escalates_to_swarm() -> None:
    files = " ".join(f"src/mod{i}.py" for i in range(8))
    text = f"maybe refactor {files} somehow, not sure what the best way is, figure out what if?? " + "x " * 4000
    tools = [{"name": f"t{i}"} for i in range(10)]
    d = wf.route_task(msgs(text), tools, low_confidence=0.9)
    assert d.route == "swarm" and d.parallel and d.thinking and not d.requires_approval


def test_mid_complexity_is_deep() -> None:
    d = wf.route_task(msgs("investigate src/a.py and src/b.py, maybe " + "z " * 3000), [{"name": "grep"}] * 4)
    assert d.route == "deep" and d.thinking and not d.parallel


def test_chief_of_staff_is_opt_in_and_always_needs_approval() -> None:
    cfg = nr.RouterConfig(deep_at=0.01, swarm_at=0.02, chief_at=0.03)
    prompt = msgs("investigate src/a.py maybe " + "x " * 3000)
    local = wf.route_task(prompt, config=cfg)
    assert local.route == "swarm" and "not opted in" in local.reason
    hybrid = wf.route_task(prompt, allow_chief_of_staff=True, config=cfg)
    assert hybrid.route == "chief_of_staff" and hybrid.requires_approval


def test_dispatch_refuses_hybrid_without_approval() -> None:
    cfg = nr.RouterConfig(deep_at=0.01, swarm_at=0.02, chief_at=0.03)
    d = wf.route_task(msgs("investigate src/a.py maybe " + "x " * 3000), allow_chief_of_staff=True, config=cfg)
    handlers = {r: (lambda r=r: r) for r in nr.ROUTES}
    with pytest.raises(PermissionError):
        wf.dispatch(d, handlers)
    assert wf.dispatch(d, handlers, approved=True) == "chief_of_staff"
    assert wf.dispatch(wf.route_task(msgs("hi")), handlers) == "fast"


# --- checkpointed loop -------------------------------------------------------


def _scripted(calls: list[int], crash_at: int | None = None, total: int = 5):
    def turn(messages: list[dict]) -> dict:
        step = len(calls) + 1
        if crash_at == step:
            raise RuntimeError("simulated crash")
        calls.append(step)
        last = step == total
        msg = {"role": "assistant", "content": "final" if last else ""}
        if not last:
            msg["tool_calls"] = [{"id": f"c{step}", "type": "function",
                                  "function": {"name": "read", "arguments": '{"path": "a.py"}'}}]
        return {"message": msg, "done": last,
                "tool_messages": [] if last else [{"role": "tool", "tool_call_id": f"c{step}", "content": "ok"}]}

    return turn


def test_checkpoint_after_every_turn_and_resume_after_crash(tmp_path: Path) -> None:
    calls: list[int] = []
    loop = wf.AgentLoop(wf.Checkpointer(tmp_path, "run1"), _scripted(calls, crash_at=3),
                        tools=[{"type": "function", "function": {"name": "read", "parameters": {}}}])
    with pytest.raises(RuntimeError):
        loop.run(msgs("task"))
    saved = json.loads((tmp_path / "run1.checkpoint.json").read_text(encoding="utf-8"))
    assert saved["step"] == 2 and calls == [1, 2]  # checkpoint written after each completed turn

    resumed: list[int] = []
    inner = _scripted([1, 2], total=5)

    def turn_after(messages: list[dict]) -> dict:
        resumed.append(len(messages))
        return inner(messages)

    state = wf.AgentLoop(wf.Checkpointer(tmp_path, "run1"), turn_after).run(msgs("ignored on resume"))
    assert state.done and state.step == 5 and len(resumed) == 3  # steps 3..5 only, 1-2 not re-run
    assert state.messages[0]["content"] == "task"


def test_fresh_run_ignores_checkpoint_when_resume_false(tmp_path: Path) -> None:
    calls: list[int] = []
    wf.AgentLoop(wf.Checkpointer(tmp_path, "r"), _scripted(calls, total=2)).run(msgs("a"))
    again: list[int] = []
    wf.AgentLoop(wf.Checkpointer(tmp_path, "r"), _scripted(again, total=2)).run(msgs("b"), resume=False)
    assert again == [1, 2]


def test_torn_checkpoint_means_start_over_not_half_resume(tmp_path: Path) -> None:
    (tmp_path / "r.checkpoint.json").write_text('{"run_id": "r", "step": 2, "messa', encoding="utf-8")
    assert wf.Checkpointer(tmp_path, "r").load() is None


def test_invalid_run_id_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        wf.Checkpointer(tmp_path, "../escape")


def test_max_steps_stops_a_runaway_loop(tmp_path: Path) -> None:
    calls: list[int] = []
    state = wf.AgentLoop(wf.Checkpointer(tmp_path, "r"), _scripted(calls, total=99)).run(msgs("a"), max_steps=3)
    assert not state.done and state.step == 3


def test_compaction_past_threshold_keeps_head_tail_and_pairs(tmp_path: Path) -> None:
    def turn(messages: list[dict]) -> dict:
        n = len(messages)
        return {"message": {"role": "assistant", "content": "x" * 400,
                            "tool_calls": [{"id": f"c{n}", "type": "function",
                                            "function": {"name": "read", "arguments": "{}"}}]},
                "tool_messages": [{"role": "tool", "tool_call_id": f"c{n}", "content": "y" * 400}],
                "done": n > 30}

    start = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "TASK"}]
    state = wf.AgentLoop(wf.Checkpointer(tmp_path, "r"), turn, compact_tokens=600, keep_tail=4).run(start)
    assert state.compactions >= 1
    assert state.messages[0]["content"] == "SYS" and state.messages[1]["content"] == "TASK"
    assert "compacted" in state.messages[2]["content"]
    assert state.messages[3]["role"] != "tool"  # tail never starts with an orphaned tool result
    assert len(state.messages) < 20


def test_compact_is_noop_when_nothing_to_drop() -> None:
    short = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    assert wf.compact(short) == short


def test_loop_repairs_broken_tool_call_json_and_drops_unusable_ones(tmp_path: Path) -> None:
    tools = [{"type": "function", "function": {"name": "read", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}}}}]

    def turn(messages: list[dict]) -> dict:
        return {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "Read", "arguments": "{'path': 'a.py',}"}},
            {"id": "2", "type": "function", "function": {"name": "nuke", "arguments": "{}"}},
        ]}, "done": True}

    state = wf.AgentLoop(wf.Checkpointer(tmp_path, "r"), turn, tools=tools).run(msgs("t"))
    calls = state.messages[-1]["tool_calls"]
    assert len(calls) == 1 and calls[0]["function"]["name"] == "read"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "a.py"}
    assert any("nuke" in n for n in state.notes)


# --- prefix stabilizer -------------------------------------------------------


def test_prefix_is_invariant_to_tool_order_key_order_and_think_blocks() -> None:
    t1 = {"type": "function", "function": {"name": "a", "parameters": {"type": "object", "properties": {}}}}
    t2 = {"type": "function", "function": {"name": "b", "parameters": {"properties": {}, "type": "object"}}}
    one = {"tools": [t1, t2], "messages": [{"role": "user", "content": "q"},
                                           {"role": "assistant", "content": "<think>hmm</think>answer"}]}
    two = {"tools": [t2, t1], "messages": [{"role": "user", "content": "q"},
                                           {"role": "assistant", "content": "answer"}]}
    assert wf.prefix_key(one) == wf.prefix_key(two)
    assert [t["function"]["name"] for t in wf.stabilize_request(one)["tools"]] == ["a", "b"]
    different = {**two, "messages": [{"role": "user", "content": "other"}]}
    assert wf.prefix_key(different) != wf.prefix_key(two)


# --- grading + export --------------------------------------------------------


def _trace(i: str, code: int = 0, final: str = "done", notes=None, task="fix bug") -> wf.Trace:
    msgs_ = [{"role": "user", "content": task},
             {"role": "assistant", "content": "", "tool_calls": [
                 {"id": "1", "function": {"name": "edit", "arguments": "{}"}}]},
             {"role": "tool", "tool_call_id": "1", "content": "ok"},
             {"role": "assistant", "content": final}]
    return wf.Trace(i, task, msgs_, {"exit_code": code, "notes": notes or []})


def test_grading_uses_recorded_outcomes_not_claims() -> None:
    assert wf.grade_trace(_trace("a"))["passed"]
    assert not wf.grade_trace(_trace("b", code=1, final="all tests pass!"))["passed"]
    assert not wf.grade_trace(_trace("c", notes=["bad call"]))["passed"]
    assert not wf.grade_trace(_trace("d", final=""))["passed"]
    assert not wf.grade_trace(_trace("e"), verifiers=())["passed"]


def test_export_only_passing_deduped_and_scrubbed(tmp_path: Path) -> None:
    secret = "sk-abcdefghijklmnopqrstuvwx"
    traces = [_trace("a"), _trace("a2"), _trace("bad", code=2),
              _trace("s", final=f"<think>plan</think>key {secret}", task="other task")]
    out = tmp_path / "gold.jsonl"
    counts = wf.export_passing(traces, out)
    assert counts == {"seen": 4, "exported": 2, "failed": 1, "duplicate": 1}
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["a", "s"]
    flat = out.read_text(encoding="utf-8")
    assert secret not in flat and "<think>" not in flat and "[REDACTED]" in flat
    assert all(set(m) <= {"role", "content", "tool_calls", "tool_call_id", "name"}
               for r in rows for m in r["messages"])


# --- versioned skills + forgetting regression --------------------------------


def test_skill_versions_archive_and_regression_blocks_forgetting(tmp_path: Path) -> None:
    skills = wf.VersionedSkills(tmp_path)
    v1 = skills.update("fix-imports", "How to fix imports", "Run ruff first. Then run pytest.",
                       [wf.Case("ruff", must_contain=("ruff",))])
    assert v1["version"] == 1 and skills.version("fix-imports") == 1
    v2 = skills.update("fix-imports", "How to fix imports", "Run ruff first. Then pytest. Check __init__.py.",
                       [wf.Case("init", must_contain=("__init__",))])
    assert v2["version"] == 2 and v2["cases"] == 2
    folder = tmp_path / ".apex" / "skills" / "fix-imports"
    assert "Then run pytest" in (folder / "versions" / "v1.md").read_text(encoding="utf-8")

    with pytest.raises(wf.RegressionError) as err:  # forgets ruff
        skills.update("fix-imports", "How to fix imports", "Check __init__.py only.")
    assert err.value.failed == ["ruff"]
    assert skills.version("fix-imports") == 2
    assert "ruff" in (folder / "SKILL.md").read_text(encoding="utf-8")  # the bad update never landed


def test_new_case_that_the_update_fails_is_rejected(tmp_path: Path) -> None:
    skills = wf.VersionedSkills(tmp_path)
    with pytest.raises(wf.RegressionError):
        skills.update("s", "d", "body text", [wf.Case("x", must_contain=("absent",))])
    assert skills.version("s") == 0
    with pytest.raises(SkillError):
        skills.update("../bad", "d", "body")


def test_append_lessons_from_passing_traces_makes_a_new_version(tmp_path: Path) -> None:
    skills = wf.VersionedSkills(tmp_path)
    skills.update("bugfix", "Fix bugs", "Read the failing test first.", [wf.Case("t", must_contain=("failing test",))])
    info = wf.append_lessons(skills, "bugfix", [_trace("a")])
    assert info["version"] == 2
    body = skills.store.read("bugfix").body
    assert "worked with edit" in body and "failing test" in body


# --- cli ----------------------------------------------------------------------


def test_cli_route_and_export(tmp_path: Path, capsys) -> None:
    parser = argparse.ArgumentParser()
    wf_cli.register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["workflow", "route", "hello there"])
    assert args.func(args) == 0 and '"route": "fast"' in capsys.readouterr().out
    src = tmp_path / "t.jsonl"
    t = _trace("a")
    src.write_text(json.dumps({"id": t.id, "task": t.task, "messages": t.messages, "outcome": t.outcome}) + "\n")
    args = parser.parse_args(["workflow", "export", str(src), "--out", str(tmp_path / "o.jsonl")])
    assert args.func(args) == 0 and (tmp_path / "o.jsonl").is_file()
