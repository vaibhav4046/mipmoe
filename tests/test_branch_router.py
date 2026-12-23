"""Pre-execution branch router: deterministic classification plus per-branch config."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from meta_harness import branch_router
from meta_harness.branch_router import (
    BRANCHES,
    DEFAULT_CONFIGS,
    branch_config,
    route_request,
)
from apex_harness import router

CODING = "Fix the failing test in src/app.py\n```py\nassert add(2, 3) == 5\n```"
RESEARCH = "Research the literature on sparse MoE routing and summarize the papers"
CHAT = "hello, how are you today"


def write_pareto(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "pareto.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_requests_map_onto_the_three_branches() -> None:
    assert BRANCHES == ("coding_long_horizon", "research_1m_retrieval", "chat_fast_tools")
    assert route_request(CODING)["branch"] == "coding_long_horizon"
    assert route_request(RESEARCH)["branch"] == "research_1m_retrieval"
    assert route_request(CHAT)["branch"] == "chat_fast_tools"
    assert route_request([{"role": "user", "content": CODING}])["branch"] == "coding_long_horizon"


def test_result_explains_the_decision_with_the_classifier_features() -> None:
    messages = [{"role": "user", "content": CODING}]
    result = route_request(messages)

    assert result["workload"] == router.classify(messages) == "coding"
    features = router.features(messages)
    assert result["features"]["coding_score"] == features["coding_score"] >= 2
    assert result["features"]["code_fences"] == 1
    assert result["features"]["file_paths"] >= 1
    assert result["rule"] == (
        f"coding_score {features['coding_score']} >= 2 and >= research_score "
        f"{features['research_score']}"
    )
    assert "below 2" in route_request(CHAT)["rule"]
    assert route_request(RESEARCH)["features"]["strong_terms"] >= 1
    assert result["ctx_tokens_estimate"] == router.estimate_tokens(messages)


def test_routing_is_deterministic_and_makes_no_backend_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("the branch router must not probe a backend")

    monkeypatch.setattr(router, "route", forbidden)
    monkeypatch.setattr("httpx.get", forbidden)
    monkeypatch.setattr("httpx.post", forbidden)

    assert route_request(CODING) == route_request(CODING)
    assert json.dumps(route_request(RESEARCH), sort_keys=True) == json.dumps(
        route_request(RESEARCH), sort_keys=True
    )


def test_frontier_only_schema_falls_back_to_the_documented_default(tmp_path: Path) -> None:
    frontier_only = {
        "objectives": [{"name": "task_pass_rate", "direction": "max"}],
        "frontier": [{"candidate": "cand_0001", "metrics": {"task_pass_rate": 1.0}}],
        "dropped": [],
    }
    result = route_request(CODING, write_pareto(tmp_path, frontier_only))

    assert result["config"] == DEFAULT_CONFIGS["coding_long_horizon"]
    assert result["config_source"] == "default"
    assert result["candidate"] is None
    assert result["fallback_reason"] == (
        "pareto.json has no per-branch entry branches.coding_long_horizon "
        "(top-level keys: dropped, frontier, objectives)"
    )


def test_repository_pareto_file_always_yields_a_usable_config() -> None:
    # The live file is rewritten by the optimizer, so only shape is asserted here.
    for request in (CODING, RESEARCH, CHAT):
        result = route_request(request)
        assert set(DEFAULT_CONFIGS[result["branch"]]) <= set(result["config"])
        assert (result["config_source"] == "default") == (result["fallback_reason"] is not None)


def test_inline_branch_config_overrides_the_default(tmp_path: Path) -> None:
    pareto = write_pareto(
        tmp_path,
        {"branches": {"chat_fast_tools": {"candidate": "cand_9", "config": {"max_tokens": 64}}}},
    )
    result = route_request(CHAT, pareto)

    assert result["config"] == {**DEFAULT_CONFIGS["chat_fast_tools"], "max_tokens": 64}
    assert result["config_source"] == "pareto.json:branches.chat_fast_tools"
    assert result["candidate"] == "cand_9"
    assert result["fallback_reason"] is None
    # A branch without an entry still falls back, and says so.
    assert route_request(CODING, pareto)["config_source"] == "default"


def test_candidate_reference_loads_the_candidate_config(tmp_path: Path) -> None:
    config = {"backend": "polystrata", "max_tokens": 128, "pager_budget_tokens": 16384,
              "routing": "psr", "swarm_slots": 4}
    candidate_dir = tmp_path / "candidates" / "cand_0010"
    candidate_dir.mkdir(parents=True)
    (candidate_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    for entry in ({"candidate": "cand_0010"}, "cand_0010"):
        pareto = write_pareto(tmp_path, {"branches": {"research_1m_retrieval": entry}})
        result = route_request(RESEARCH, pareto)
        assert result["config"] == {**DEFAULT_CONFIGS["research_1m_retrieval"], **config}
        assert result["candidate"] == "cand_0010"
        assert result["config_source"] == (
            "candidates/cand_0010/config.json via pareto.json:branches.research_1m_retrieval"
        )


def test_candidate_name_cannot_leave_the_candidates_directory(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"backend": "stolen"}), encoding="utf-8")
    pareto = write_pareto(tmp_path, {"branches": {"chat_fast_tools": {"candidate": ".."}}})

    result = route_request(CHAT, pareto)

    assert result["config"] == DEFAULT_CONFIGS["chat_fast_tools"]
    assert result["config_source"] == "default"


@pytest.mark.parametrize(
    "data",
    [
        [],
        "text",
        {"branches": []},
        {"branches": {"chat_fast_tools": 7}},
        {"branches": {"chat_fast_tools": {"config": "fast"}}},
        {"branches": {"chat_fast_tools": {"candidate": "missing_candidate"}}},
        {"branches": {"chat_fast_tools": {"candidate": ["a"], "config": None}}},
        {1: 2},
    ],
)
def test_schema_drift_never_raises(tmp_path: Path, data: object) -> None:
    result = route_request(CHAT, write_pareto(tmp_path, data))

    assert result["config"] == DEFAULT_CONFIGS["chat_fast_tools"]
    assert result["config_source"] == "default"
    assert result["fallback_reason"]


def test_missing_or_corrupt_pareto_file_falls_back(tmp_path: Path) -> None:
    missing = route_request(CHAT, tmp_path / "nope.json")
    assert missing["fallback_reason"] == "nope.json unreadable: FileNotFoundError"

    corrupt = tmp_path / "pareto.json"
    corrupt.write_text("{half", encoding="utf-8")
    assert route_request(CHAT, corrupt)["fallback_reason"] == "pareto.json unreadable: JSONDecodeError"


def test_defaults_are_returned_as_copies_and_unknown_branch_is_rejected(tmp_path: Path) -> None:
    first = branch_config("chat_fast_tools", tmp_path / "nope.json")
    first["config"]["max_tokens"] = -1

    assert branch_router.DEFAULT_CONFIGS["chat_fast_tools"]["max_tokens"] == 128
    with pytest.raises(ValueError, match="unknown branch"):
        branch_config("video_generation")
