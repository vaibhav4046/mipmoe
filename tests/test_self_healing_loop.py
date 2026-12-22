"""Unit tests for the self-healing feedback loop without a browser or model."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_eval_module():
    path = ROOT / "tests" / "self_healing_eval.py"
    spec = importlib.util.spec_from_file_location("mipmoe_self_healing_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_retry_loop_recovers_from_injected_failure(tmp_path):
    module = _load_eval_module()
    task = {"name": "apple_clone", "prompt": "build an apple clone"}
    llm_calls: list[list[dict]] = []
    verify_calls: list[int] = []

    def fake_llm(messages):
        llm_calls.append(messages)
        if len(llm_calls) == 1:
            return (
                "```html\n<!DOCTYPE html><html><body>broken</body></html>\n```",
                {"completion_tokens": 120},
            )
        return (
            "<!DOCTYPE html><html><body>fixed</body></html>",
            {"completion_tokens": 120},
        )

    def fake_verify(_task, _url, _screenshot):
        verify_calls.append(len(llm_calls))
        if len(verify_calls) == 1:
            return False, ["ConsoleError: boom"], ["sticky_nav_top<=5: FAIL — top=42"]
        return True, [], ["all: PASS"]

    result = module.run_single_task(
        task,
        tmp_path,
        9107,
        llm_fn=fake_llm,
        verify_fn=fake_verify,
        max_retries=3,
        system_prompt="test rules",
    )

    assert result["passed"] is True
    assert result["attempts"] == 2
    assert len(llm_calls) == 2
    feedback = llm_calls[1][-1]["content"]
    assert "ConsoleError: boom" in feedback
    assert "sticky_nav_top<=5: FAIL" in feedback
    assert (tmp_path / "apple_clone.html").exists()


def test_reskill_patch_is_deduplicated(monkeypatch, tmp_path):
    import scripts.reskill_loop as reskill

    skill = tmp_path / "SKILL.md"
    skill.write_text(
        "# Rules\n\n## Evolved Failure Patches\n- [v1] existing rule\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(reskill, "SKILL_FILE", skill)
    monkeypatch.setattr(reskill, "VERSIONS_DIR", tmp_path / ".versions")
    failure = {
        "task": "perplexity_clone",
        "last_errors": ["AnswerTimeout: no [1]"],
        "checks": ["citation_1: FAIL"],
    }

    assert reskill.append_patch(2, [failure]) == 1
    assert reskill.append_patch(2, [failure]) == 0
    text = skill.read_text(encoding="utf-8")
    assert text.count("no [1]") == 1
    assert "## Evolved Failure Patches" in text
