"""Baseline harness: swarm_slots=N must fan out N distinct prompt variants."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "meta_harness" / "candidates" / "cand_0000_baseline" / "harness.py"


def load_harness():
    spec = importlib.util.spec_from_file_location("mh_baseline_harness", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_answer(module, slots: int) -> list[dict]:
    harness = module.Harness({"swarm_slots": slots}, backend_url="http://127.0.0.1:1")
    sent: list[dict] = []

    def fake_post(prompt: str, variant: int) -> dict:
        sent.append({"variant": variant, "prompt": prompt + module.VARIANTS[variant]})
        return {"variant": variant, "text": f"v{variant}"}

    harness._post = fake_post  # no network: only the fan-out is under test
    harness.answer({"question": "What is the value?", "context": "value=7"})
    return sent


def test_variants_are_eight_distinct_non_copies():
    variants = load_harness().VARIANTS
    assert len(variants) == 8
    assert len(set(variants)) == 8
    assert variants[0] == ""  # slot 0 is the plain single-stream prompt


@pytest.mark.parametrize("slots", [1, 4, 8])
def test_swarm_slots_fan_out_that_many_distinct_prompts(slots):
    sent = run_answer(load_harness(), slots)
    assert len(sent) == slots
    assert sorted(item["variant"] for item in sent) == list(range(slots))
    assert len({item["prompt"] for item in sent}) == slots


def test_slots_beyond_variant_count_are_capped():
    sent = run_answer(load_harness(), 12)
    assert len(sent) == 8
