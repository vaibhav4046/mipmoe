"""When is a speed comparison real? The gates of benchmarks/verify_result.py, on made-up runs."""
from __future__ import annotations

from benchmarks import verify_result as verify


def run(speed: float, ram: float = 2.0, growth: float = 3900.0, **more) -> dict:
    row = {"label": "x", "model": "m.gguf", "ctx": 32768, "ubatch": 256, "max_tokens": 128, "flags": ["-t", "6"], "decode_tok_s_median": speed,
           "pagefile_delta_mib": 100.0, "telemetry": {"min_ram_avail_gb": ram, "shared_gpu_memory_growth_mb": growth, "peak_dedicated_vram_mib": 5797.0}}
    return {**row, **more}


def test_three_clean_runs_each_pass_and_report_the_middle() -> None:
    verdict = verify.compare([run(47), run(49), run(48)], [run(57), run(58), run(56)])
    assert verdict["status"] == "VERIFIED" and verdict["a"]["median"] == 48 and verdict["b"]["median"] == 57


def test_a_run_with_no_free_memory_does_not_count() -> None:
    verdict = verify.compare([run(47), run(49), run(60, ram=0.01)], [run(57), run(58), run(56)])
    assert verdict["status"] == "INVALID" and "fewer than 3" in verdict["why"] and verdict["a"]["discarded"] == 1


def test_different_settings_are_not_a_comparison() -> None:
    verdict = verify.compare([run(47)] * 3, [run(57, ctx=4096)] * 3)
    assert verdict["status"] == "INVALID" and "ctx" in verdict["why"]


def test_more_shared_memory_than_the_other_arm_fails() -> None:
    verdict = verify.compare([run(47)] * 3, [run(57, growth=4600.0)] * 3)
    assert verdict["status"] == "INVALID" and "shared" in verdict["why"]


def test_a_worse_score_on_a_fixed_text_fails() -> None:
    assert verify.compare([run(47)] * 3, [run(57)] * 3, perplexity=(13.417, 13.444))["status"] == "VERIFIED"
    bad = verify.compare([run(47)] * 3, [run(57)] * 3, perplexity=(13.417, 13.6))
    assert bad["status"] == "INVALID" and "perplexity" in bad["why"]
