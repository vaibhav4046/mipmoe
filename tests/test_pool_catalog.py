"""Tier classification and device fit from a fixture registry (no real models, no GPU)."""
import json

import pytest

from apex_harness.pool import PROFILES, load_catalog, what_runs
from apex_harness.pool.catalog import MID_MAX_ACTIVE_B, fit_class, fit_variant, get_profile, list_adapters


def _model(mid, active, variants, speed=None, **extra):
    return {"id": mid, "name": mid, "architecture": "sparse-moe", "active_params_b": active, "context_length": 32768,
            "speed": speed or {"measured": False, "note": "no measured speed for this entry"},
            "variants": [{"name": n, "quant": n, "size_gib": s, "local": False, "fit": f or {}} for n, s, f in variants], **extra}


@pytest.fixture
def registry(tmp_path):
    data = {"schema_version": 1, "models": [
        _model("tiny", 1.5, [("Q4", 1.0, None)], {"measured": True, "tok_s": 42.5, "source": "benchmarks/results/x.json", "note": "n"}),
        _model("small-moe", 3.0, [("Q2", 9.0, None), ("Q3", 14.0, None)]),
        _model("midsize", 6.0, [("Q2", 5.0, {"6gb": {"class": "gpu+ram", "basis": "benchmark", "artifact": "benchmarks/results/y.json"}})]),
        _model("dense", 30.0, [("Q2", 10.0, None)]),
        _model("mystery", None, [("Q2", 3.0, None)]),
        _model("lying", 3.0, [("Q2", 3.0, None)], {"measured": True, "tok_s": None, "note": "claims measured but no number"}),
    ], "uncensored": {"entries": [{"id": "tiny-abl", "base_model_id": "tiny", "variants": [{"name": "Q4", "quant": "Q4", "size_bytes": 2**30}]}]},
        "adapters": {"entries": [{"id": "lora1", "kind": "lora-gguf", "compatible_with_local_base": False}]}}
    path = tmp_path / "models.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_tiers_come_from_active_params_only(registry):
    tiers = {m.id: m.tier for m in load_catalog(registry)}
    assert tiers == {"tiny": "light", "small-moe": "light", "midsize": "mid", "dense": "heavy", "mystery": None, "lying": "light"}
    assert MID_MAX_ACTIVE_B == 8.0


def test_unmeasured_speed_is_null_never_invented(registry):
    by_id = {m.id: m for m in load_catalog(registry)}
    assert by_id["tiny"].tok_s == 42.5 and by_id["tiny"].speed_source == "benchmarks/results/x.json"
    for mid in ("small-moe", "midsize", "dense", "mystery", "lying"):
        assert by_id[mid].tok_s is None and not by_id[mid].speed_measured
    assert by_id["lying"].speed_source is None  # measured:true without a number is not a measurement


def test_uncensored_hidden_unless_requested_and_inherit_no_speed(registry):
    assert "tiny-abl" not in {m.id for m in load_catalog(registry)}
    abl = {m.id: m for m in load_catalog(registry, include_uncensored=True)}["tiny-abl"]
    assert abl.kind == "uncensored" and abl.tier == "light" and abl.tok_s is None
    assert list_adapters(registry) == [{"id": "lora1", "kind": "lora-gguf", "compatible_with_local_base": False}]


@pytest.mark.parametrize("size,profile,expected", [
    (1.0, "gpu-4gb", "full-gpu"), (3.5, "gpu-4gb", "gpu+ram"),  # 3.5*1.15 > 4
    (5.2, "gpu-6gb", "full-gpu"), (5.3, "gpu-6gb", "gpu+ram"), (17.9, "gpu-6gb", "gpu+ram"), (18.1, "gpu-6gb", "ssd-paged"),
    (6.9, "gpu-8-12gb", "full-gpu"), (7.0, "gpu-8-12gb", "gpu+ram"),
    (3.9, "cpu-8gb", "gpu+ram"), (4.1, "cpu-8gb", "ssd-paged"),  # 8 GiB RAM minus 4 GiB OS reserve, no VRAM
])
def test_fit_class_per_profile(size, profile, expected):
    assert fit_class(size, PROFILES[profile]) == expected


def test_fit_picks_best_class_then_benchmark_then_size(registry):
    by_id = {m.id: m for m in load_catalog(registry)}
    assert fit_variant(by_id["small-moe"], get_profile("gpu-6gb")).variant == "Q3"  # both gpu+ram: larger wins
    f = fit_variant(by_id["small-moe"], get_profile("cpu-8gb"))
    assert (f.variant, f.fit_class) == ("Q2", "ssd-paged")  # paged: smaller wins
    bench = fit_variant(by_id["midsize"], get_profile("gpu-6gb"))
    assert bench.basis == "benchmark" and bench.artifact == "benchmarks/results/y.json"
    assert fit_variant(by_id["midsize"], get_profile("gpu-4gb")).basis == "estimate"  # benchmark was for 6gb only


def test_what_runs_report_is_labelled_estimate_and_carries_disclaimer(registry):
    report = what_runs(load_catalog(registry), get_profile("gpu-4gb"))
    assert report["label"].startswith("ESTIMATE")
    assert "does not claim any local model replaces a frontier cloud model" in report["disclaimer"]
    rows = {r["id"]: r for r in report["models"]}
    assert rows["tiny"]["fit_class"] == "full-gpu" and rows["tiny"]["tok_s"] == 42.5
    assert rows["dense"]["tok_s"] is None


def test_unknown_profile_rejected():
    with pytest.raises(ValueError, match="unknown profile"):
        get_profile("tpu-pod")


def test_real_registry_loads_and_matches_recorded_measurement():
    models = {m.id: m for m in load_catalog()}
    assert models["qwen4-35b-a3b"].tier == "light"
    measured = [m.id for m in models.values() if m.speed_measured]
    assert measured == ["qwen4-35b-a3b"] or "qwen4-35b-a3b" in measured
    assert fit_variant(models["qwen4-35b-a3b"], get_profile("gpu-6gb")).basis == "benchmark"
