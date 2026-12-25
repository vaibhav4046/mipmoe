"""registry/models.json: schema the readers rely on, plus the honesty rules."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = json.loads((ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
MODELS = {entry["id"]: entry for entry in REGISTRY["models"]}
VARIANTS = [
    pytest.param(entry, variant, id=f"{entry['id']}:{variant['name']}")
    for entry in REGISTRY["models"]
    for variant in entry["variants"]
]
GIB = 1024**3
VRAM_KEYS = {"4gb": 4, "6gb": 6, "8gb": 8}


def _rule_class(size_bytes: int, vram_gib: int) -> str:
    rule = REGISTRY["fit_rule"]
    gib = size_bytes / GIB
    if gib * rule["headroom"] <= vram_gib:
        return "full-gpu"
    if gib <= vram_gib + rule["ram_for_weights_gib"]:
        return "gpu+ram"
    return "ssd-paged"


def test_schema_the_existing_readers_depend_on() -> None:
    assert REGISTRY["schema_version"] == 1
    assert len(MODELS) == len(REGISTRY["models"])
    assert REGISTRY["models"][0]["id"] == "qwen4-35b-a3b"
    for entry in REGISTRY["models"]:
        for key in ("id", "name", "repo", "variants", "speed", "architecture", "active_params_b"):
            assert key in entry, (entry.get("id"), key)
        assert isinstance(entry["variants"], list)
        assert isinstance(entry["speed"]["measured"], bool)
        assert len({variant["name"] for variant in entry["variants"]}) == len(entry["variants"])


def test_target_model_list_is_present() -> None:
    assert set(MODELS) == {
        "qwen4-35b-a3b", "cascade3-30b-a3b", "inkling-2-mini", "qwen3.6-35b-a3b", "ornith-1.5-35b-a3b",
        "qwen3.5-35b-a3b", "qwen3-coder-30b-a3b", "gemma4-26b-a4b", "muse-glimmer-1.5-30b", "neohorse-1-4b",
    }
    assert [v["name"] for v in MODELS["qwen4-35b-a3b"]["variants"]] == ["UD-IQ2_XXS", "IQ1_M", "Q3_K_XL"]
    assert [v["name"] for v in MODELS["inkling-2-mini"]["variants"]] == ["UD-Q2_K_XL"]
    for entry in MODELS.values():
        assert entry["variants"], f"{entry['id']} has no pullable variant"


@pytest.mark.parametrize(("entry", "variant"), VARIANTS)
def test_every_variant_is_verified_with_source_date_and_exact_files(entry: dict, variant: dict) -> None:
    verified = variant["verified"]
    assert verified["status"] == "verified"
    assert verified["source"] == f"https://huggingface.co/{entry['repo']}/tree/main"
    assert date.fromisoformat(verified["checked"]) <= date.today()
    files = variant["files"]
    assert files and variant["file"] == files[0]["path"]
    assert all(item["path"].endswith(".gguf") and "*" not in item["path"] for item in files)
    assert all(isinstance(item["size_bytes"], int) and item["size_bytes"] > 0 for item in files)
    assert variant["size_bytes"] == sum(item["size_bytes"] for item in files)
    assert variant["size_gib"] == round(variant["size_bytes"] / GIB, 2)
    assert variant["quant"] in variant["file"]


@pytest.mark.parametrize(("entry", "variant"), VARIANTS)
def test_fit_hints_follow_the_stated_rule_and_are_labelled(entry: dict, variant: dict) -> None:
    assert set(variant["fit"]) == set(VRAM_KEYS)
    for key, vram in VRAM_KEYS.items():
        hint = variant["fit"][key]
        assert hint["class"] == _rule_class(variant["size_bytes"], vram)
        assert hint["class"] in REGISTRY["fit_rule"]["classes"]
        assert hint["basis"] in ("estimate", "benchmark")
        if hint["basis"] == "benchmark":
            artifact = ROOT / hint["artifact"]
            assert hint["artifact"].startswith("benchmarks/results/") and artifact.is_file()
            recorded = json.loads(artifact.read_text(encoding="utf-8"))
            assert recorded["memory"]["vram_total_mib"] == vram * 1024
        else:
            assert "artifact" not in hint
    assert "tok_s" not in json.dumps(variant), "no speed number on a variant without an artifact"


def test_only_one_fit_hint_is_benchmark_backed() -> None:
    backed = [
        (entry["id"], variant["name"], key)
        for entry in REGISTRY["models"]
        for variant in entry["variants"]
        for key, hint in variant["fit"].items()
        if hint["basis"] == "benchmark"
    ]
    assert backed == [("qwen4-35b-a3b", "UD-IQ2_XXS", "6gb")]


def _numbers(node) -> set[float]:
    if isinstance(node, dict):
        node = list(node.values())
    if isinstance(node, list):
        return set().union(*map(_numbers, node)) if node else set()
    return {round(node, 1)} if isinstance(node, (int, float)) and not isinstance(node, bool) else set()


def test_speed_numbers_exist_only_with_a_matching_artifact() -> None:
    for entry in REGISTRY["models"]:
        speed = entry["speed"]
        if not speed["measured"]:
            assert "tok_s" not in speed and entry.get("fit_6gb_speed") is None
            continue
        artifact = ROOT / speed["source"]
        assert speed["source"].startswith("benchmarks/results/") and artifact.is_file()
        assert speed["tok_s"] in _numbers(json.loads(artifact.read_text(encoding="utf-8")))
        assert entry["fit_6gb_speed"] == {"tok_s": speed["tok_s"], "source": speed["source"]}
    assert [entry["id"] for entry in REGISTRY["models"] if entry["speed"]["measured"]] == ["qwen4-35b-a3b", "cascade3-30b-a3b", "neohorse-1-4b"]


def test_muse_glimmer_is_flagged_dense_and_not_recommended_for_6gb() -> None:
    muse = MODELS["muse-glimmer-1.5-30b"]
    assert muse["dense"] is True and muse["architecture"] == "dense-30b"
    assert muse["recommended_for_6gb"] is False
    assert "slow on 4-6 GB VRAM" in muse["dense_note"] and "estimate" in muse["dense_note"]
    assert not any(entry.get("dense") for entry in REGISTRY["models"] if entry is not muse)


def test_unfindable_variants_are_marked_unverified_not_invented() -> None:
    unverified = {
        (entry["id"], item["name"]): item
        for entry in REGISTRY["models"]
        for item in entry.get("unverified_variants", [])
    }
    assert set(unverified) == {("ornith-1.5-35b-a3b", "Strata-4GiB"), ("inkling-2-mini", "Pithos-4GB")}
    for item in unverified.values():
        assert item["verified"]["status"] == "unverified" and item["verified"]["source"] is None
        assert item["verified"]["note"]
        assert not {"file", "files", "size_bytes", "fit"} & set(item)


def test_local_weights_match_the_recorded_sizes() -> None:
    files = REGISTRY["models"][0]["variants"][0]["files"]
    folder = ROOT / "tools" / "models"
    paths = [folder / Path(item["path"]).name for item in files]
    if not all(path.is_file() for path in paths):
        pytest.skip("local weights are not on this machine")
    for path, item in zip(paths, files):
        assert path.stat().st_size == item["size_bytes"]


def test_the_small_model_is_pinned_to_one_revision_with_checked_files() -> None:
    entry = MODELS["neohorse-1-4b"]
    files = entry["variants"][0]["files"]
    assert len(entry["revision"]) == 40 and len(files) == 2 and entry["light"] is True
    assert all(len(item["sha256"]) == 64 for item in files)
