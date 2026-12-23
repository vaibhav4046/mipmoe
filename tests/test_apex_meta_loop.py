"""Meta loop tests: pareto keep/rollback, flat stop, ledger artifact, no repeats."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex_harness import meta_loop  # noqa: E402
from apex_harness.meta_loop import BASE_CONFIG, MetaLoop  # noqa: E402

MUTATIONS = [
    {"moe_cache_mib": 256},
    {"kv_tier": True},
    {"routing": "psr"},
    {"swarm_slots": 8},
]


def metrics(tok_s=10.0, needle=True, pytest_ok=True, vram_mib=4000.0, ram_mib=9000.0):
    return {
        "tok_s": tok_s,
        "ttft_ms": 100.0,
        "cache_pct": 50.0,
        "vram_mib": vram_mib,
        "ram_mib": ram_mib,
        "temp_c": 60.0,
        "pytest_ok": pytest_ok,
        "needle": needle,
    }


def make_loop(tmp_path: Path, mutations=None) -> MetaLoop:
    return MetaLoop(
        base_config=dict(BASE_CONFIG),
        mutations=list(MUTATIONS if mutations is None else mutations),
        ledger_path=tmp_path / "ASTRA_BUILD_LEDGER.json",
        results_dir=tmp_path / "results",
    )


def scripted(*replies):
    """Fake verifier returning one scripted metrics dict per call."""
    calls = []

    def verifier(config):
        calls.append(dict(config))
        return replies[len(calls) - 1]

    verifier.calls = calls
    return verifier


def test_pareto_win_is_kept(tmp_path):
    verifier = scripted(metrics(tok_s=10.0), metrics(tok_s=11.5))

    summary = make_loop(tmp_path).run(verifier, rounds=2)

    assert [entry["decision"] for entry in summary["round_log"]] == ["kept", "kept"]
    assert summary["kept"] == 2
    assert summary["best_metrics"]["tok_s"] == 11.5
    assert summary["best_config"]["kv_tier"] is True
    assert summary["best_config"]["moe_cache_mib"] == 128


def test_regression_is_rolled_back(tmp_path):
    verifier = scripted(metrics(tok_s=12.0), metrics(tok_s=9.0))

    summary = make_loop(tmp_path).run(verifier, rounds=2)

    assert [entry["decision"] for entry in summary["round_log"]] == [
        "kept",
        "rolled_back",
    ]
    assert summary["best_metrics"]["tok_s"] == 12.0
    assert summary["best_config"]["moe_cache_mib"] == 256
    assert summary["best_config"]["kv_tier"] is False
    assert "<=" in summary["round_log"][1]["reason"]


def test_quality_and_resource_regressions_roll_back(tmp_path):
    verifier = scripted(
        metrics(tok_s=12.0),
        metrics(tok_s=13.0, needle=False),  # quality regression
        metrics(tok_s=14.0, vram_mib=4200.0),  # vram over the 2% tolerance
        metrics(tok_s=12.5, vram_mib=4050.0),  # inside the 2% tolerance
    )

    summary = make_loop(tmp_path).run(verifier, rounds=4)

    assert [entry["decision"] for entry in summary["round_log"]] == [
        "kept",
        "rolled_back",
        "rolled_back",
        "kept",
    ]
    assert summary["round_log"][1]["metrics"]["needle"] is False
    assert summary["round_log"][2]["reason"].startswith("vram_mib")
    assert summary["best_metrics"]["tok_s"] == 12.5


def test_loop_stops_after_three_flat_rounds(tmp_path):
    verifier = scripted(*([metrics(tok_s=10.0)] + [metrics(tok_s=9.0)] * 10))

    summary = make_loop(tmp_path).run(verifier, rounds=10, max_flat=3)

    assert summary["stop_reason"] == "max_flat"
    assert summary["flat_rounds"] == 3
    assert len(summary["round_log"]) == 4  # one win plus three flat rounds
    assert len(verifier.calls) == 4


def test_ledger_and_artifact_get_round_entries(tmp_path):
    ledger = tmp_path / "ASTRA_BUILD_LEDGER.json"
    ledger.write_text(
        json.dumps({"project": "X", "milestones": {"M1": {"status": "verified"}}}),
        encoding="utf-8",
    )
    loop = make_loop(tmp_path)

    loop.run(scripted(metrics(tok_s=10.0), metrics(tok_s=9.0)), rounds=2)

    data = json.loads(ledger.read_text(encoding="utf-8"))
    assert data["project"] == "X"
    assert data["milestones"]["M1"]["status"] == "verified"
    assert len(data["meta_loop_rounds"]) == 2
    assert [entry["round"] for entry in data["meta_loop_rounds"]] == [1, 2]

    artifact = tmp_path / "results" / "meta_loop_rounds.json"
    assert artifact.is_file()
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert len(payload["rounds"]) == 2
    assert payload["rounds"][0]["verifier"] == "injected"
    assert payload["best_metrics"]["tok_s"] == 10.0

    # a second run appends instead of replacing the ledger history
    loop.run(scripted(metrics(tok_s=8.0)), rounds=1)
    data = json.loads(ledger.read_text(encoding="utf-8"))
    assert len(data["meta_loop_rounds"]) == 3


def test_mutations_never_repeat_and_stay_in_config_space(tmp_path):
    backend_names = ["llama", "mantissa", "polystrata"]
    mutations = meta_loop.default_mutations(backend_names=backend_names)
    verifier = scripted(*[metrics(tok_s=10.0 + i) for i in range(len(mutations))])

    summary = make_loop(tmp_path, mutations=mutations).run(
        verifier, rounds=len(mutations), max_flat=len(mutations) + 1
    )

    proposed = [json.dumps(e["mutation"], sort_keys=True) for e in summary["round_log"]]
    assert len(proposed) == len(set(proposed)) == len(mutations)
    space = meta_loop.config_space(backend_names=backend_names)
    for entry in summary["round_log"]:
        assert len(entry["mutation"]) == 1
        for key, value in entry["config"].items():
            assert value in space[key]


def test_config_space_exhaustion_stops_the_loop(tmp_path):
    verifier = scripted(metrics(tok_s=10.0))

    summary = make_loop(tmp_path, mutations=[{"kv_tier": True}]).run(
        verifier, rounds=5
    )

    assert summary["stop_reason"] == "config_space_exhausted"
    assert len(verifier.calls) == 1


def test_synthetic_verifier_is_deterministic_and_labeled():
    config = dict(BASE_CONFIG, kv_tier=True)

    assert meta_loop.synthetic_verifier(config) == meta_loop.synthetic_verifier(config)
    assert meta_loop.synthetic_verifier.label == "synthetic"
    # the toy must not claim the real suite or a model ran
    toy = meta_loop.synthetic_verifier(config)
    assert toy["pytest_ok"] is None
    assert toy["needle"] is None


def test_cli_meta_dry_run(tmp_path, monkeypatch, capsys):
    from apex_harness import cli

    monkeypatch.setattr(meta_loop, "LEDGER_PATH", tmp_path / "ASTRA_BUILD_LEDGER.json")
    monkeypatch.setattr(meta_loop, "RESULTS_DIR", tmp_path / "results")

    rc = cli.main(["meta", "--rounds", "4", "--dry-run"])

    out = capsys.readouterr().out
    assert rc == 0
    assert "synthetic" in out
    assert "round 1:" in out
    assert (tmp_path / "results" / "meta_loop_rounds.json").is_file()
    data = json.loads((tmp_path / "ASTRA_BUILD_LEDGER.json").read_text(encoding="utf-8"))
    assert len(data["meta_loop_rounds"]) == 4
