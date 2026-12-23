"""Routing, escalation on verifier failure, de-escalation, estimates, CLI."""
import argparse
import json

import pytest

from apex_harness.pool import TierController, Verdict, estimate, load_catalog, pick_model, register, route, run_with_escalation, verify_exit_code, verify_json
from apex_harness.pool.catalog import PROFILES, get_profile
from apex_harness.pool.router import speed_ranking


def _model(mid, active, variants, speed=None):
    return {"id": mid, "name": mid, "architecture": "sparse-moe", "active_params_b": active,
            "speed": speed or {"measured": False, "note": "no measured speed for this entry"},
            "variants": [{"name": n, "quant": n, "size_gib": s, "local": False, "fit": f or {}} for n, s, f in variants]}


SIMPLE = "fix the typo in README"
HARD = ("Investigate and figure out the best way to refactor the scheduler across src/a.py src/b.py src/c.py "
        "src/d.py src/e.py src/f.py src/g.py; maybe something like a rewrite? not sure, should I split it? what if it breaks? "
        "unclear whether etc. " * 40)


@pytest.fixture
def registry(tmp_path):
    fast = {"measured": True, "tok_s": 40.0, "source": "benchmarks/results/a.json", "note": "synthetic fixture"}
    slow = {"measured": True, "tok_s": 12.0, "source": "benchmarks/results/b.json", "note": "synthetic fixture"}
    data = {"models": [
        _model("light-fast", 3.0, [("Q2", 2.0, None)], fast),
        _model("light-slow", 3.0, [("Q2", 1.5, None)], slow),
        _model("light-unmeasured", 3.0, [("Q2", 1.0, None)]),
        _model("mid-a", 6.0, [("Q2", 3.0, None)]),
        _model("heavy-dense", 30.0, [("Q2", 3.5, None)]),
    ]}
    path = tmp_path / "models.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return load_catalog(path)


def test_simple_task_routes_light_and_prefers_measured_fastest(registry):
    plan = route(SIMPLE, registry, get_profile("gpu-6gb"))
    assert plan["task_route"]["route"] == "fast" and plan["tier"] == "light"
    assert plan["model"]["id"] == "light-fast"
    rank = plan["speed_ranking"]
    assert [r["id"] for r in rank["ranked"]] == ["light-fast", "light-slow"]
    assert rank["excluded_unmeasured"] == ["light-unmeasured"]  # null speed never enters a speed ranking
    assert "does not claim any local model replaces a frontier cloud model" in plan["disclaimer"]


def test_unmeasured_model_never_wins_on_speed_and_has_no_latency(registry):
    only_unmeasured = [m for m in registry if m.id == "light-unmeasured"]
    plan = route(SIMPLE, only_unmeasured, get_profile("gpu-6gb"))
    assert plan["model"]["id"] == "light-unmeasured" and plan["model"]["tok_s"] is None
    assert plan["estimate"]["latency_s"] is None and "not estimated" in plan["estimate"]["latency_basis"]
    assert speed_ranking(only_unmeasured, get_profile("gpu-6gb"), "light")["ranked"] == []


def test_estimate_is_labelled_and_uses_measured_speed_only(registry):
    fast = next(m for m in registry if m.id == "light-fast")
    est = estimate(fast, 400)
    assert est["label"] == "ESTIMATE" and est["latency_s"] == 10.0
    assert est["decode_gflop"] == 2 * 3.0 * 400  # 2 * active params (B) * tokens, in GFLOP
    assert "benchmarks/results/a.json" in est["latency_basis"]


def test_complex_task_routes_up_a_tier(registry):
    plan = route(HARD, registry, get_profile("gpu-6gb"))
    assert plan["tier"] in ("mid", "heavy") and plan["task_route"]["route"] != "fast"
    assert plan["task_route"]["requires_approval"] is False  # never hybrid/off-device


def test_missing_tier_falls_back_with_warning(registry):
    light_only = [m for m in registry if m.tier == "light"]
    plan = route(HARD, light_only, get_profile("gpu-6gb"))
    assert plan["tier"] == "light" and any("no model in tier" in w for w in plan["warnings"])


def test_ssd_paged_choice_is_warned(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"models": [_model("huge", 3.0, [("Q2", 30.0, None)])]}), encoding="utf-8")
    plan = route(SIMPLE, load_catalog(path), get_profile("gpu-6gb"))
    assert plan["model"]["fit_class"] == "ssd-paged"
    assert any("ssd-paged" in w and "no measured speed" in w for w in plan["warnings"])


def test_escalates_on_verifier_failure_until_pass(registry):
    seen = []

    def run(model_id, variant, task):
        seen.append(model_id)
        return "not json" if model_id.startswith("light") else '{"ok": true}'

    result = run_with_escalation(SIMPLE, registry, get_profile("gpu-6gb"), run, verify_json)
    assert result["ok"] is True
    assert [a["tier"] for a in result["attempts"]] == ["light", "mid"]
    assert result["attempts"][0]["ok"] is False and "invalid JSON" in result["attempts"][0]["reason"]
    assert seen == ["light-fast", "mid-a"]


def test_escalation_stops_at_heavy_and_reports_failure(registry):
    result = run_with_escalation(SIMPLE, registry, get_profile("gpu-6gb"), lambda *a: "bad", lambda out: verify_exit_code(1))
    assert result["ok"] is False
    assert [a["tier"] for a in result["attempts"]] == ["light", "mid", "heavy"]  # no cloud fallback after heavy
    assert "tests failed (exit 1)" in result["attempts"][-1]["reason"]


def test_escalation_skips_tiers_with_no_fitting_model(registry):
    no_mid = [m for m in registry if m.tier != "mid"]
    result = run_with_escalation(SIMPLE, no_mid, get_profile("gpu-6gb"), lambda *a: "x", lambda out: Verdict(False, "nope"))
    assert [a["tier"] for a in result["attempts"]] == ["light", "heavy"]


def test_controller_escalates_then_deescalates_to_save_compute(registry):
    ctl = TierController(deescalate_after=2)
    assert ctl.tier_for("light") == "light"
    ctl.record(False)
    assert ctl.tier_for("light") == "mid" and ctl.tier_for("heavy") == "heavy"
    plan = route(SIMPLE, registry, get_profile("gpu-6gb"), controller=ctl)
    assert plan["tier"] == "mid" and plan["base_tier"] == "light"
    ctl.record(True)
    assert ctl.tier_for("light") == "mid"  # one pass is not enough
    ctl.record(True)
    assert ctl.tier_for("light") == "light"  # two in a row: step back down
    ctl.record(False)
    ctl.record(False)
    ctl.record(False)
    assert ctl.tier_for("light") == "heavy"  # capped at the last tier


def test_pick_model_ignores_uncensored_by_default(tmp_path):
    data = {"models": [_model("base", 3.0, [("Q2", 2.0, None)])],
            "uncensored": {"entries": [{"id": "abl", "base_model_id": "base", "variants": [{"name": "Q2", "quant": "Q2", "size_gib": 1.0}]}]}}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    models = load_catalog(p, include_uncensored=True)
    assert pick_model(models, get_profile("gpu-6gb"), "light")[0].id == "base"  # smaller abliterated build is not auto-picked


def test_verify_helpers():
    assert verify_json('{"a": 1}').ok and not verify_json("{oops").ok
    assert verify_exit_code(0).ok and not verify_exit_code(2).ok


def _cli(argv):
    parser = argparse.ArgumentParser()
    register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return args.func(args)


def test_cli_list_fit_route(registry, tmp_path, capsys):
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"models": [_model("m1", 3.0, [("Q2", 2.0, None)])], "adapters": {"entries": []}}), encoding="utf-8")
    base = ["pool", "--registry", str(reg), "--json"]
    assert _cli([*base, "list"]) == 0
    assert json.loads(capsys.readouterr().out)["models"][0]["tok_s"] is None
    assert _cli([*base, "fit", "--profile", "gpu-4gb"]) == 0
    assert json.loads(capsys.readouterr().out)["models"][0]["fit_class"] == "full-gpu"
    assert _cli([*base, "route", "--task", SIMPLE, "--profile", "gpu-6gb"]) == 0
    assert json.loads(capsys.readouterr().out)["model"]["id"] == "m1"
    assert _cli(["pool", "--registry", str(tmp_path / "missing.json"), "list"]) == 2
    assert set(PROFILES) == {"cpu-8gb", "gpu-4gb", "gpu-6gb", "gpu-8-12gb"}
