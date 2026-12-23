"""Unit and safety trap tests for Kumo Tabular integration and self-recursive loop."""
import json
import sys
import types

import numpy as np
import pytest

from apex_harness.workflows.kumo_tabular import (
    EvalOutcome,
    KumoTabularClassifier,
    KumoTabularConfig,
    RecursiveTabularOptimizer,
    classify_training_traces,
    rank_meta_harness_proposals,
)


def test_gpu_and_remote_endpoint_safety_traps():
    with pytest.raises(PermissionError, match="CPU by default"):
        KumoTabularConfig(device="cuda")
    with pytest.raises(PermissionError, match="non-loopback"):
        KumoTabularConfig(server_url="https://remote.example.com/v1")

    # Explicit opt-in / loopback allowed
    assert KumoTabularConfig(device="cuda", allow_gpu=True).device == "cuda"
    assert KumoTabularConfig(server_url="http://127.0.0.1:8000").server_url == "http://127.0.0.1:8000"


def test_local_sdm_cpu_adapter_monkeypatched(monkeypatch):
    pytest.importorskip("torch")        # optional: the local model path needs it
    seen: dict = {}

    class FakeTable:
        def __init__(self, df):
            self.df = df

        def __getitem__(self, item):
            if isinstance(item, tuple):
                return self.df.iloc[item[0]][item[1]]
            return FakeTable(self.df.iloc[item])

        def drop_columns(self, col):
            return self.df.drop(columns=[col], errors="ignore")

    class FakeModel:
        def __init__(self, task, size, device):
            seen["task"] = task
            seen["size"] = size
            seen["device_type"] = device.type

        def __call__(self, x_context, y_context, x_query, num_estimators):
            seen["num_estimators"] = num_estimators
            seen["query_len"] = len(x_query)
            return np.array([[0.15, 0.85], [0.9, 0.1]])

    fake_sdm = types.SimpleNamespace(
        infer_stypes=lambda df, overrides=None: {"target": "categorical"},
        TableTensor=types.SimpleNamespace(from_pandas=lambda df, stypes, device: (seen.setdefault("tensor_dev", device.type), FakeTable(df))[1]),
        models=types.SimpleNamespace(KumoTabular=FakeModel),
    )
    monkeypatch.setitem(sys.modules, "sdm", fake_sdm)

    clf = KumoTabularClassifier(KumoTabularConfig(backend="kumo_sdm_local", device="cpu", num_estimators=4))
    ctx = [{"x": 1.0, "stage": "fast", "outcome": "fail"}, {"x": 5.0, "stage": "careful", "outcome": "pass"}]
    qry = [{"x": 6.0, "stage": "careful"}, {"x": 0.5, "stage": "fast"}]
    pred = clf.predict_in_context(ctx, qry, target_col="outcome")

    assert pred.backend_used == "kumo_sdm_local"
    assert seen["device_type"] == "cpu" and seen["tensor_dev"] == "cpu"
    assert seen["num_estimators"] == 4 and seen["query_len"] == 2
    assert pred.labels == ["pass", "fail"]
    assert pred.probabilities[0]["pass"] == pytest.approx(0.85)


def test_sklearn_fallback_classifies_mixed_training_traces():
    ctx = []
    for i in range(40):
        high = i % 2 == 0
        ctx.append({
            "stage": "cascade3_30b" if high else "lfm3_1.7b",
            "think_budget": 4096 if high else 512,
            "length_tokens": 1200 + i * 5 if high else 9500 + i * 5,
            "file_count": 2 if high else 10,
            "outcome": "pass" if high else "fail",
        })
    qry = [
        {"stage": "cascade3_30b", "think_budget": 4096, "length_tokens": 1400, "file_count": 2},
        {"stage": "lfm3_1.7b", "think_budget": 512, "length_tokens": 9800, "file_count": 12},
        {"stage": "cascade3_30b", "think_budget": 4096, "length_tokens": 1600, "file_count": 1},
        {"stage": "lfm3_1.7b", "think_budget": 512, "length_tokens": 9200, "file_count": 9},
    ]
    clf = KumoTabularClassifier(KumoTabularConfig(backend="sklearn_fallback"))
    pred = classify_training_traces(ctx, qry, target_col="outcome", classifier=clf)
    assert pred.backend_used == "sklearn_fallback"
    assert pred.labels == ["pass", "fail", "pass", "fail"]


def test_recursive_optimizer_anti_poisoning_and_improvement(tmp_path):
    ledger = tmp_path / "recursive.jsonl"
    clf = KumoTabularClassifier(KumoTabularConfig(backend="sklearn_fallback"))
    opt = RecursiveTabularOptimizer(clf, ledger_path=ledger, exploration_rate=0.2)

    # Anti-poisoning trap: unverified outcome MUST be rejected
    accepted = opt.record_outcome(EvalOutcome(
        candidate={"think_budget": 128, "draft_n_max": 32, "stage": "lfm3_1.7b"},
        passed=True, score=999.0, verified=False,
    ))
    assert accepted is False
    assert opt.history == [] and not ledger.exists()

    def is_good(c: dict) -> bool:
        return c["think_budget"] >= 4096 and c["draft_n_max"] == 192 and c["stage"] == "cascade3_30b"

    # Seed verified context across both classes
    seed_pool = [
        {"think_budget": 512, "draft_n_max": 32, "stage": "lfm3_1.7b"},
        {"think_budget": 1024, "draft_n_max": 64, "stage": "neohorse_4b"},
        {"think_budget": 4096, "draft_n_max": 192, "stage": "cascade3_30b"},
        {"think_budget": 8192, "draft_n_max": 192, "stage": "cascade3_30b"},
        {"think_budget": 512, "draft_n_max": 192, "stage": "neohorse_4b"},
        {"think_budget": 4096, "draft_n_max": 64, "stage": "cascade3_30b"},
    ]
    for s in seed_pool:
        ok = is_good(s)
        assert opt.record_outcome(EvalOutcome(candidate=s, passed=ok, score=1.0 if ok else 0.0, verified=True))

    def propose(round_idx: int, history: list[dict]) -> list[dict]:
        return [
            {"think_budget": 512, "draft_n_max": 32, "stage": "lfm3_1.7b"},
            {"think_budget": 2048, "draft_n_max": 64, "stage": "neohorse_4b"},
            {"think_budget": 4096, "draft_n_max": 192, "stage": "cascade3_30b"},
            {"think_budget": 8192, "draft_n_max": 192, "stage": "cascade3_30b"},
        ]

    def evaluate(c: dict) -> EvalOutcome:
        ok = is_good(c)
        return EvalOutcome(candidate=c, passed=ok, score=(1.0 + c["think_budget"] / 10000.0) if ok else 0.1, verified=True)

    summary = opt.run_loop(propose, evaluate, rounds=5, top_k=2, flat_stop=3)
    assert summary["best_outcome"] is not None and summary["best_outcome"].passed is True
    assert summary["best_outcome"].score > 1.5
    assert summary["history_size"] > len(seed_pool)
    assert "sklearn_fallback" in summary["backends_used"]
    assert summary["rejected_unverified"] == 0
    lines = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert all(line["verified"] is True for line in lines)


def test_rank_meta_harness_proposals_read_only(tmp_path):
    cdir = tmp_path / "candidates"
    for i in range(6):
        good = i % 2 == 0
        folder = cdir / f"cand_{i:04d}"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({
            "pager_budget_tokens": 16384 if good else 1024,
            "routing": "psr" if good else "none",
            "swarm_slots": 2 if good else 8,
        }), encoding="utf-8")
        (folder / "metrics.json").write_text(json.dumps({"gate_pass": good}), encoding="utf-8")

    proposals = [
        {"pager_budget_tokens": 1024, "routing": "none", "swarm_slots": 8},
        {"pager_budget_tokens": 16384, "routing": "psr", "swarm_slots": 2},
    ]
    clf = KumoTabularClassifier(KumoTabularConfig(backend="sklearn_fallback"))
    ranked = rank_meta_harness_proposals(cdir, proposals, classifier=clf)
    assert len(ranked) == 2
    assert ranked[0]["routing"] == "psr"
    assert ranked[0]["predicted_pass_prob"] > ranked[1]["predicted_pass_prob"]
    assert ranked[0]["backend_used"] == "sklearn_fallback"
