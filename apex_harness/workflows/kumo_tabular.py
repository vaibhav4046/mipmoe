"""Kumo Tabular (`nvidia/Kumo-Tabular`) integration for CPU-only classification and recursive improvement loops.

Supports three backends with explicit honesty tagging (``backend_used``):
  - ``kumo_sdm_local``: local CPU PyTorch inference via ``structured-data-models`` (``sdm``)
  - ``kumo_sdm_client``: loopback ``sdm_client`` endpoint (refuses non-loopback unless opted in)
  - ``sklearn_fallback``: deterministic CPU ``RandomForestClassifier`` when ``sdm`` is absent

Strictly CPU-only by default (``device="cpu"``) so the 6 GB GPU stays dedicated to the LLM engine.
The recursive optimizer accepts only ``verified=True`` outcomes to prevent reward hacking.
"""
from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from apex_harness.browser.safety import is_loopback

TRACE_FEATURE_KEYS = (
    "length_tokens",
    "file_count",
    "think_budget",
    "draft_n_max",
    "stage",
    "language",
    "coding_score",
    "research_score",
    "lowest_group_confidence",
)


@dataclass(frozen=True)
class KumoTabularConfig:
    backend: str = "auto"
    task: str = "classification"
    size: str = "small"
    device: str = "cpu"
    num_estimators: int = 8
    server_url: str | None = None
    allow_gpu: bool = False
    allow_remote: bool = False

    def __post_init__(self) -> None:
        if self.device.lower() != "cpu" and not self.allow_gpu:
            raise PermissionError(
                f"refused device={self.device!r}: Kumo Tabular runs on CPU by default "
                "to protect 6 GB GPU VRAM (set allow_gpu=True to override)"
            )
        if self.server_url:
            host = (urlsplit(self.server_url).hostname or "").lower()
            if not host or (not is_loopback(host) and not self.allow_remote):
                raise PermissionError(
                    f"refused non-loopback Kumo endpoint {self.server_url!r} "
                    "(set allow_remote=True to override)"
                )


@dataclass(frozen=True)
class TabularPrediction:
    labels: list[Any]
    probabilities: list[dict[str, float]]
    backend_used: str
    context_rows: int
    query_rows: int


def _extract_matrix(
    context_df: pd.DataFrame,
    query_df: pd.DataFrame,
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    y = context_df[target_col].astype(str)
    x_ctx_raw = context_df.drop(columns=[target_col])
    x_qry_raw = query_df.drop(columns=[target_col], errors="ignore")
    cols = sorted(set(x_ctx_raw.columns) | set(x_qry_raw.columns))
    x_ctx_raw = x_ctx_raw.reindex(columns=cols)
    x_qry_raw = x_qry_raw.reindex(columns=cols)
    combined = pd.concat([x_ctx_raw, x_qry_raw], axis=0, ignore_index=True)
    for col in combined.columns:
        if pd.api.types.is_numeric_dtype(combined[col]):
            combined[col] = combined[col].fillna(0.0)
        else:
            combined[col] = combined[col].fillna("__missing__").astype(str)
    encoded = pd.get_dummies(combined, dummy_na=False)
    n_ctx = len(x_ctx_raw)
    return encoded.iloc[:n_ctx].astype(float), encoded.iloc[n_ctx:].astype(float), y


def _probs_from_array(arr: Any, classes: Sequence[str]) -> tuple[list[Any], list[dict[str, float]]]:
    mat = np.asarray(arr, dtype=float)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    labels: list[Any] = []
    probs: list[dict[str, float]] = []
    for row in mat:
        if len(classes) == len(row):
            dist = {str(cls): round(float(p), 6) for cls, p in zip(classes, row, strict=True)}
        else:
            dist = {str(i): round(float(p), 6) for i, p in enumerate(row)}
        best = max(dist.items(), key=lambda item: (item[1], item[0]))[0]
        labels.append(best)
        probs.append(dist)
    return labels, probs


class KumoTabularClassifier:
    """In-context tabular classifier supporting local Kumo Tabular (SDM), loopback client, or sklearn fallback."""

    def __init__(self, config: KumoTabularConfig | None = None) -> None:
        self.config = config or KumoTabularConfig()

    def detect_backend(self) -> str:
        if self.config.backend != "auto":
            return self.config.backend
        if importlib.util.find_spec("sdm") is not None:
            return "kumo_sdm_local"
        if self.config.server_url and importlib.util.find_spec("sdm_client") is not None:
            return "kumo_sdm_client"
        return "sklearn_fallback"

    def predict_in_context(
        self,
        context_rows: Sequence[dict],
        query_rows: Sequence[dict],
        target_col: str,
    ) -> TabularPrediction:
        if not context_rows:
            raise ValueError("context_rows must be non-empty")
        if not query_rows:
            raise ValueError("query_rows must be non-empty")
        context_df = pd.DataFrame(list(context_rows))
        if target_col not in context_df.columns:
            raise ValueError(f"target_col {target_col!r} not found in context_rows")
        query_df = pd.DataFrame(list(query_rows))
        backend = self.detect_backend()
        if backend == "kumo_sdm_local":
            return self._predict_sdm_local(context_df, query_df, target_col)
        if backend == "kumo_sdm_client":
            return self._predict_sdm_client(context_df, query_df, target_col)
        if backend == "sklearn_fallback":
            return self._predict_sklearn(context_df, query_df, target_col)
        raise ValueError(f"unknown backend: {backend!r}")

    def _predict_sdm_local(self, context_df: pd.DataFrame, query_df: pd.DataFrame, target_col: str) -> TabularPrediction:
        import sdm  # type: ignore[import-not-found]
        import torch

        device = torch.device(self.config.device)
        placeholder = context_df[target_col].iloc[0]
        qry = query_df.copy()
        if target_col not in qry.columns:
            qry[target_col] = placeholder
        combined = pd.concat([context_df, qry], axis=0, ignore_index=True)
        n_ctx = len(context_df)
        stypes = sdm.infer_stypes(combined, overrides={target_col: "categorical"})
        table = sdm.TableTensor.from_pandas(df=combined, stypes=stypes, device=device)
        model = sdm.models.KumoTabular(task=self.config.task, size=self.config.size, device=device)
        with torch.no_grad():
            raw_probs = model(
                x_context=table[:n_ctx].drop_columns(target_col),
                y_context=table[:n_ctx, target_col],
                x_query=table[n_ctx:].drop_columns(target_col),
                num_estimators=self.config.num_estimators,
            )
        if hasattr(raw_probs, "to_pandas"):
            pred_df = raw_probs.to_pandas()
            classes = [str(c) for c in pred_df.columns]
            arr = pred_df.to_numpy()
        else:
            arr = raw_probs.detach().cpu().numpy() if hasattr(raw_probs, "detach") else np.asarray(raw_probs)
            classes = sorted(context_df[target_col].astype(str).unique().tolist())
        labels, probs = _probs_from_array(arr, classes)
        return TabularPrediction(labels, probs, "kumo_sdm_local", n_ctx, len(query_df))

    def _predict_sdm_client(self, context_df: pd.DataFrame, query_df: pd.DataFrame, target_col: str) -> TabularPrediction:
        if not self.config.server_url:
            raise ValueError("server_url is required for kumo_sdm_client backend")
        from sdm_client import KumoTabular, Request, SDMClient  # type: ignore[import-not-found]

        req = Request(context=context_df, predict=query_df, target=target_col, task=self.config.task)
        client = SDMClient(url=self.config.server_url)
        pred_df = client.predict(req, model=KumoTabular()).to_pandas()
        if target_col in pred_df.columns:
            labels = pred_df[target_col].tolist()
            probs = [{str(lbl): 1.0} for lbl in labels]
        else:
            labels, probs = _probs_from_array(pred_df.to_numpy(), [str(c) for c in pred_df.columns])
        return TabularPrediction(labels, probs, "kumo_sdm_client", len(context_df), len(query_df))

    def _predict_sklearn(self, context_df: pd.DataFrame, query_df: pd.DataFrame, target_col: str) -> TabularPrediction:
        x_ctx, x_qry, y = _extract_matrix(context_df, query_df, target_col)
        classes = sorted(y.unique().tolist())
        if len(classes) == 1:
            only = classes[0]
            return TabularPrediction(
                [only] * len(query_df),
                [{only: 1.0} for _ in range(len(query_df))],
                "sklearn_fallback",
                len(context_df),
                len(query_df),
            )
        clf = RandomForestClassifier(n_estimators=64, random_state=0)
        clf.fit(x_ctx, y)
        raw_probs = clf.predict_proba(x_qry)
        labels, probs = _probs_from_array(raw_probs, [str(c) for c in clf.classes_])
        return TabularPrediction(labels, probs, "sklearn_fallback", len(context_df), len(query_df))


def _project_trace_row(row: dict, *, target_col: str | None = None) -> dict:
    out: dict[str, Any] = {}
    for key in TRACE_FEATURE_KEYS:
        if key in row:
            out[key] = row[key]
    if not out:
        out = {k: v for k, v in row.items() if k != target_col}
    if target_col is not None and target_col in row:
        out[target_col] = row[target_col]
    return out


def classify_training_traces(
    context_traces: Sequence[dict],
    new_traces: Sequence[dict],
    *,
    target_col: str = "outcome",
    classifier: KumoTabularClassifier | None = None,
) -> TabularPrediction:
    """Predict ``target_col`` (e.g., pass/fail or best stage) for training/routing trace rows."""
    clf = classifier or KumoTabularClassifier()
    ctx = [_project_trace_row(r, target_col=target_col) for r in context_traces]
    qry = [_project_trace_row(r) for r in new_traces]
    return clf.predict_in_context(ctx, qry, target_col=target_col)


@dataclass(frozen=True)
class EvalOutcome:
    candidate: dict
    passed: bool
    score: float
    verified: bool
    metrics: dict = field(default_factory=dict)


class RecursiveTabularOptimizer:
    """Verifier-gated self-recursive improvement loop powered by in-context tabular scoring."""

    def __init__(
        self,
        classifier: KumoTabularClassifier | None = None,
        *,
        ledger_path: str | Path | None = None,
        positive_label: str = "pass",
        exploration_rate: float = 0.2,
        seed: int = 0,
    ) -> None:
        self.classifier = classifier or KumoTabularClassifier()
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self.positive_label = positive_label
        self.exploration_rate = max(0.0, min(1.0, float(exploration_rate)))
        self.seed = seed
        self.history: list[dict] = []
        if self.ledger_path is not None and self.ledger_path.is_file():
            self._load_ledger()

    def _load_ledger(self) -> None:
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and rec.get("verified") is True and "candidate" in rec:
                self.history.append({
                    **rec["candidate"],
                    "target": self.positive_label if rec.get("passed") else "fail",
                    "_score": float(rec.get("score", 0.0)),
                })

    def record_outcome(self, outcome: EvalOutcome) -> bool:
        """Append outcome to labeled context ONLY if ``outcome.verified is True``."""
        if outcome.verified is not True:
            return False
        label = self.positive_label if outcome.passed else "fail"
        row = {**outcome.candidate, "target": label, "_score": float(outcome.score)}
        self.history.append(row)
        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "candidate": outcome.candidate,
                "passed": bool(outcome.passed),
                "score": float(outcome.score),
                "verified": True,
                "metrics": outcome.metrics,
            }
            with self.ledger_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return True

    def select_candidates(self, pool: Sequence[dict], top_k: int = 2) -> tuple[list[dict], list[float], str]:
        """Rank ``pool`` by P(positive_label), reserving 1 uncertainty slot when exploring."""
        if not pool or top_k <= 0:
            return [], [], "empty"
        classes = {r["target"] for r in self.history}
        if len(classes) < 2:
            chosen = list(pool[:top_k])
            return chosen, [0.5] * len(chosen), "cold_start"
        ctx = [{k: v for k, v in r.items() if k != "_score"} for r in self.history]
        pred = self.classifier.predict_in_context(ctx, pool, target_col="target")
        p_pos = [float(dist.get(self.positive_label, 0.0)) for dist in pred.probabilities]
        ranked_idx = sorted(range(len(pool)), key=lambda i: (-p_pos[i], i))
        chosen_idx: list[int] = []
        if top_k >= 2 and self.exploration_rate > 0.0 and len(pool) > 1:
            chosen_idx.append(ranked_idx[0])
            remaining = ranked_idx[1:]
            uncertain = min(remaining, key=lambda i: (abs(p_pos[i] - 0.5), i))
            chosen_idx.append(uncertain)
            for idx in ranked_idx[1:]:
                if len(chosen_idx) >= top_k:
                    break
                if idx not in chosen_idx:
                    chosen_idx.append(idx)
        else:
            chosen_idx = ranked_idx[:top_k]
        return [pool[i] for i in chosen_idx], [round(p_pos[i], 6) for i in chosen_idx], pred.backend_used

    def run_loop(
        self,
        propose_fn: Callable[[int, list[dict]], Sequence[dict]],
        evaluate_fn: Callable[[dict], EvalOutcome],
        *,
        rounds: int = 5,
        top_k: int = 2,
        flat_stop: int = 3,
    ) -> dict:
        """Run bounded recursive rounds: propose -> ICL score/select -> verify -> append history."""
        best: EvalOutcome | None = None
        flat_rounds = 0
        pass_rate_by_round: list[float] = []
        backends_used: list[str] = []
        rejected_unverified = 0

        for round_idx in range(1, max(1, rounds) + 1):
            pool = list(propose_fn(round_idx, list(self.history)))
            if not pool:
                break
            selected, _scores, backend = self.select_candidates(pool, top_k=top_k)
            if backend not in backends_used:
                backends_used.append(backend)
            improved = False
            passed_in_round = 0
            for candidate in selected:
                outcome = evaluate_fn(candidate)
                if not self.record_outcome(outcome):
                    rejected_unverified += 1
                    continue
                if outcome.passed:
                    passed_in_round += 1
                if best is None or outcome.score > best.score:
                    best = outcome
                    improved = True
            pass_rate_by_round.append(round(passed_in_round / max(1, len(selected)), 4))
            flat_rounds = 0 if improved else flat_rounds + 1
            if flat_rounds >= flat_stop:
                break

        return {
            "rounds_run": len(pass_rate_by_round),
            "history_size": len(self.history),
            "best_outcome": best,
            "pass_rate_by_round": pass_rate_by_round,
            "backends_used": backends_used,
            "rejected_unverified": rejected_unverified,
        }


def rank_meta_harness_proposals(
    candidates_dir: str | Path,
    proposals: Sequence[dict],
    *,
    classifier: KumoTabularClassifier | None = None,
) -> list[dict]:
    """Read-only ranking of Meta-Harness config proposals from prior ``config.json`` + ``metrics.json``."""
    base = Path(candidates_dir)
    if not proposals:
        return []
    context_rows: list[dict] = []
    if base.is_dir():
        for entry in sorted(base.iterdir()):
            cfg_path = entry / "config.json"
            met_path = entry / "metrics.json"
            if not (entry.is_dir() and cfg_path.is_file() and met_path.is_file()):
                continue
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                met = json.loads(met_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(cfg, dict) and isinstance(met, dict) and "gate_pass" in met:
                context_rows.append({**cfg, "gate_pass": "pass" if bool(met["gate_pass"]) else "fail"})

    classes = {r["gate_pass"] for r in context_rows}
    if len(classes) < 2:
        return [{**dict(p), "predicted_pass_prob": 0.5, "backend_used": "cold_start"} for p in proposals]

    clf = classifier or KumoTabularClassifier()
    pred = clf.predict_in_context(context_rows, proposals, target_col="gate_pass")
    annotated = [
        {**dict(prop), "predicted_pass_prob": round(float(dist.get("pass", 0.0)), 6), "backend_used": pred.backend_used}
        for prop, dist in zip(proposals, pred.probabilities, strict=True)
    ]
    annotated.sort(key=lambda item: -item["predicted_pass_prob"])
    return annotated
