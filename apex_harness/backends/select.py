"""Choose the fastest verified backend for a context from the measured shootout."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SHOOTOUT = ROOT / "benchmarks" / "results" / "backend_shootout.json"

# selected_by values: which n_ctx rule picked the row
EXACT = "exact"            # a row measured at the requested ctx
LARGEST_LE = "largest_le"  # the largest measured ctx at or below the request
SMALLEST = "smallest"      # nothing at or below it: the smallest measured ctx


def load_shootout(shootout_path: Path | None = None) -> dict:
    path = Path(shootout_path) if shootout_path is not None else DEFAULT_SHOOTOUT
    return json.loads(path.read_text(encoding="utf-8"))


def _is_number(value: object) -> bool:
    # JSON true is a bool, and bool is an int in Python: it is not a measurement
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def shootout_rows(shootout_path: Path | None = None) -> list[dict]:
    """Every list-valued key flattened into rows tagged with their source key."""
    rows: list[dict] = []
    for key, value in load_shootout(shootout_path).items():
        if not isinstance(value, list):
            continue
        for item in value:
            if isinstance(item, dict):
                rows.append({**item, "source": key})
    return rows


def eligible_rows(shootout_path: Path | None = None) -> list[dict]:
    """Supported rows with a measured tok/s and a passing needle."""
    return [
        row for row in shootout_rows(shootout_path)
        if row.get("supported") is True
        and _is_number(row.get("n_ctx"))
        and _is_number(row.get("server_tok_s"))
        and row.get("needle_recall") == "PASS"
    ]


def select_backend(ctx: int, shootout_path: Path | None = None) -> dict:
    """The fastest verified row for ctx, plus selected_by and measured_n_ctx."""
    rows = eligible_rows(shootout_path)
    if not rows:
        raise LookupError(
            f"no supported rows with a needle PASS in {shootout_path or DEFAULT_SHOOTOUT}")
    contexts = sorted({row["n_ctx"] for row in rows})
    if ctx in contexts:
        n_ctx, selected_by = ctx, EXACT
    else:
        below = [value for value in contexts if value <= ctx]
        if below:
            n_ctx, selected_by = below[-1], LARGEST_LE
        else:
            n_ctx, selected_by = contexts[0], SMALLEST
    best = max(
        (row for row in rows if row["n_ctx"] == n_ctx),
        key=lambda row: row["server_tok_s"],
    )
    return {**best, "selected_by": selected_by, "measured_n_ctx": n_ctx}


def recorded_engine_args(
    backend: str, n_ctx: int, shootout_path: Path | None = None
) -> dict | None:
    """The nearest row of this backend that recorded working engine args."""
    rows = [
        row for row in shootout_rows(shootout_path)
        if row.get("backend") == backend
        and row.get("engine_args")
        and _is_number(row.get("n_ctx"))
    ]
    if not rows:
        return None
    return min(rows, key=lambda row: (
        abs(row["n_ctx"] - n_ctx),
        -(row["server_tok_s"] if _is_number(row.get("server_tok_s")) else 0),
    ))


# measurement fields that are safe to hand on: no recorded command line or host path
MEASURED_FIELDS = ("backend", "n_ctx", "server_tok_s", "needle_recall", "source")


def _row_for(rows: list[dict], ctx: int) -> tuple[dict, str]:
    """The fastest row at the measured context nearest the request (same rule as select_backend)."""
    contexts = sorted({row["n_ctx"] for row in rows})
    if ctx in contexts:
        n_ctx, selected_by = ctx, EXACT
    else:
        below = [value for value in contexts if value <= ctx]
        n_ctx, selected_by = (below[-1], LARGEST_LE) if below else (contexts[0], SMALLEST)
    best = max((row for row in rows if row["n_ctx"] == n_ctx), key=lambda row: row["server_tok_s"])
    return best, selected_by


def auto_backend(ctx: int, shootout_path: Path | None = None, backends: list | None = None) -> dict:
    """Pick among the engines detected here whose HTTP launch command is real.

    A candidate with a verified measurement on this host wins (the fastest at the
    nearest measured context); with none measured, the first candidate in preference
    order. The shootout is read for its numbers only: its recorded command lines hold
    machine-specific paths, so the caller builds the command with the returned
    backend's serve_command(), which resolves the binary through detect().
    """
    if backends is None:
        from apex_harness.backends import all_backends

        backends = all_backends()
    candidates = [b for b in backends if b.detect() is not None and b.http_ready()]
    if not candidates:
        raise LookupError("no detected backend has a real launch command: " + "; ".join(
            b.install_hint() for b in backends if b.detect() is None))
    try:
        measured = eligible_rows(shootout_path)
    except (OSError, ValueError):
        measured = []  # no readable shootout: nothing is measured, fall through
    by_name = {b.name: b for b in candidates}
    rows = [row for row in measured if row.get("backend") in by_name]
    if not rows:
        return {"backend": candidates[0], "name": candidates[0].name, "measured": None,
                "selected_by": "preference_order"}
    best, selected_by = _row_for(rows, ctx)
    return {"backend": by_name[best["backend"]], "name": best["backend"],
            "measured": {key: best[key] for key in MEASURED_FIELDS if key in best},
            "selected_by": selected_by}
