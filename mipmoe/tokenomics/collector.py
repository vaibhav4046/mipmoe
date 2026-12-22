"""Assemble the tokenomics JSON: tracker + middleware counters + host readings."""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import system
from .pricing import estimate_saved_usd
from .tracker import TRACKER, Tracker

REGISTRY = Path(__file__).resolve().parents[2] / "registry" / "models.json"
ACTIVE_BYTES_BASIS = (
    "estimate: local variant file bytes x active_params_b / total params parsed from the model name; "
    "ignores KV cache, shared tensors and per-tensor quant mix"
)


def active_bytes_per_token(registry: Path = REGISTRY) -> dict:
    """Rough bytes of weights touched per token for the local model, or None."""
    result = {"value": None, "model": None, "basis": ACTIVE_BYTES_BASIS}
    try:
        models = json.loads(registry.read_text(encoding="utf-8")).get("models", [])
    except (OSError, ValueError):
        return result
    for model in models:
        local = [v for v in model.get("variants", []) if v.get("local") and v.get("size_bytes")]
        match = re.search(r"(\d+(?:\.\d+)?)b", str(model.get("name", "")).lower())
        active = model.get("active_params_b")
        if local and match and isinstance(active, (int, float)):
            total = float(match.group(1))
            return {**result, "model": model.get("id"),
                    "value": int(local[0]["size_bytes"] * active / total)}
    return result


def prefix_cache_hit_pct(counters: dict) -> float | None:
    cache = counters.get("prefix_cache") or {}
    cached, total = cache.get("cached_prompt_tokens"), cache.get("total_prompt_tokens")
    return round(100.0 * cached / total, 1) if cached is not None and total else None


def collect(tracker: Tracker = TRACKER, counters: dict | None = None, totals: tuple[int, int] = (0, 0)) -> dict:
    if counters is None:
        from .. import proxy_middleware as mw

        counters = mw.COUNTERS.snapshot()
    gpu = system.gpu()
    used, total = gpu["vram_used_mib"], gpu["vram_total_mib"]
    spill = system.shared_gpu_spill_mib()
    return {
        "schema": "mipmoe.tokenomics.v1",
        **tracker.snapshot(),
        "active_bytes_per_token": active_bytes_per_token(),
        "prefix_cache_hit_pct": prefix_cache_hit_pct(counters),
        "gpu": {**gpu, "vram_used_pct": round(100 * used / total, 1) if used is not None and total else None,
                "shared_gpu_spill_mib": spill},
        "memory": system.memory(),
        "estimated_cloud_savings": estimate_saved_usd(*totals),
    }
