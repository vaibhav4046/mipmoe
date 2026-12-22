"""Model catalog: tier classification and device-fit from registry/models.json.

Tiers use ``active_params_b`` only (compute per token). Speed is never invented:
``tok_s`` is a number only where the registry records ``measured: true`` with a
number; everything else is ``None`` and is excluded from speed-based ranking.
Fit uses the registry's own ``fit_rule`` (stated GGUF sizes, headroom 1.15,
12 GiB of RAM for weights on a 16 GB host); on device profiles with less RAM the
RAM budget shrinks by the same OS reserve. Every fit is an ESTIMATE unless the
registry cites a benchmark artifact for that VRAM size.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "registry" / "models.json"
TIERS = ("light", "mid", "heavy")
LIGHT_MAX_ACTIVE_B = 4.0  # <= 4B active params per token
MID_MAX_ACTIVE_B = 8.0  # <= 8B; above is heavy (e.g. dense 30B)
OS_RESERVE_GIB = 4.0
FIT_RANK = {"full-gpu": 0, "gpu+ram": 1, "ssd-paged": 2}
DISCLAIMER = (
    "MipMoE does not claim any local model replaces a frontier cloud model. This report states only measured "
    "results that exist as artifacts under benchmarks/results; no quality-parity evaluation against a frontier "
    "model is asserted."
)


@dataclass(frozen=True)
class Profile:
    name: str
    vram_gib: float
    ram_gib: float
    registry_key: str | None  # key in a variant's "fit" dict that matches this VRAM size

    @property
    def weights_ram_gib(self) -> float:
        return max(0.0, self.ram_gib - OS_RESERVE_GIB)


PROFILES = {
    "cpu-8gb": Profile("cpu-8gb", 0.0, 8.0, None),
    "gpu-4gb": Profile("gpu-4gb", 4.0, 16.0, "4gb"),
    "gpu-6gb": Profile("gpu-6gb", 6.0, 16.0, "6gb"),
    # 8-12 GB cards: gated at the 8 GiB lower bound so a "fits" answer holds for every card in the range.
    "gpu-8-12gb": Profile("gpu-8-12gb", 8.0, 16.0, "8gb"),
}


@dataclass(frozen=True)
class Variant:
    name: str
    quant: str
    size_gib: float
    local: bool
    fit_basis: dict  # registry "fit" dict, may be empty


@dataclass(frozen=True)
class PoolModel:
    id: str
    name: str
    kind: str  # "base" | "uncensored"
    architecture: str
    active_params_b: float | None
    context_length: int | None
    tok_s: float | None
    speed_source: str | None
    speed_note: str
    variants: tuple[Variant, ...]
    base_model_id: str | None = None

    @property
    def tier(self) -> str | None:
        if self.active_params_b is None:
            return None
        if self.active_params_b <= LIGHT_MAX_ACTIVE_B:
            return "light"
        return "mid" if self.active_params_b <= MID_MAX_ACTIVE_B else "heavy"

    @property
    def speed_measured(self) -> bool:
        return self.tok_s is not None


@dataclass(frozen=True)
class FitResult:
    model_id: str
    variant: str
    size_gib: float
    fit_class: str
    basis: str  # "estimate" | "benchmark"
    artifact: str | None


def _variants(raw: list[dict]) -> tuple[Variant, ...]:
    out = []
    for v in raw or []:
        size = v.get("size_gib")
        if size is None and v.get("size_bytes"):
            size = round(v["size_bytes"] / 2**30, 2)
        if size is None:
            continue
        out.append(Variant(str(v.get("name", "")), str(v.get("quant", "")), float(size), bool(v.get("local")), v.get("fit") or {}))
    return tuple(out)


def _speed(entry: dict) -> tuple[float | None, str | None, str]:
    speed = entry.get("speed") or {}
    value = speed.get("tok_s")
    if speed.get("measured") is True and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value), speed.get("source"), str(speed.get("note", ""))
    return None, None, str(speed.get("note", "no measured speed for this entry"))


def load_catalog(path: Path | str | None = None, *, include_uncensored: bool = False) -> list[PoolModel]:
    data = json.loads(Path(path or REGISTRY).read_text(encoding="utf-8"))
    models: dict[str, PoolModel] = {}
    for e in data.get("models", []):
        tok, src, note = _speed(e)
        active = e.get("active_params_b")
        models[e["id"]] = PoolModel(
            e["id"], e.get("name", e["id"]), "base", str(e.get("architecture", "unknown")),
            float(active) if isinstance(active, (int, float)) else None, e.get("context_length"), tok, src, note,
            _variants(e.get("variants", [])),
        )
    if include_uncensored:
        for e in (data.get("uncensored") or {}).get("entries", []):
            base = models.get(e.get("base_model_id"))
            # Active params are inherited from the base model; speed is NOT: none is measured for these builds.
            models[e["id"]] = PoolModel(
                e["id"], e.get("name", e["id"]), "uncensored", base.architecture if base else "unknown",
                base.active_params_b if base else None, None, None, None,
                "no MipMoE speed measurement for this build", _variants(e.get("variants", [])), e.get("base_model_id"),
            )
    return list(models.values())


def list_adapters(path: Path | str | None = None) -> list[dict]:
    data = json.loads(Path(path or REGISTRY).read_text(encoding="utf-8"))
    return [
        {"id": a.get("id"), "kind": a.get("kind"), "compatible_with_local_base": a.get("compatible_with_local_base")}
        for a in (data.get("adapters") or {}).get("entries", [])
    ]


def fit_class(size_gib: float, profile: Profile) -> str:
    if profile.vram_gib and size_gib * 1.15 <= profile.vram_gib:
        return "full-gpu"
    if size_gib <= profile.vram_gib + profile.weights_ram_gib:
        return "gpu+ram"
    return "ssd-paged"


def fit_variant(model: PoolModel, profile: Profile) -> FitResult | None:
    """Best-fitting variant: best fit class, then benchmarked, then size (a proxy for quant quality, not measured)."""
    best: tuple | None = None
    for v in model.variants:
        cls = fit_class(v.size_gib, profile)
        recorded = v.fit_basis.get(profile.registry_key or "", {})
        bench = recorded.get("basis") == "benchmark"
        # same class: a variant with a cited benchmark first; then larger when resident, smaller when paged from SSD
        key = (FIT_RANK[cls], 0 if bench else 1, -v.size_gib if cls != "ssd-paged" else v.size_gib)
        if best is None or key < best[0]:
            best = (key, FitResult(model.id, v.name, v.size_gib, cls, "benchmark" if bench else "estimate",
                                   recorded.get("artifact") if bench else None))
    return best[1] if best else None


def fits_for(models: list[PoolModel], profile: Profile) -> list[tuple[PoolModel, FitResult]]:
    return [(m, f) for m in models if (f := fit_variant(m, profile))]


def get_profile(name: str) -> Profile:
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; choose from {', '.join(PROFILES)}")
    return PROFILES[name]


def what_runs(models: list[PoolModel], profile: Profile) -> dict:
    """'What would run on this device' report. ESTIMATE unless a benchmark artifact is cited."""
    rows = []
    for m, f in fits_for(models, profile):
        rows.append({
            "id": m.id, "tier": m.tier, "active_params_b": m.active_params_b, "variant": f.variant, "size_gib": f.size_gib,
            "fit_class": f.fit_class, "basis": f.basis, "artifact": f.artifact, "tok_s": m.tok_s,
            "speed_source": m.speed_source, "kind": m.kind,
        })
    rows.sort(key=lambda r: (FIT_RANK[r["fit_class"]], r["tier"] or "~", r["id"]))
    return {
        "profile": profile.name, "vram_gib": profile.vram_gib, "ram_gib": profile.ram_gib,
        "label": "ESTIMATE: fit from stated GGUF sizes and the registry fit_rule; not a speed claim",
        "models": rows, "disclaimer": DISCLAIMER,
    }
