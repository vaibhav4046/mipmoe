"""Reads registry/models.json. "local" is never stored: it is worked out from the files on this machine."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "registry" / "models.json"
MODELS_DIR = ROOT / "tools" / "models"


def variant_files(variant: dict) -> list[dict]:
    """Every file of a variant. A split GGUF needs all of its shards."""
    return variant.get("files") or ([{"path": variant["file"]}] if variant.get("file") else [])


def local_path(file: dict, models_dir: Path = MODELS_DIR) -> Path:
    """Where a file is stored: directly in the models folder, because `serve` and `doctor` look there."""
    return Path(models_dir) / Path(file["path"]).name


def is_local(variant: dict, models_dir: Path = MODELS_DIR) -> bool:
    files = variant_files(variant)
    return bool(files) and all(
        (p := local_path(f, models_dir)).is_file() and f.get("size_bytes") in (None, p.stat().st_size) for f in files)


def load(path: Path | str = REGISTRY, models_dir: Path = MODELS_DIR) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    def mark(entries: list[dict]) -> list[dict]:
        return [{**e, "variants": [{**v, "local": is_local(v, models_dir)} for v in e.get("variants") or []]} for e in entries]

    out = {**data, "models": mark(data.get("models", []))}
    if (data.get("uncensored") or {}).get("entries"):
        out["uncensored"] = {**data["uncensored"], "entries": mark(data["uncensored"]["entries"])}
    return out
