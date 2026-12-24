"""Reads registry/models.json. "local" is never stored: it is worked out from the files on this machine."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import auth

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


def on_disk(files: list[dict], folder: Path) -> int:
    """Bytes of these files that are here: whole files and the part files of a download that stopped."""
    from huggingface_hub._local_folder import get_local_download_paths

    done = 0
    for file in files:
        target = local_path(file, folder)
        parts = [target]
        if not target.is_file():
            paths = get_local_download_paths(Path(folder), file["path"])
            prefix = paths.incomplete_path("x").name.removesuffix(".x.incomplete")
            parts = paths.metadata_path.parent.glob(f"{prefix}.*.incomplete")
        sizes = [part.stat().st_size for part in parts if part.is_file()]
        done += min(max(sizes, default=0), file.get("size_bytes") or sys.maxsize)
    return done


def entry_dir(entry: dict, base: list[dict], models_dir: Path = MODELS_DIR) -> Path:
    """An entry outside ``base`` with a file name of a base model gets its own folder, so neither replaces the other."""
    def names(e: dict) -> set[str]:
        return {Path(f["path"]).name for v in e.get("variants") or [] for f in variant_files(v)}

    mine = names(entry)
    if entry.get("added") or (any(mine & names(e) for e in base if e["id"] != entry["id"]) and all(e["id"] != entry["id"] for e in base)):
        return Path(models_dir) / entry["id"]
    return Path(models_dir)


def added_file() -> Path:
    return auth.folder().parent / "added_models.json"


def added() -> list[dict]:
    """The models that the person added by address."""
    try:
        data = json.loads(added_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [e for e in data if isinstance(e, dict) and e.get("added")] if isinstance(data, list) else []


def library(data: dict) -> list[dict]:
    """Everything that `apex pull` and the app can get beyond ``data["models"]``."""
    return [*(data.get("uncensored") or {}).get("entries", []), *(data.get("more") or {}).get("entries", []), *added()]


def load(path: Path | str = REGISTRY, models_dir: Path = MODELS_DIR) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    base = data.get("models", [])

    def mark(entries: list[dict]) -> list[dict]:
        return [{**e, "variants": [{**v, "local": is_local(v, entry_dir(e, base, models_dir))}
                                   for v in e.get("variants") or []]} for e in entries]

    out = {**data, "models": mark(data.get("models", []))}
    if (data.get("uncensored") or {}).get("entries"):
        out["uncensored"] = {**data["uncensored"], "entries": mark(data["uncensored"]["entries"])}
    return out
