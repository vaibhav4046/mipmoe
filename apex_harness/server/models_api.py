"""The Models page: what this computer can run, one download at a time, and which model is in use.

A request names a model by its id and variant. Only "add by address" takes an address, and only one on huggingface.co. A download is `apex pull` in a child
process, so it can be stopped, and it continues from the part file when it starts again.
"""
from __future__ import annotations

import asyncio
import atexit
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .. import advice, auth, engine_release, hf, library, registry, setup_wizard
from ..agent.terminal import printable
from ..swarm.team import ACTIVE
from . import agent_api, swarm_api
from .ui_pages import _body

router = APIRouter()
REGISTRY, MODELS_DIR, ROOT = registry.REGISTRY, registry.MODELS_DIR, registry.ROOT
_lock = threading.Lock()         # one download at a time
_switching = threading.Lock()    # one change of model at a time
_job: dict | None = None         # {key, proc, files, folder, total, log}


def _error(text: str, status: int) -> JSONResponse:
    return JSONResponse(status_code=status, content={"ok": False, "error": text})


def _entries() -> list[tuple[dict, dict, Path]]:
    """(entry, variant, its folder) for each file set that can be downloaded."""
    data = registry.load(REGISTRY, MODELS_DIR)
    base = {entry["id"]: entry for entry in data["models"]}
    about = (data.get("more") or {}).get("about", {})
    found = []
    for entry in [*data["models"], *registry.library(data)]:
        of = base.get(entry.get("base_model_id"), {})
        entry = {**{key: of.get(key) for key in ("context_length", "architecture", "active_params_b", "dense")},
                 **about.get(entry["id"], {}), **entry, "uncensored": bool(entry.get("uncensored") or "base_model_id" in entry)}
        folder = registry.entry_dir(entry, data["models"], MODELS_DIR)
        found += [(entry, {**variant, "local": registry.is_local(variant, folder)}, folder)
                  for variant in entry.get("variants") or [] if registry.variant_files(variant)]
    return found


def _find(body: dict):
    key = (body.get("id"), body.get("variant"))
    return next((item for item in _entries() if (item[0]["id"], item[1]["name"]) == key), None)


def _size(variant: dict) -> int:
    return variant.get("size_bytes") or sum(f.get("size_bytes") or 0 for f in variant["files"])


def _on_disk(files: list[dict], folder: Path) -> int:
    """Bytes of these files that are here: whole files and the part files of a download that stopped."""
    from huggingface_hub._local_folder import get_local_download_paths

    done = 0
    for file in files:
        target = registry.local_path(file, folder)
        parts = [target]
        if not target.is_file():
            paths = get_local_download_paths(folder, file["path"])
            prefix = paths.incomplete_path("x").name.removesuffix(".x.incomplete")
            parts = paths.metadata_path.parent.glob(f"{prefix}.*.incomplete")
        sizes = [part.stat().st_size for part in parts if part.is_file()]
        done += min(max(sizes, default=0), file.get("size_bytes") or sys.maxsize)
    return done


def _download_state(key: tuple) -> dict | None:
    job = _job
    if job is None or job["key"] != key:
        return None
    code = job["proc"].poll()
    if code == 0:
        return None
    error = None
    if code is not None:
        try:
            lines = [line for line in job["log"].read_text("utf-8", "replace").splitlines() if line.strip()]
        except OSError:
            lines = []
        last = printable(lines[-1][:300]) if lines else f"exit code {code}"
        error = f"The download stopped. Check the network and the disk space, then start it again. ({last})"
    return {"state": "running" if code is None else "failed", "done": _on_disk(job["files"], job["folder"]),
            "total": job["total"], "error": error}


def _stop_download() -> None:
    if _job and _job["proc"].poll() is None:
        _job["proc"].terminate()
        _job["proc"].wait(30)


atexit.register(_stop_download)


def _machine():
    machine = setup_wizard.look(MODELS_DIR)
    usable = machine if machine.compute >= setup_wizard.MIN_COMPUTE else None
    return machine, (usable.gpu if usable else None), (usable.vram_gib if usable else 0.0)


def _machine_reply() -> dict:
    machine, usable, _ = _machine()
    problems = []
    if machine.gpu is None:
        problems.append("No NVIDIA graphics card was found. The processor does all the work, which is slow.")
    elif usable is None:
        problems.append("This graphics card is too old for the engine. You need a GTX 16, an RTX 20 or a newer card.")
    elif (major := machine.driver.split(".")[0]).isdigit() and int(major) < setup_wizard.MIN_DRIVER:
        problems.append(f"Update the NVIDIA driver to {setup_wizard.MIN_DRIVER} or newer: https://www.nvidia.com/drivers")
    if machine.disk_free_gib < 12:
        problems.append("Less than 12 GiB of disk space is free. Free some space before you download a model.")
    return {"gpu": machine.gpu, "vram_gib": round(machine.vram_gib, 1), "ram_gib": round(machine.ram_gib, 1),
            "disk_free_gib": round(machine.disk_free_gib, 1), "driver": machine.driver, "problems": problems}


def _models_reply() -> dict:
    machine, gpu, vram = _machine()
    saved = setup_wizard._read_saved().get("model")
    entries, active, rows, candidates, tried = _entries(), None, [], [], []
    for entry, variant, folder in entries:
        size, key = _size(variant), (entry["id"], variant["name"])
        total, share = advice.params(entry)
        speed = entry.get("speed") or {}
        # the first file of a measured model is the one that was measured
        measured = speed.get("tok_s") if speed.get("measured") and variant["name"] == entry["variants"][0]["name"] else None
        found = advice.advise(gpu, vram, machine.ram_gib, machine.disk_free_gib, size, share, variant["local"], measured)
        first = registry.local_path(registry.variant_files(variant)[0], folder)
        if variant["local"] and saved and Path(saved) == first:
            active = {"id": entry["id"], "variant": variant["name"]}
        if not (entry["uncensored"] or entry.get("added") or entry.get("recommend") is False):
            candidates.append((found, total, size, len(rows)))
            if speed.get("measured"):      # it ran on this engine; an estimate alone does not show that a model works
                tried.append(candidates[-1])
        rows.append({"id": entry["id"], "variant": variant["name"], "name": entry["name"], "size_gib": round(size / advice.GIB, 2),
                     "context": entry.get("context_length"), "local": variant["local"], "uncensored": entry["uncensored"],
                     "kind": entry.get("kind") or "chat", "about": entry.get("why", ""), "licence": entry.get("licence", ""),
                     **found, "recommended": False, "download": _download_state(key)})
    chosen = tried if advice.recommend(tried) else candidates
    if best := advice.recommend(chosen):
        rows[chosen[best[0]][3]].update(recommended=True, why=best[1])
    rows.sort(key=lambda r: (not r["recommended"], advice.FIT_ORDER[r["fit"]], r["size_gib"]))
    return {"active": active, "models": rows}


def _get(entry: dict, variant: dict, folder: Path) -> JSONResponse:
    global _job
    files = registry.variant_files(variant)
    with _lock:
        if _job and _job["proc"].poll() is None:
            return _error("A download runs already. Wait for it, or cancel it first.", 409)
        if variant["local"]:
            return JSONResponse({"ok": True})
        need = (_size(variant) - _on_disk(files, folder)) / advice.GIB + setup_wizard.SPARE_DISK_GIB
        free = setup_wizard.look(MODELS_DIR).disk_free_gib
        if free < need:
            return _error(f"This model needs {need:.0f} GiB of free disk space, and {free:.0f} GiB is free. "
                          "Free some space or choose a smaller model.", 409)
        log = engine_release.home() / "download.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("wb") as out:
            proc = subprocess.Popen(
                [sys.executable, "-m", "apex_harness", "pull", entry["id"], "--variant", variant["name"],
                 "--dir", str(MODELS_DIR), "--allow-large"],     # the click is the yes; the page shows the size
                cwd=ROOT, stdout=out, stderr=out, stdin=subprocess.DEVNULL,
                env={**os.environ, "HF_HUB_DISABLE_XET": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})  # one part file, which resumes
        _job = {"key": (entry["id"], variant["name"]), "proc": proc, "files": files, "folder": folder,
                "total": _size(variant), "log": log}
    return JSONResponse({"ok": True})


def _use(path: Path) -> JSONResponse:
    """Save the choice, then start the engine again if it is ours or if none runs."""
    machine = setup_wizard.look(MODELS_DIR)
    before = setup_wizard._read_saved().get("model")
    setup_wizard._save(model=str(path), vram_gib=machine.vram_gib)
    ours = setup_wizard.own_engine()
    if ours is None and setup_wizard._answers(setup_wizard.ENGINE_PORT):
        return JSONResponse({"ok": True, "note": "Saved. An engine that Apex did not start runs now. Close it, then start Apex again."})
    try:
        if ours is not None:
            import psutil

            ours.terminate()
            try:
                ours.wait(30)
            except psutil.TimeoutExpired:
                ours.kill()
                ours.wait(10)
        setup_wizard._start_engine(path, machine.vram_gib)
    except Exception as exc:      # Stop, a process that does not end, a missing file: the person needs the text of each
        setup_wizard._save(model=before)      # a model that does not load must not stop the next start
        back = ""
        if before and Path(before).is_file():
            try:
                setup_wizard._start_engine(Path(before), machine.vram_gib)
                back = " Apex uses your earlier model again."
            except Exception:
                back = " Start Apex again to use your earlier model."
        return _error(f"The model did not load: {printable(str(exc))}{back}", 500)
    return JSONResponse({"ok": True})


def _read_refused(request: Request) -> JSONResponse | None:
    """A read: our own page or a program with the key. A browser names another origin in Sec-Fetch-Site."""
    if request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
        return _error("send this request from the Apex page", 403)
    if not auth.enabled():
        return _error("This works only with the key check on: remove APEX_AUTH=off, then start Apex again.", 403)
    return None


@router.get("/ui/api/machine")
async def machine_info(request: Request) -> JSONResponse:
    return _read_refused(request) or JSONResponse(await asyncio.to_thread(_machine_reply))


@router.get("/ui/api/models")
async def model_list(request: Request) -> JSONResponse:
    return _read_refused(request) or JSONResponse(await asyncio.to_thread(_models_reply))


def _preview(body: dict) -> dict:
    repo, revision, wanted = hf.parse(body.get("address", ""))
    facts = hf.look(repo, revision)
    machine, gpu, vram = _machine()
    total, share = advice.params({"name": repo, "params_b": facts["params_b"]})
    files = [f for f in facts["files"] if wanted in (None, f["file"])] or facts["files"]
    shown = []
    for item in files:
        size = sum(f["size_bytes"] for f in item["files"])
        shown.append({"file": item["file"], "size_gib": round(size / advice.GIB, 2),
                      **advice.advise(gpu, vram, machine.ram_gib, machine.disk_free_gib, size, share)})
    return {"ok": True, "repo": repo, "revision": facts["revision"], "licence": facts["licence"],
            "architecture": facts["arch"], "context": facts["context"], "files": shown}


def _add(body: dict) -> JSONResponse:
    """Check the repository again at the revision that was shown, remember the model, and start its download."""
    repo = hf.parse(body.get("address", ""))[0]
    revision = str(body.get("revision", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Look at the address again first.")
    facts = hf.look(repo, revision)
    item = next((f for f in facts["files"] if f["file"] == body.get("file")), None)
    if item is None:
        raise ValueError("That file is not in the repository. Look at the address again.")
    if any(not f["sha256"] or not f["size_bytes"] for f in item["files"]):
        raise ValueError("The site states no SHA-256 for this file, so Apex cannot check the download.")
    name = Path(item["file"]).name.removesuffix(".gguf")
    ident = "hf-" + library.slug(f"{repo}-{name}")
    size = sum(f["size_bytes"] for f in item["files"])
    with _lock:
        if _job and _job["proc"].poll() is None:
            return _error("A download runs already. Wait for it, or cancel it first.", 409)
        if setup_wizard.look(MODELS_DIR).disk_free_gib < size / advice.GIB + setup_wizard.SPARE_DISK_GIB:
            return _error(f"This model needs {size / advice.GIB + setup_wizard.SPARE_DISK_GIB:.0f} GiB of free disk space. "
                          "Free some space or choose a smaller file.", 409)
        entry = {"id": ident, "added": True, "name": repo.split("/")[1].removesuffix("-GGUF"), "repo": repo,
                 "revision": facts["revision"], "licence": facts["licence"], "arch": facts["arch"], "context_length": facts["context"],
                 "params_b": facts["params_b"], "why": "Added by you from huggingface.co. Apex has not tested it.",
                 "variants": [{"name": name, "files": item["files"], "size_bytes": size}]}
        path = registry.added_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([*(e for e in registry.added() if e["id"] != ident), entry], indent=1), "utf-8")
    reply = _get(*_find({"id": ident, "variant": name}))
    return reply if reply.status_code != 200 else JSONResponse({"ok": True, "id": ident, "variant": name})


@router.post("/ui/api/models/{action}")
async def model_action(action: str, request: Request) -> JSONResponse:
    global _job
    if action not in ("get", "cancel", "use", "preview", "add"):
        return _error(f"unknown action: {action}", 404)
    if denied := agent_api._changes_refused(request):
        return denied
    body = await _body(request)
    if action in ("preview", "add"):
        try:
            if action == "add":
                return await asyncio.to_thread(_add, body)
            return JSONResponse(await asyncio.to_thread(_preview, body))
        except ValueError as exc:
            return _error(printable(str(exc)), 400)
    item = _find(body)
    if item is None:
        return _error("That model is not in the list. Reload the page.", 404)
    entry, variant, folder = item
    if action == "get":
        return await asyncio.to_thread(_get, entry, variant, folder)
    if action == "cancel":
        with _lock:
            if _job and _job["key"] == (entry["id"], variant["name"]):
                await asyncio.to_thread(_stop_download)
                _job = None     # the part file stays, so the next download continues
        return JSONResponse({"ok": True})
    if not variant["local"]:
        return _error("Download this model first.", 409)
    team = swarm_api._team
    if agent_api._chat.state != "idle" or (team is not None and team.state in ACTIVE):
        return _error("The agent is at work. Press Stop or wait, then choose the model again.", 409)
    if not _switching.acquire(blocking=False):
        return _error("The model changes now. Wait for it to finish.", 409)
    try:
        # ponytail: a run that starts during the 1-2 minute load fails with "the model did not answer"
        return await asyncio.to_thread(_use, registry.local_path(registry.variant_files(variant)[0], folder))
    finally:
        _switching.release()
