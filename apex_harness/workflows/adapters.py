"""Toggleable GGUF LoRA adapters on stock weights (llama-server).

Mechanism (llama.cpp tools/server/README.md): start the server with
``--lora <file> --lora-init-without-apply`` so every adapter is loaded at
scale 0, then ``POST /lora-adapters [{"id": n, "scale": 1.0}]`` turns one on
and scale 0.0 turns it off, no restart and no weight edit on disk. Every
change is verified by reading ``GET /lora-adapters`` back and recorded in
``<state dir>/state.json``.

Guards: the adapter file must match the registry sha256, the base GGUF must
match the adapter's ``base_file_pattern`` (llama.cpp loads a mismatched adapter
silently), and the server URL must be loopback.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from .. import auth
from ..governance.middleware import loopback_only

REGISTRY = Path(__file__).resolve().parents[2] / "registry" / "models.json"
Http = Callable[[str, str, object], object]


class AdapterError(RuntimeError):
    pass


def _urllib_http(method: str, url: str, body: object) -> object:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json", **auth.client_options(url).get("headers", {})})
    # no proxy: the server is on this computer, and the request can carry its token
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=10) as response:
        return json.loads(response.read() or b"null")


def _host_of(url: str) -> str:
    return url.split("://", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0].strip("[]")


class AdapterManager:
    def __init__(self, state_dir: str | Path, base_url: str = "http://127.0.0.1:8080",
                 registry: Path = REGISTRY, http: Http | None = None) -> None:
        loopback_only(_host_of(base_url))
        self.base_url = base_url.rstrip("/")
        self.state_path = Path(state_dir) / "state.json"
        self.http = http or _urllib_http
        entries = json.loads(registry.read_text(encoding="utf-8")).get("adapters", {}).get("entries", [])
        self.entries = {e["id"]: e for e in entries}

    # --- registry + state --------------------------------------------------

    def entry(self, adapter_id: str) -> dict:
        if adapter_id not in self.entries:
            raise AdapterError(f"unknown adapter: {adapter_id}")
        return self.entries[adapter_id]

    def state(self) -> dict:
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _record(self, adapter_id: str, **fields) -> None:
        state = self.state()
        state[adapter_id] = {**state.get(adapter_id, {}), **fields,
                             "changed": datetime.now(timezone.utc).isoformat()}
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.state_path.with_name(self.state_path.name + ".tmp")
        temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(temp, self.state_path)

    def list(self) -> list[dict]:
        state = self.state()
        return [{"id": i, "name": e["name"], "verified": e["verified"]["status"],
                 "compatible_with_local_base": e.get("compatible_with_local_base"),
                 "enabled": bool(state.get(i, {}).get("enabled"))} for i, e in self.entries.items()]

    # --- guards ----------------------------------------------------------------

    def check_compat(self, adapter_id: str, base_file: str) -> tuple[bool, str]:
        entry = self.entry(adapter_id)
        if entry["verified"]["status"] != "verified":
            return False, "adapter entry is not verified"
        if re.fullmatch(entry["base_file_pattern"], Path(base_file).name):
            return True, "base file matches the adapter's quant"
        return False, f"base {Path(base_file).name!r} does not match {entry['base_file_pattern']!r}"

    def verify_file(self, adapter_id: str, path: str | Path) -> None:
        expected = self.entry(adapter_id)["file"]["sha256"]
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        if not expected or digest.hexdigest() != expected:
            raise AdapterError(f"{path}: sha256 does not match the registry; refusing to use it")

    def launch_args(self, adapter_id: str, adapter_path: str | Path, base_file: str) -> list[str]:
        ok, why = self.check_compat(adapter_id, base_file)
        if not ok:
            raise AdapterError(f"{adapter_id} cannot be used with this base: {why}")
        self.verify_file(adapter_id, adapter_path)
        return ["--lora", str(adapter_path), "--lora-init-without-apply"]

    # --- toggle ----------------------------------------------------------------

    def _slot(self, adapter_path: str | Path) -> int:
        for item in self.http("GET", f"{self.base_url}/lora-adapters", None) or []:
            if Path(str(item["path"])).name == Path(adapter_path).name:
                return int(item["id"])
        raise AdapterError(f"{Path(adapter_path).name} is not loaded in the server (start it with --lora)")

    def _set(self, adapter_id: str, adapter_path: str | Path, scale: float) -> dict:
        slot = self._slot(adapter_path)
        scales = {int(i["id"]): float(i["scale"]) for i in self.http("GET", f"{self.base_url}/lora-adapters", None)}
        scales[slot] = scale
        self.http("POST", f"{self.base_url}/lora-adapters", [{"id": i, "scale": s} for i, s in sorted(scales.items())])
        after = {int(i["id"]): float(i["scale"]) for i in self.http("GET", f"{self.base_url}/lora-adapters", None)}
        if after.get(slot) != scale:
            raise AdapterError(f"server reports scale {after.get(slot)} for slot {slot}, wanted {scale}")
        self._record(adapter_id, enabled=scale > 0, scale=scale, slot=slot, path=str(adapter_path))
        return {"adapter": adapter_id, "enabled": scale > 0, "scale": scale, "slot": slot}

    def enable(self, adapter_id: str, adapter_path: str | Path, base_file: str, scale: float = 1.0) -> dict:
        ok, why = self.check_compat(adapter_id, base_file)
        if not ok:
            raise AdapterError(f"{adapter_id} not enabled: {why}")
        self.verify_file(adapter_id, adapter_path)
        self._record(adapter_id, base_file=base_file)
        return self._set(adapter_id, adapter_path, scale)

    def disable(self, adapter_id: str, adapter_path: str | Path) -> dict:
        return self._set(adapter_id, adapter_path, 0.0)
