"""Cold-prefix persistence through llama-server's slot save/restore API.

llama-server keeps each slot's prompt cache (KV state) in memory. Started with
``--slot-save-path DIR`` it can also write that cache to a file and load it
back, which lets a long, already-evaluated prefix survive a restart:

  POST /slots/{id_slot}?action=save      body {"filename": "<name>"}
  POST /slots/{id_slot}?action=restore   body {"filename": "<name>"}
  POST /slots/{id_slot}?action=erase

Files live in the server's ``--slot-save-path`` directory; the server rejects
the actions when it was started without that flag. These are backend
endpoints: pass the llama-server URL, not the Apex gateway URL.

The HTTP client is injectable (anything with httpx-style ``post``/``get``)
so callers and tests never need a live server.
"""
from __future__ import annotations

import re
from typing import Any

from apex_harness import auth

SLOT_SAVE_FLAG = "--slot-save-path"
_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ACTIONS = ("save", "restore", "erase")


class SlotError(RuntimeError):
    """A slot action was rejected or the backend could not be reached."""


def server_root(base_url: str) -> str:
    """Backend root URL: trailing slash and an OpenAI ``/v1`` suffix removed."""
    root = base_url.rstrip("/")
    return root.removesuffix("/v1")


def slot_filename(prefix_key: str) -> str:
    """Stable slot file name for a ``prefix_cache.prefix_key`` hash."""
    if not re.fullmatch(r"[0-9a-f]{16,64}", prefix_key):
        raise ValueError("prefix_key must be a lowercase hex digest")
    return f"prefix-{prefix_key[:32]}.bin"


def _request(http: Any, method: str, url: str, **options: Any) -> Any:
    if http is not None:
        return getattr(http, method)(url, **options)
    import httpx

    with httpx.Client(**auth.client_options(url)) as client:
        return getattr(client, method)(url, **options)


def _error_message(response: Any) -> str:
    try:
        body = response.json()
    except ValueError:
        return str(getattr(response, "text", ""))[:300]
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("message", error))
    return str(error or body)[:300]


def slot_action(
    base_url: str,
    slot_id: int,
    action: str,
    filename: str | None = None,
    http: Any = None,
    timeout: float = 600.0,
) -> dict:
    """Run one slot action and return the server's JSON reply."""
    if action not in _ACTIONS:
        raise ValueError(f"unknown slot action: {action!r}")
    if isinstance(slot_id, bool) or not isinstance(slot_id, int) or slot_id < 0:
        raise ValueError("slot_id must be a non-negative integer")
    body: dict = {}
    if action != "erase":
        if not filename or not _FILENAME_RE.match(filename) or ".." in filename:
            raise ValueError("filename must be a plain file name (letters, digits, . _ -)")
        body = {"filename": filename}
    url = f"{server_root(base_url)}/slots/{slot_id}?action={action}"
    try:
        response = _request(http, "post", url, json=body, timeout=timeout)
    except Exception as exc:  # transport errors differ per injected client
        raise SlotError(f"slot {action} failed: {type(exc).__name__}: {exc}") from exc
    if response.status_code != 200:
        message = _error_message(response)
        hint = (
            f" (start llama-server with {SLOT_SAVE_FLAG} DIR)"
            if response.status_code == 501 or "slot-save-path" in message
            else ""
        )
        raise SlotError(f"slot {action} rejected: HTTP {response.status_code}: {message}{hint}")
    return response.json()


def save_slot(base_url: str, slot_id: int, filename: str, http: Any = None) -> dict:
    """Write a slot's prompt cache to ``filename``; reply has n_saved/n_written."""
    return slot_action(base_url, slot_id, "save", filename, http)


def restore_slot(base_url: str, slot_id: int, filename: str, http: Any = None) -> dict:
    """Load a slot's prompt cache from ``filename``; reply has n_restored/n_read."""
    return slot_action(base_url, slot_id, "restore", filename, http)


def erase_slot(base_url: str, slot_id: int, http: Any = None) -> dict:
    """Drop a slot's in-memory prompt cache; reply has n_erased."""
    return slot_action(base_url, slot_id, "erase", None, http)


def backend_context_tokens(base_url: str, http: Any = None, timeout: float = 10.0) -> int | None:
    """The backend's configured per-slot context (``GET /props``), or None."""
    try:
        response = _request(http, "get", f"{server_root(base_url)}/props", timeout=timeout)
        if response.status_code != 200:
            return None
        n_ctx = response.json()["default_generation_settings"]["n_ctx"]
    except Exception:  # an unreachable or older backend just has no answer
        return None
    return n_ctx if isinstance(n_ctx, int) and not isinstance(n_ctx, bool) else None
