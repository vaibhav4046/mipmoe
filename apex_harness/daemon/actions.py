"""HTTP actuators: what the daemon can ask a running backend to do without restarting it."""
from __future__ import annotations

import httpx

from apex_harness import auth

ACTION_TIMEOUT_S = 10.0


def shrink_idle_slots(base_url: str, transport: httpx.BaseTransport | None = None) -> int | None:
    """Erase the KV cache of every idle slot through the llama-server slots API.

    GET /slots, then POST /slots/{id}?action=erase for each slot that is not processing
    (both in llama.cpp's tools/server/README.md). Returns how many slots were erased, or
    None when the server has no such API - the caller then moves to its next action.
    """
    try:
        with httpx.Client(base_url=base_url.rstrip("/"), timeout=ACTION_TIMEOUT_S,
                          transport=transport, **auth.client_options(base_url)) as client:
            listing = client.get("/slots")
            if listing.status_code != 200:
                return None
            slots = listing.json()
            if not isinstance(slots, list):
                return None
            erased = 0
            for slot in slots:
                if not isinstance(slot, dict) or slot.get("is_processing") or "id" not in slot:
                    continue
                if client.post(f"/slots/{slot['id']}", params={"action": "erase"}).status_code == 200:
                    erased += 1
            return erased
    except (httpx.HTTPError, ValueError):
        return None
