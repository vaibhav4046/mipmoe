"""``apex swarm``: run several prompts against the running engine, as many at once as it has slots."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

from apex_harness import auth
from apex_harness.agent.client import ENGINE_URL
from apex_harness.swarm import SwarmError, SwarmScheduler


def engine_slots(url: str, transport: httpx.BaseTransport | None = None) -> int | None:
    """The engine's slot count from ``GET /props``, or None when it does not say."""
    try:
        with httpx.Client(transport=transport, timeout=10.0, **auth.client_options(url)) as http:
            slots = http.get(f"{url}/props").json()["total_slots"]
    except httpx.ConnectError:
        raise SwarmError(f"no engine answers at {url}. Start one and wait for \"ready\":\n"
                         "  apex serve --mode resident-full --run") from None
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None
    return slots if isinstance(slots, int) and slots > 0 else None


def run_swarm(prompts: list[str], url: str, max_tokens: int | None = None, *, transport=None, props_transport=None) -> dict:
    """``SwarmScheduler.run`` with the engine's own slot count as the limit; one at a time when it is unknown."""
    url = url.rstrip("/").removesuffix("/v1")
    slots = engine_slots(url, props_transport)
    result = SwarmScheduler(url, max_tokens, slot_limit=slots or 1, transport=transport).run(prompts)
    return {**result, "slots": slots, "url": url}


def render(result: dict) -> str:
    lines = []
    for item in result["results"]:
        lines += [f"--- prompt {item['index'] + 1} ---", item.get("text", f"error: {item.get('error')}"), ""]
    total, slots, speed = len(result["results"]), result["slots"], result["aggregate"]
    lines.append(f"{speed['n']} of {total} prompts answered in {speed['wall_s']:.1f} s.")
    lines.append(f"Speed of all prompts together: {speed['aggregate_tok_s']} tokens per second. The speed of one answer is lower when prompts share the engine.")
    if slots is None:
        lines.append("The engine does not report how many slots it has, so the prompts ran one at a time.")
    elif slots == 1:
        lines.append("The engine has 1 slot: it answers one prompt at a time" + (", and the others waited in a queue." if total > 1 else "."))
    else:
        lines.append(f"The engine has {slots} slots: up to {slots} prompts ran at the same time" + (", and the rest waited in a queue." if total > slots else "."))
    return "\n".join(lines)


def read_prompts(path: str | Path) -> list[str]:
    """A JSON list of strings (``.json``), or a text file with one prompt per line."""
    text = Path(path).read_text(encoding="utf-8-sig")
    prompts = json.loads(text) if Path(path).suffix.lower() == ".json" else [line.strip() for line in text.splitlines()]
    if not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts):
        raise ValueError(f"{path} must be a JSON list of strings")
    return [p for p in prompts if p.strip()]


def _command(args: argparse.Namespace) -> int:
    for stream in (sys.stdout, sys.stderr):     # a Windows pipe defaults to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        prompts = [*args.prompts, *(read_prompts(args.file) if args.file else [])]
        if not prompts:
            raise ValueError("give at least one prompt, or --file")
        result = run_swarm(prompts, args.url or os.environ.get("APEX_BACKEND_URL") or ENGINE_URL, max_tokens=args.max_tokens)
    except (SwarmError, auth.AuthError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False) if args.json else render(result))
    return 1 if result["aggregate"].get("failed") else 0


def add_parser(subparsers) -> None:
    parser = subparsers.add_parser("swarm", help="run several prompts at once against the running engine")
    parser.add_argument("prompts", nargs="*", help="one prompt per argument")
    parser.add_argument("--file", default=None, help="text file with one prompt per line, or a .json list")
    parser.add_argument("--url", default=None, help="engine address (default http://127.0.0.1:8080)")
    parser.add_argument("--max-tokens", type=int, default=None, help="longest answer, in tokens")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.set_defaults(func=_command)
