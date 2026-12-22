"""``mipmoe workflow ...``: route a prompt, export passing traces. Wire with ``register(sub)``."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .adapters import AdapterError, AdapterManager
from .grading import Trace, export_passing
from .neuro_router import route_task


def _adapter(args: argparse.Namespace) -> int:
    manager = AdapterManager(args.state_dir, base_url=args.url)
    try:
        if args.ad_command == "list":
            out = manager.list()
        elif args.ad_command == "launch-args":
            out = manager.launch_args(args.id, args.file, args.base)
        elif args.ad_command == "enable":
            out = manager.enable(args.id, args.file, args.base)
        else:
            out = manager.disable(args.id, args.file)
    except (AdapterError, OSError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps(out, indent=2))
    return 0


def _run(args: argparse.Namespace) -> int:
    if args.wf_command == "adapter":
        return _adapter(args)
    if args.wf_command == "route":
        decision = route_task(
            [{"role": "user", "content": args.prompt}], low_confidence=args.low_confidence,
            allow_chief_of_staff=args.allow_chief_of_staff,
        )
        print(json.dumps(decision.to_dict(), indent=2))
        return 0
    traces = []
    with open(args.traces, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                traces.append(Trace(row["id"], row.get("task", ""), row["messages"], row.get("outcome", {})))
    counts = export_passing(traces, args.out)
    print(json.dumps(counts))
    return 0 if counts["exported"] else 1


def register(subparsers) -> None:
    parser = subparsers.add_parser("workflow", help="System1/System2 router and trajectory export")
    sub = parser.add_subparsers(dest="wf_command", required=True)
    route = sub.add_parser("route", help="score a prompt and show the chosen route")
    route.add_argument("prompt")
    route.add_argument("--low-confidence", type=float, default=None)
    route.add_argument("--allow-chief-of-staff", action="store_true",
                       help="opt in to the off-device hybrid route (needs approval at dispatch)")
    export = sub.add_parser("export", help="export passing trajectories to clean JSONL")
    export.add_argument("traces", help="JSONL of {id, task, messages, outcome}")
    export.add_argument("--out", required=True)
    adapter = sub.add_parser("adapter", help="toggle GGUF LoRA adapters on a running llama-server")
    adapter.add_argument("--state-dir", default=str(Path(os.environ.get("MIPMOE_WORK_DIR", ".mipmoe_work")) / "adapters"))
    adapter.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server base URL (loopback only)")
    ad_sub = adapter.add_subparsers(dest="ad_command", required=True)
    ad_sub.add_parser("list")
    for name in ("enable", "disable", "launch-args"):
        sp = ad_sub.add_parser(name)
        sp.add_argument("id")
        sp.add_argument("--file", required=True, help="local adapter .gguf")
        if name != "disable":
            sp.add_argument("--base", required=True, help="base GGUF file the server runs")
    parser.set_defaults(func=_run)
