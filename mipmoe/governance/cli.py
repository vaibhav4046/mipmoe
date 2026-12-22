"""``mipmoe governance ...`` commands. Wire with ``register(sub)`` in cli.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .certification import certify_junit, save_certificate
from .enforce import log_path
from .policy import Manifest, ManifestError, PolicyStore, default_dir
from .provenance import verify_chain


def _run(args: argparse.Namespace) -> int:
    store = PolicyStore(args.dir)
    if args.gov_command == "policy-add":
        try:
            manifest = Manifest.from_dict({
                "agent_id": args.agent, "delegating_user_id": args.user, "task": args.task,
                "allow": args.allow, "deny": args.deny,
            })
        except ManifestError as exc:
            print(f"error: {exc}")
            return 2
        print(f"wrote {store.save(manifest)}")
        return 0
    if args.gov_command == "verify-log":
        path = Path(args.log) if args.log else log_path(store.root)
        report = verify_chain(path)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    cert = certify_junit(args.skill, args.junit)
    print(json.dumps({**cert, "saved": str(save_certificate(cert, store.root))}, indent=2))
    return 0 if cert["level"] != "uncertified" else 1


def register(subparsers) -> None:
    parser = subparsers.add_parser("governance", help="agent policy manifests, provenance log, skill certification")
    parser.add_argument("--dir", default=str(default_dir()), help="governance state directory")
    sub = parser.add_subparsers(dest="gov_command", required=True)
    add = sub.add_parser("policy-add", help="write a task-scoped allow/deny manifest")
    add.add_argument("--agent", required=True)
    add.add_argument("--user", required=True, help="delegating user id")
    add.add_argument("--task", default="")
    add.add_argument("--allow", nargs="*", default=["read", "search", "bench", "draft"])
    add.add_argument("--deny", nargs="*", default=["delete_weights", "submit_external", "spend"])
    verify = sub.add_parser("verify-log", help="verify the provenance hash chain")
    verify.add_argument("log", nargs="?")
    cert = sub.add_parser("certify", help="score a skill from a pytest junit xml")
    cert.add_argument("--skill", required=True)
    cert.add_argument("--junit", required=True)
    parser.set_defaults(func=_run)
