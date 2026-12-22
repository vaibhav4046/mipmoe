"""``mipmoe jobs ...``. Wire with ``register(sub)`` in cli.py. Submission is dry-run only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ...vault.store import Vault, default_dir
from .cv import build_cv, bullets_from_facts
from .gate import ApprovalRequired, DryRunSubmitter, approve, submit_application
from .match import match_score
from .tracker import Tracker


def _run(args: argparse.Namespace) -> int:
    root = Path(args.dir)
    tracker = Tracker(root / "jobs.db")
    vault = Vault(root)
    try:
        cmd = args.jobs_command
        if cmd == "add":
            text = Path(args.jd_file).read_text(encoding="utf-8")
            print(tracker.add_job(args.company, args.title, text, args.url))
        elif cmd == "match":
            job = tracker.get_job(args.job)
            result = match_score(vault, job["jd_text"])
            tracker.set_score(args.job, result["score"])
            print(json.dumps(result, indent=2))
        elif cmd == "list":
            print(json.dumps(tracker.list_jobs(), indent=2))
        elif cmd == "cv":
            result = match_score(vault, tracker.get_job(args.job)["jd_text"])
            ids = sorted({i for ids in result["matched"].values() for i in ids})[: args.max_bullets]
            facts = [f for f in vault.facts() if f["id"] in ids]
            tex = build_cv(vault, args.name, args.contact, {"Experience": list(bullets_from_facts(facts))})
            print(tracker.save_cv(args.job, tex))
        elif cmd == "approve":
            print(approve(tracker, args.job, args.by))
        else:
            print(json.dumps(submit_application(tracker, args.job, DryRunSubmitter(root / "outbox"))))
    except (ApprovalRequired, ValueError, OSError) as exc:
        print(f"error: {exc}")
        return 2
    finally:
        tracker.close()
        vault.close()
    return 0


def register(subparsers) -> None:
    parser = subparsers.add_parser("jobs", help="approval-gated job pipeline (never submits for real)")
    parser.add_argument("--dir", default=str(default_dir()))
    sub = parser.add_subparsers(dest="jobs_command", required=True)
    add = sub.add_parser("add")
    add.add_argument("--company", required=True)
    add.add_argument("--title", required=True)
    add.add_argument("--jd-file", required=True)
    add.add_argument("--url", default="")
    for name in ("match", "approve", "submit", "cv"):
        sp = sub.add_parser(name)
        sp.add_argument("job", type=int)
        if name == "approve":
            sp.add_argument("--by", required=True, help="the approving human's name")
        if name == "cv":
            sp.add_argument("--name", required=True)
            sp.add_argument("--contact", default="")
            sp.add_argument("--max-bullets", type=int, default=12)
    sub.add_parser("list")
    parser.set_defaults(func=_run)


