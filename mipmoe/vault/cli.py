"""``mipmoe vault ...``. Wire with ``register(sub)`` in cli.py."""
from __future__ import annotations

import argparse
import json

from .store import Vault, default_dir


def _run(args: argparse.Namespace) -> int:
    vault = Vault(args.dir)
    try:
        if args.vault_command == "ingest":
            print(json.dumps(vault.ingest_path(args.path)))
        elif args.vault_command == "search":
            print(json.dumps(vault.search(args.query, args.k), indent=2))
        elif args.vault_command == "facts":
            print(json.dumps(vault.facts(), indent=2))
        else:
            print(json.dumps(vault.stats()))
    finally:
        vault.close()
    return 0


def register(subparsers) -> None:
    parser = subparsers.add_parser("vault", help="on-device personal vault (no network)")
    parser.add_argument("--dir", default=str(default_dir()))
    sub = parser.add_subparsers(dest="vault_command", required=True)
    ingest = sub.add_parser("ingest", help="index a file or folder (.md .txt .tex code, .pdf if pypdf is installed)")
    ingest.add_argument("path")
    search = sub.add_parser("search", help="hybrid BM25 + symbol (+ vector) search")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    sub.add_parser("facts", help="list citable fact ids")
    sub.add_parser("stats")
    parser.set_defaults(func=_run)
