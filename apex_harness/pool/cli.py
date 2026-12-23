"""``apex pool ...``: list, fit, route. Wire with ``register(sub)`` in cli.py."""
from __future__ import annotations

import argparse
import json

from .catalog import DISCLAIMER, PROFILES, REGISTRY, get_profile, list_adapters, load_catalog, what_runs
from .router import route


def _print(args: argparse.Namespace, payload: dict, text: str) -> None:
    print(json.dumps(payload, indent=2) if args.json else text)


def _run(args: argparse.Namespace) -> int:
    try:
        models = load_catalog(args.registry, include_uncensored=args.include_uncensored)
        if args.pool_command == "list":
            rows = [{"id": m.id, "kind": m.kind, "tier": m.tier, "active_params_b": m.active_params_b,
                     "tok_s": m.tok_s, "speed_source": m.speed_source} for m in models]
            adapters = list_adapters(args.registry)
            text = "\n".join(f"{r['id']:<40} {r['tier'] or 'unclassified':<12} active={r['active_params_b']}B "
                             f"speed={r['tok_s'] if r['tok_s'] is not None else 'unmeasured'}" for r in rows)
            _print(args, {"models": rows, "adapters": adapters, "disclaimer": DISCLAIMER}, f"{text}\n\n{DISCLAIMER}")
            return 0
        profile = get_profile(args.profile)
        if args.pool_command == "fit":
            report = what_runs(models, profile)
            lines = [f"{report['label']}", f"profile {profile.name}: {profile.vram_gib} GiB VRAM, {profile.ram_gib} GiB RAM"]
            lines += [f"{r['id']:<40} {r['tier'] or '-':<6} {r['variant']:<12} {r['size_gib']:>6} GiB {r['fit_class']:<9} "
                      f"basis={r['basis']} speed={r['tok_s'] if r['tok_s'] is not None else 'unmeasured'}" for r in report["models"]]
            _print(args, report, "\n".join([*lines, "", DISCLAIMER]))
            return 0
        plan = route(args.task, models, profile, out_tokens=args.out_tokens)
        m = plan["model"]
        text = (f"route={plan['task_route']['route']} score={plan['task_route']['score']} -> tier={plan['tier']}\n"
                + (f"model={m['id']} variant={m['variant']} fit={m['fit_class']} ({m['fit_basis']})\n"
                   f"estimate: {json.dumps(plan['estimate'])}" if m else "no model fits")
                + "".join(f"\nwarning: {w}" for w in plan["warnings"]) + f"\n\n{DISCLAIMER}")
        _print(args, plan, text)
        return 0 if m else 1
    except (ValueError, OSError) as exc:
        print(f"error: {exc}")
        return 2


def register(subparsers) -> None:
    parser = subparsers.add_parser("pool", help="model pool: tiers, device fit, task routing")
    parser.add_argument("--registry", default=str(REGISTRY))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--include-uncensored", action="store_true", help="also consider abliterated builds (reduced safety filtering)")
    sub = parser.add_subparsers(dest="pool_command", required=True)
    sub.add_parser("list", help="models with tier and measured speed (null when unmeasured)")
    fit = sub.add_parser("fit", help="what would run on a device profile (ESTIMATE)")
    fit.add_argument("--profile", choices=sorted(PROFILES), default="gpu-6gb")
    rt = sub.add_parser("route", help="pick a tier and model for a task")
    rt.add_argument("--task", required=True)
    rt.add_argument("--profile", choices=sorted(PROFILES), default="gpu-6gb")
    rt.add_argument("--out-tokens", type=int, default=512)
    parser.set_defaults(func=_run)
