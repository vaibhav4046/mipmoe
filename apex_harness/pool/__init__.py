"""Model pool: light/mid/heavy tiers from the registry, device fit, task routing with verifier escalation."""
from .catalog import DISCLAIMER, PROFILES, PoolModel, Profile, fit_class, load_catalog, what_runs
from .cli import register
from .router import TierController, Verdict, estimate, pick_model, route, run_with_escalation, verify_exit_code, verify_json

__all__ = [
    "DISCLAIMER", "PROFILES", "PoolModel", "Profile", "TierController", "Verdict", "estimate", "fit_class",
    "load_catalog", "pick_model", "register", "route", "run_with_escalation", "verify_exit_code", "verify_json", "what_runs",
]
