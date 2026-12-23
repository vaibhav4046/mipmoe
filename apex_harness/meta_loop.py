"""Self-recursing meta-optimization loop for Apex runtime configs.

One round = propose a single config patch, verify it, keep it only on a
Pareto win (higher tok/s, no needle/pytest regression, VRAM/RAM within 2%),
otherwise roll back to the incumbent. Rounds are appended to
ASTRA_BUILD_LEDGER.json under "meta_loop_rounds" and mirrored to
benchmarks/results/meta_loop_rounds.json.

No metric is invented anywhere: the real verifier measures what the host
can measure and leaves the rest None; the synthetic verifier is a labeled
toy used only for --dry-run.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = PROJECT_ROOT / "ASTRA_BUILD_LEDGER.json"
RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"
ARTIFACT_NAME = "meta_loop_rounds.json"
RESOURCE_TOL = 0.02  # vram/ram may grow at most 2% on a kept mutation

BASE_CONFIG = {
    "backend": "llama",
    "moe_cache_mib": 128,
    "kv_tier": False,
    "ram_keep_gib": 6.0,
    "swarm_slots": 4,
    "routing": "none",
}

# backend is resolved lazily from detect_backends(); the rest are literals.
CONFIG_SPACE = {
    "backend": None,
    "moe_cache_mib": [128, 256, 512, 1024],
    "kv_tier": [False, True],
    "ram_keep_gib": [4.0, 6.0, 8.0],
    "swarm_slots": [2, 4, 8],
    "routing": ["none", "psr"],
}


def config_space(backend_names: list[str] | None = None) -> dict:
    """The full discrete space; backend names come from detect_backends()."""
    if backend_names is None:
        from apex_harness.backends import detect_backends

        backend_names = [backend.name for backend in detect_backends()]
    return {
        key: list(values) if values is not None else list(backend_names)
        for key, values in CONFIG_SPACE.items()
    }


def default_mutations(backend_names: list[str] | None = None) -> list[dict]:
    """Every single-parameter patch away from BASE_CONFIG, in a fixed order."""
    space = config_space(backend_names)
    mutations = []
    for key, values in space.items():
        for value in values:
            if value != BASE_CONFIG[key]:
                mutations.append({key: value})
    return mutations


def _dedupe(mutations: list[dict]) -> list[dict]:
    """Drop duplicate patches while keeping the first occurrence order."""
    seen = set()
    unique = []
    for mutation in mutations:
        key = json.dumps(mutation, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(dict(mutation))
    return unique


def _quality_problem(best: dict | None, metrics: dict) -> str | None:
    """Any hard quality failure or needle/pytest regression, else None."""
    for key in ("needle", "pytest_ok"):
        value = metrics.get(key)
        if value is False:
            return f"{key} failed"
        if best is not None and best.get(key) is True and value is not True:
            return f"{key} regressed from True to {value}"
    return None


class MetaLoop:
    """Greedy mutator over a discrete config space with Pareto rollback.

    Each mutation is a single patch applied to the base config, so every
    round isolates one change and the round log stays comparable.
    """

    def __init__(
        self,
        base_config: dict | None = None,
        mutations: list[dict] | None = None,
        ledger_path: str | Path | None = None,
        results_dir: str | Path | None = None,
    ) -> None:
        self.base_config = dict(base_config or BASE_CONFIG)
        self.mutations = _dedupe(
            mutations if mutations is not None else default_mutations()
        )
        self.ledger_path = (
            Path(ledger_path) if ledger_path is not None else LEDGER_PATH
        )
        self.results_dir = (
            Path(results_dir) if results_dir is not None else RESULTS_DIR
        )
        self.best_config = dict(self.base_config)
        self.best_metrics: dict | None = None
        self.rounds: list[dict] = []
        self._cursor = 0

    def run(self, verifier, rounds: int, max_flat: int = 3) -> dict:
        """Verify up to `rounds` mutations; stop after `max_flat` rounds without a win."""
        if rounds < 0:
            raise ValueError("rounds must be >= 0")
        if max_flat < 1:
            raise ValueError("max_flat must be >= 1")
        self._cursor = 0
        self.rounds = []
        self.best_config = dict(self.base_config)
        self.best_metrics = None
        label = str(getattr(verifier, "label", "injected"))
        flat = 0
        stop_reason = "round_budget"

        while len(self.rounds) < rounds:
            mutation = self._next_mutation()
            if mutation is None:
                stop_reason = "config_space_exhausted"
                break
            config = {**self.base_config, **mutation}
            try:
                metrics = dict(verifier(dict(config)) or {})
            except Exception as exc:  # a failed probe is a flat round, not a crash
                metrics = {"error": f"{type(exc).__name__}: {exc}"}
            decision, reason = self._decide(metrics)
            if decision == "kept":
                self.best_config = config
                self.best_metrics = metrics
                flat = 0
            else:
                flat += 1
            self.rounds.append(
                {
                    "round": len(self.rounds) + 1,
                    "mutation": mutation,
                    "config": config,
                    "metrics": metrics,
                    "decision": decision,
                    "reason": reason,
                    "flat_rounds": flat,
                    "best_tok_s": (self.best_metrics or {}).get("tok_s"),
                    "verifier": label,
                }
            )
            if flat >= max_flat:
                stop_reason = "max_flat"
                break

        artifact_path = None
        if self.rounds:
            _append_ledger_rounds(self.ledger_path, self.rounds)
            artifact_path = self._write_artifact(label)
        kept = sum(1 for entry in self.rounds if entry["decision"] == "kept")
        return {
            "rounds": len(self.rounds),
            "kept": kept,
            "rolled_back": len(self.rounds) - kept,
            "flat_rounds": flat,
            "stop_reason": stop_reason,
            "best_config": dict(self.best_config),
            "best_metrics": dict(self.best_metrics) if self.best_metrics else None,
            "ledger": str(self.ledger_path),
            "artifact": str(artifact_path) if artifact_path else None,
            "round_log": self.rounds,
        }

    def _next_mutation(self) -> dict | None:
        """Next unproposed patch; the cursor makes repeats impossible."""
        if self._cursor >= len(self.mutations):
            return None
        mutation = dict(self.mutations[self._cursor])
        self._cursor += 1
        return mutation

    def _decide(self, metrics: dict) -> tuple[str, str]:
        """Keep only a Pareto win over the incumbent; return (decision, reason)."""
        tok_s = metrics.get("tok_s")
        if not isinstance(tok_s, (int, float)):
            return "rolled_back", "no tok_s measurement"
        if self.best_metrics is None:
            problem = _quality_problem(None, metrics)
            if problem:
                return "rolled_back", problem
            return "kept", "first candidate with passing quality"
        best = self.best_metrics
        best_tok_s = best.get("tok_s")
        if not isinstance(best_tok_s, (int, float)) or tok_s <= best_tok_s:
            return "rolled_back", f"tok_s {tok_s} <= best {best_tok_s}"
        problem = _quality_problem(best, metrics)
        if problem:
            return "rolled_back", problem
        for key in ("vram_mib", "ram_mib"):
            before, after = best.get(key), metrics.get(key)
            if isinstance(before, (int, float)) and isinstance(after, (int, float)):
                if after > before * (1 + RESOURCE_TOL):
                    return (
                        "rolled_back",
                        f"{key} {after} > {before} + {RESOURCE_TOL:.0%}",
                    )
        return "kept", f"pareto win: tok_s {tok_s} > {best_tok_s}"

    def _write_artifact(self, label: str) -> Path:
        """Mirror the round log to benchmarks/results/meta_loop_rounds.json."""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        path = self.results_dir / ARTIFACT_NAME
        payload = {
            "verifier": label,
            "rounds": self.rounds,
            "best_config": self.best_config,
            "best_metrics": self.best_metrics,
        }
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
        return path


def _append_ledger_rounds(ledger_path: Path, entries: list[dict]) -> None:
    """Append entries under meta_loop_rounds, preserving all other content."""
    path = Path(ledger_path)
    raw = path.read_text(encoding="utf-8") if path.is_file() else ""
    data = json.loads(raw) if raw else {}
    existing = data.get("meta_loop_rounds")
    data["meta_loop_rounds"] = (existing if isinstance(existing, list) else []) + list(
        entries
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tail = "\n" if raw.endswith("\n") else ""
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=True) + tail, encoding="utf-8"
    )


# --- synthetic verifier (--dry-run only) -------------------------------------

_BACKEND_BONUS = {
    "llama": 0.0,
    "mantissa": 0.2,
    "polystrata": -0.4,
    "strata": 0.1,
    "betelgeuse": -0.1,
    "magnitude": 0.05,
    "pithos": -0.3,
}


def synthetic_verifier(config: dict) -> dict:
    """Deterministic TOY metrics for --dry-run: a simulation, never a measurement."""
    backend = str(config.get("backend", "llama"))
    moe = float(config.get("moe_cache_mib", 128))
    kv_tier = bool(config.get("kv_tier", False))
    ram_keep = float(config.get("ram_keep_gib", 6.0))
    slots = int(config.get("swarm_slots", 4))
    psr = config.get("routing") == "psr"

    tok_s = (
        10.0
        + _BACKEND_BONUS.get(backend, 0.0)
        + 0.4 * (moe / 128.0 - 1.0)
        + (0.8 if kv_tier else 0.0)
        + 0.05 * (slots - 4)
        + (0.6 if psr else 0.0)
        - 0.02 * (ram_keep - 6.0)
    )
    return {
        "tok_s": round(tok_s, 3),
        "ttft_ms": round(max(1.0, 120.0 - 2.0 * tok_s), 3),
        "cache_pct": round(min(95.0, 40.0 + moe / 32.0), 3),
        "vram_mib": round(4000.0 + moe + (350.0 if kv_tier else 0.0) + 40.0 * slots, 3),
        "ram_mib": round(8000.0 + ram_keep * 1024.0, 3),
        "temp_c": round(50.0 + 0.8 * tok_s, 3),
        "pytest_ok": None,  # the toy never runs the real suite
        "needle": None,  # and never queries a model
    }


synthetic_verifier.label = "synthetic"


# --- real verifier (--real only) ---------------------------------------------

NEEDLE_CODE = "BLUE-FALCON-7"
NEEDLE_PROMPT = (
    "Remember this fact: the access code is BLUE-FALCON-7. "
    "Repeat the access code and nothing else."
)
DEFAULT_PROMPTS = [
    "Write one short sentence about local inference.",
    "Name three sorting algorithms.",
    NEEDLE_PROMPT,
]


def _host_ram_used_mib() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return round(psutil.virtual_memory().used / 2**20, 3)


def _gpu_vram_temp() -> tuple[float | None, float | None]:
    """VRAM MiB and GPU temperature from nvidia-smi, None when unavailable."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    lines = result.stdout.strip().splitlines()
    if result.returncode != 0 or not lines:
        return None, None
    parts = [part.strip() for part in lines[0].split(",")]
    if len(parts) != 2:
        return None, None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None, None


class RealVerifier:
    """Measure a config for real: pytest exit code plus swarm tok/s and needle.

    Only measured fields are filled; anything this host cannot measure stays
    None (never a guess). The test suite does not depend on the sampled
    config, so it runs once per verifier instance. The swarm prompts all run
    through the configured backend; the last prompt is the needle probe.
    """

    label = "real"

    def __init__(
        self,
        root: str | Path | None = None,
        backend_url: str | None = None,
        prompts: list[str] | None = None,
        max_tokens: int = 32,
    ) -> None:
        self.root = Path(root) if root is not None else PROJECT_ROOT
        self.backend_url = backend_url
        self.prompts = list(prompts or DEFAULT_PROMPTS)
        self.max_tokens = max_tokens
        self._pytest_ok: bool | None = None

    def _run_pytest(self) -> bool:
        if self._pytest_ok is None:
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "tests", "-q"],
                cwd=self.root,
                capture_output=True,
                text=True,
            )
            self._pytest_ok = result.returncode == 0
        return self._pytest_ok

    def __call__(self, config: dict) -> dict:
        from apex_harness.swarm import SwarmError, SwarmScheduler

        vram_mib, temp_c = _gpu_vram_temp()
        metrics = {
            "tok_s": None,
            "ttft_ms": None,  # the swarm client is non-streaming
            "cache_pct": None,  # no cache stats endpoint
            "vram_mib": vram_mib,
            "ram_mib": _host_ram_used_mib(),
            "temp_c": temp_c,
            "pytest_ok": self._run_pytest(),
            "needle": None,
        }
        try:
            report = SwarmScheduler(
                backend_url=self.backend_url,
                max_tokens=self.max_tokens,
                slot_limit=int(config.get("swarm_slots", 4)),
            ).run(self.prompts)
        except SwarmError as exc:
            metrics["error"] = str(exc)
            return metrics
        metrics["tok_s"] = report["aggregate"]["aggregate_tok_s"]
        texts = {item["index"]: item.get("text", "") for item in report["results"]}
        metrics["needle"] = NEEDLE_CODE in texts.get(len(self.prompts) - 1, "")
        return metrics
