"""Outer Meta-Harness loop for MipMoE (arXiv:2603.28052 applied to this repo).

One round:
  1. read every prior raw trace with plain file reads (no summaries)
  2. write hypothesis.md citing exact trace lines (file:line + verbatim text)
  3. propose k candidates by mutating configs drawn from the whole frontier
     (no rigid parent rule: any frontier member can be a parent)
  4. validate, evaluate on the search set, rebuild the Pareto frontier
  5. append the round to ASTRA_BUILD_LEDGER.json under "meta_harness_rounds"

A round with no new frontier member is flat; the loop stops after --flat-stop
flat rounds. A candidate that fails validation or crashes the evaluation is
rolled back (moved to <run>/rolled_back/ with its reason, never deleted).

--dry-run starts a deterministic mock OpenAI backend in-process so the loop can
be exercised without the model; its metrics are labeled "mock" and are never a
measurement of the real system.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from meta_harness.eval.validator import CONFIG_SPACE
from meta_harness.pareto_frontier import BRANCH_ORDERS as BRANCH_ORDERS_FOR
from meta_harness.pareto_frontier import MINIMIZE, OBJECTIVES, build_frontier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HARNESS_ROOT = PROJECT_ROOT / "meta_harness"
LEDGER_PATH = PROJECT_ROOT / "ASTRA_BUILD_LEDGER.json"
CANDIDATES_DIR = HARNESS_ROOT / "candidates"
BASELINE_NAME = "cand_0000_baseline"
DEFAULT_BACKEND_URL = "http://127.0.0.1:8088"

K = 2
FLAT_STOP = 3
MAX_MUTATIONS = 2
SEED = 0
METRIC_KEYS = OBJECTIVES + ("gate_pass",)


# --- candidate population ----------------------------------------------------


def load_config(candidate_dir: str | Path) -> dict:
    return json.loads((Path(candidate_dir) / "config.json").read_text(encoding="utf-8"))


def _needs_eval(candidate: Path) -> bool:
    if not (candidate / "config.json").is_file():
        return False
    metrics_path = candidate / "metrics.json"
    if not metrics_path.is_file():
        return True
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except ValueError:
        return True
    return metrics.get("verifier") in (None, "not_evaluated")


def _ensure_baseline(candidates_dir: Path) -> None:
    """Seed the population from the committed baseline when it is empty."""
    if any((path / "config.json").is_file() for path in Path(candidates_dir).iterdir() if path.is_dir()):
        return
    source = CANDIDATES_DIR / BASELINE_NAME
    if not (source / "config.json").is_file():
        raise FileNotFoundError(f"baseline candidate not found: {source}")
    target = Path(candidates_dir) / BASELINE_NAME
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "harness.py", target / "harness.py")
    shutil.copyfile(source / "config.json", target / "config.json")


def _next_index(candidates_dir: Path) -> int:
    indexes = [
        int(match.group(1))
        for path in Path(candidates_dir).iterdir()
        if path.is_dir() and (match := re.match(r"cand_(\d+)", path.name))
    ]
    return max(indexes, default=-1) + 1


def copy_harness(parent_dir: Path, target_dir: Path) -> None:
    shutil.copyfile(Path(parent_dir) / "harness.py", Path(target_dir) / "harness.py")


def create_candidate(candidates_dir: Path, proposal: dict) -> Path:
    """Materialize one proposal: parent harness + mutated config."""
    tag = "_".join(f"{key}-{proposal['config'][key]}" for key in sorted(proposal["mutation"]))
    tag = re.sub(r"[^A-Za-z0-9_.=-]+", "-", tag)
    candidate_dir = Path(candidates_dir) / f"cand_{_next_index(candidates_dir):04d}_{tag}"
    candidate_dir.mkdir(parents=True)
    copy_harness(Path(candidates_dir) / proposal["parent"], candidate_dir)
    (candidate_dir / "config.json").write_text(
        json.dumps(proposal["config"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return candidate_dir


def propose(candidates_dir: Path, pareto: dict, k: int = K, rng: random.Random | None = None) -> list[dict]:
    """Propose k config mutants from the whole frontier (never one fixed parent)."""
    rng = rng or random.Random(SEED)
    candidates = [path for path in sorted(Path(candidates_dir).iterdir()) if (path / "config.json").is_file()]
    frontier = [item["candidate"] for item in pareto.get("frontier") or []]
    pool = [name for name in frontier if (Path(candidates_dir) / name).is_dir()]
    if not pool:
        pool = [path.name for path in candidates]
    if not pool:
        return []
    existing = set()
    for path in candidates:
        try:
            existing.add(json.dumps(load_config(path), sort_keys=True))
        except (OSError, ValueError):
            continue
    proposals = []
    attempts = 0
    while len(proposals) < k and attempts < 200:
        attempts += 1
        parent = rng.choice(pool)
        parent_config = load_config(Path(candidates_dir) / parent)
        keys = sorted(
            key for key in CONFIG_SPACE if any(value != parent_config.get(key) for value in CONFIG_SPACE[key])
        )
        if not keys:
            continue
        mutation = {}
        for key in rng.sample(keys, rng.randint(1, min(MAX_MUTATIONS, len(keys)))):
            mutation[key] = rng.choice([value for value in CONFIG_SPACE[key] if value != parent_config.get(key)])
        config = {**parent_config, **mutation}
        signature = json.dumps(config, sort_keys=True)
        if signature in existing:
            continue
        existing.add(signature)
        proposals.append({"parent": parent, "mutation": mutation, "config": config})
    return proposals


# --- raw trace access --------------------------------------------------------


def read_traces(candidates_dir: Path, limit: int = 60) -> list[tuple[Path, int, str]]:
    """Plain file reads over every raw trace; returns (path, line number, text)."""
    lines = []
    for path in sorted(Path(candidates_dir).glob("*/traces/task_*.jsonl")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if line.strip():
                lines.append((path, number, line))
    return lines[-limit:]


def _display_path(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except (OSError, ValueError):
        return str(path).replace("\\", "/")


def _clip(line: str, limit: int = 2000) -> str:
    return line if len(line) <= limit else line[:limit] + "...<clipped>"


def write_hypothesis(
    run_dir: Path,
    round_number: int,
    traces: list[tuple[Path, int, str]],
    proposals: list[dict],
    path: Path | None = None,
) -> Path:
    """Write hypothesis.md that quotes exact raw trace lines with file:line."""
    path = Path(path) if path is not None else Path(run_dir) / f"round_{round_number:03d}" / "hypothesis.md"
    path.parent.mkdir(parents=True, exist_ok=True)

    finals, requests = [], []
    for trace_path, line_no, line in traces:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("kind") == "final":
            finals.append((trace_path, line_no, line, entry))
        elif entry.get("kind") == "request":
            requests.append((trace_path, line_no, line, entry))

    failures = [item for item in finals if item[3].get("passed") is False]
    cited = failures[:3] if failures else finals[-2:]
    if not cited:
        cited = traces[-3:]

    lines = [
        f"# Round {round_number} hypothesis",
        "",
        f"Read {len(traces)} raw trace lines from the filesystem with plain file reads (no summaries).",
        "",
        "## Cited raw evidence",
    ]
    for trace_path, line_no, line, _entry in cited:
        lines.extend(
            [
                f"- `{_display_path(trace_path)}:{line_no}`",
                "  ```json",
                f"  {_clip(line)}",
                "  ```",
            ]
        )
    lines.extend(["", "## Diagnosis"])
    if failures:
        for trace_path, line_no, _line, entry in failures[:3]:
            expected = (entry.get("grader") or {}).get("expected")
            lines.append(
                f"- Task `{entry.get('task_id')}` failed: answer `{entry.get('answer')!r}` "
                f"vs expected `{expected!r}` (raw line {line_no} of `{_display_path(trace_path)}`)."
            )
        lines.append(
            "- The harness is losing the exact answer format; keep prompts explicit and raise max_tokens before widening the swarm."
        )
    elif finals:
        lines.append(
            f"- All {len(finals)} graded tasks passed in the traces read so far, so the next proposals trade context cost against throughput."
        )
        lines.append(f"- {len(requests)} raw request lines were available for context accounting.")
    else:
        lines.append("- No evaluated traces exist yet; this round only establishes the baseline.")
    lines.extend(["", "## Proposal (parents come from the whole frontier)"])
    for proposal in proposals:
        mutation = ", ".join(f"`{key}={value}`" for key, value in sorted(proposal["mutation"].items()))
        lines.append(
            f"- From `{proposal['parent']}`: {mutation} -> `{json.dumps(proposal['config'], sort_keys=True)}`."
        )
    if not proposals:
        lines.append("- Config space exhausted: no new candidate can be proposed.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --- validate / evaluate / roll back ------------------------------------------


def _subprocess_env() -> dict:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(PROJECT_ROOT) + (os.pathsep + existing if existing else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # keep candidate dirs free of __pycache__
    return env


def _run(cmd: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_subprocess_env(),
    )


def _tail(output: str, limit: int = 400) -> str:
    text = " ".join((output or "").split())
    return text[-limit:]


def validate_subprocess(candidate_dir: Path) -> tuple[int, str]:
    result = _run([sys.executable, "-m", "meta_harness.eval.validator", str(candidate_dir)], timeout=120)
    return result.returncode, result.stdout + result.stderr


def eval_subprocess(candidate_dir: Path, backend_url: str, cached_gates: bool = False) -> tuple[int, str]:
    result = _run(
        [
            sys.executable,
            "-m",
            "meta_harness.eval.run_eval",
            "--candidate",
            str(candidate_dir),
            "--backend-url",
            backend_url,
            *(["--cached-gates"] if cached_gates else []),
        ]
    )
    return result.returncode, result.stdout + result.stderr


def rollback(candidate_dir: Path, run_dir: Path, reason: str) -> Path:
    """Move a failed candidate out of the population, keeping its evidence."""
    target_dir = Path(run_dir) / "rolled_back"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / Path(candidate_dir).name
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(candidate_dir), str(target))
    (target / "ROLLBACK_REASON.txt").write_text(reason + "\n", encoding="utf-8")
    return target


def process_proposal(candidate_dir: Path, backend_url: str, run_dir: Path) -> tuple[str, str]:
    """Validate then evaluate one candidate; roll it back on any failure."""
    code, output = validate_subprocess(candidate_dir)
    if code != 0:
        reason = f"validator rejected: {_tail(output)}"
        rollback(candidate_dir, run_dir, reason)
        return "rolled_back", reason
    code, output = eval_subprocess(candidate_dir, backend_url)
    if code != 0:
        reason = f"eval crashed (exit {code}): {_tail(output)}"
        rollback(candidate_dir, run_dir, reason)
        return "rolled_back", reason
    return "kept", "evaluated"


def round_improved(before_names: set[str], pareto: dict) -> bool:
    """A round improved when a candidate new to the frontier appears."""
    after = {item["candidate"] for item in pareto["frontier"]}
    return bool(after - before_names)


# --- ledger ------------------------------------------------------------------


def append_ledger(ledger_path: Path, entries: list[dict]) -> None:
    """Append entries under meta_harness_rounds, preserving all other content."""
    path = Path(ledger_path)
    raw = path.read_text(encoding="utf-8") if path.is_file() else ""
    data = json.loads(raw) if raw.strip() else {}
    existing = data.get("meta_harness_rounds")
    data["meta_harness_rounds"] = (existing if isinstance(existing, list) else []) + list(entries)
    path.parent.mkdir(parents=True, exist_ok=True)
    tail = "\n" if raw.endswith("\n") else ""
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + tail, encoding="utf-8")


# --- dry-run mock backend ----------------------------------------------------


def mock_answer(prompt: str, max_tokens: int | None = None) -> str:
    """Solve the dry-run tasks with plain parsing. A toy, never a model."""
    answer = ""
    snippet = re.search(r"SNIPPET:\s*\n(.*?)\nEND SNIPPET", prompt, re.S)
    if snippet and "5th" in prompt:
        lines = snippet.group(1).splitlines()
        answer = lines[4].strip() if len(lines) >= 5 else ""
    string = re.search(r"STRING: (\S+)", prompt)
    needle = re.search(r"occurrences of '([^']+)'", prompt)
    if string and needle:
        answer = str(string.group(1).count(needle.group(1)))
    lowered = prompt.lower()
    if "off by one" in lowered or "off-by-one" in lowered:
        answer = "xs[-1]"
    if max_tokens is not None:
        answer = answer[: int(max_tokens) * 4]
    return answer


class _MockHandler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # keep dry-run output clean
        pass

    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        if self.path == "/health":
            self._send({"status": "ok", "mock": True})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        if not self.path.endswith("/v1/chat/completions"):
            self._send({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        messages = body.get("messages") or []
        prompt = "\n".join(str(message.get("content") or "") for message in messages if message.get("role") == "user")
        answer = mock_answer(prompt, body.get("max_tokens"))
        time.sleep(0.002)  # keep wall time > 0 so tokens/s is defined
        prompt_tokens = max(1, len(prompt) // 4)
        completion_tokens = max(1, len(answer) // 4)
        self._send(
            {
                "id": "mock-1",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "mock"),
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )


class MockBackend:
    """Deterministic toy OpenAI backend for --dry-run. Never a measurement."""

    def __init__(self) -> None:
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "MockBackend":
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)


# --- the loop ----------------------------------------------------------------


def _default_run_dir(dry_run: bool) -> Path:
    if dry_run:
        return HARNESS_ROOT / "runs" / f"dry_run_{time.strftime('%Y%m%d_%H%M%S')}"
    return HARNESS_ROOT


def run(
    rounds: int = 3,
    k: int = K,
    flat_stop: int = FLAT_STOP,
    dry_run: bool = False,
    workdir: str | Path | None = None,
    ledger_path: str | Path | None = None,
    backend_url: str | None = None,
) -> dict:
    """Run the outer loop and return a summary (round log included)."""
    if rounds < 0:
        raise ValueError("rounds must be >= 0")
    if flat_stop < 1:
        raise ValueError("flat_stop must be >= 1")
    run_dir = Path(workdir) if workdir is not None else _default_run_dir(dry_run)
    candidates_dir = run_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    ledger = Path(ledger_path) if ledger_path is not None else LEDGER_PATH
    _ensure_baseline(candidates_dir)

    mock = None
    if dry_run and backend_url is None:
        mock = MockBackend().start()
        backend_url = mock.url
    if backend_url is None:
        backend_url = os.environ.get("MIPMOE_BACKEND_URL", DEFAULT_BACKEND_URL)
    backend_url = backend_url.rstrip("/")

    round_log: list[dict] = []
    flat = 0
    stop_reason = "round_budget"
    pareto = build_frontier(candidates_dir)
    try:
        # Initial population: evaluate anything that has no measured metrics yet.
        for candidate in sorted(candidates_dir.iterdir()):
            if candidate.is_dir() and _needs_eval(candidate):
                code, output = eval_subprocess(candidate, backend_url)
                if code != 0:
                    rollback(candidate, run_dir, f"initial eval crashed (exit {code}): {_tail(output)}")
        pareto = build_frontier(candidates_dir)
        _write_pareto(run_dir, pareto)

        for round_number in range(1, rounds + 1):
            traces = read_traces(candidates_dir)
            before_names = {item["candidate"] for item in pareto["frontier"]}
            proposals = propose(candidates_dir, pareto, k=k)
            hypothesis = write_hypothesis(run_dir, round_number, traces, proposals)
            entry = {
                "round": round_number,
                "run_dir": _display_path(run_dir),
                "hypothesis": _display_path(hypothesis),
                "proposed": proposals,
                "rolled_back": [],
                "metrics": {},
                "frontier": [],
                "flat_rounds": flat,
                "decision": "flat",
            }
            for proposal in proposals:
                candidate_dir = create_candidate(candidates_dir, proposal)
                status, reason = process_proposal(candidate_dir, backend_url, run_dir)
                if status == "rolled_back":
                    entry["rolled_back"].append({"candidate": candidate_dir.name, "reason": reason})
                else:
                    metrics = json.loads((candidate_dir / "metrics.json").read_text(encoding="utf-8"))
                    entry["metrics"][candidate_dir.name] = {
                        key: metrics.get(key) for key in METRIC_KEYS
                    }
            pareto = build_frontier(candidates_dir)
            _write_pareto(run_dir, pareto)
            entry["frontier"] = [item["candidate"] for item in pareto["frontier"]]
            if round_improved(before_names, pareto):
                flat = 0
                entry["decision"] = "improved"
            else:
                flat += 1
            entry["flat_rounds"] = flat
            round_log.append(entry)
            append_ledger(ledger, [entry])
            if flat >= flat_stop:
                stop_reason = "max_flat"
                break
    finally:
        if mock is not None:
            mock.stop()

    return {
        "run_dir": str(run_dir),
        "rounds": len(round_log),
        "flat_rounds": flat,
        "stop_reason": stop_reason,
        "frontier": [item["candidate"] for item in pareto["frontier"]],
        "round_log": round_log,
    }


def _write_pareto(run_dir: Path, pareto: dict) -> Path:
    path = Path(run_dir) / "pareto.json"
    path.write_text(json.dumps(pareto, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return path


# --- 7-stage branch rounds ---------------------------------------------------
# Frame, Observe, Define, Design, Run, Analyze, Evolve, one JSON record per
# (round, branch) at <run_dir>/round_NNN/<branch>/stages.json. Branch rounds
# change ONE knob (edit budget), are judged on medians of >=3 runs against a
# +/-20% host-noise band, and roll every non-improvement back.

STAGES = ("frame", "observe", "define", "design", "run", "analyze", "evolve")
BRANCH_PROBES = {
    "coding_long_horizon": "Fix this bug in src/app.py:\n```python\ndef last(xs):\n    return xs[len(xs)]\n```\nWrite the diff.",
    "research_1m_retrieval": "Survey the literature in the attached document and cite where each claim appears. What does it conclude?",
    "chat_fast_tools": "Hi, what is 7 times 8?",
}
# Single-knob edit order per branch (first untried value wins).
BRANCH_KNOB_ORDER = {
    "coding_long_horizon": ("max_tokens", "routing", "pager_budget_tokens", "backend", "swarm_slots"),
    "research_1m_retrieval": ("pager_budget_tokens", "routing", "swarm_slots", "backend", "max_tokens"),
    "chat_fast_tools": ("max_tokens", "swarm_slots", "backend", "pager_budget_tokens", "routing"),
}
NOISE_BAND = 0.20          # host run-to-run variance (CLAUDE.md honesty law)
EDIT_BUDGET = 1            # knob changes per candidate per round
REPEATS = 3                # evals per candidate; medians are compared
MIN_FREE_RAM_GIB = 6.5     # free RAM needed before a real server is started (changed from 8.0 on lead's call; RSS includes reclaimable mapped pages)
ABORT_MIN_AVAIL_GIB = 1.0  # live abort: available RAM during a run
ABORT_CODE = -9
RAM_GATE_GIB = 13.0
TEMP_GATE_C = 82.0
RATE_KEYS = ("task_pass_rate", "single_stream_tok_s", "swarm_aggregate_tok_s")


def host_snapshot() -> dict:
    """Free RAM, pagefile use and GPU memory/temperature right now (None when unavailable)."""
    snap = {"free_ram_gib": None, "pagefile_used_mib": None, "gpu_mem_mib": None, "gpu_temp_c": None}
    try:
        import psutil

        snap["free_ram_gib"] = round(psutil.virtual_memory().available / 2**30, 3)
        snap["pagefile_used_mib"] = round(psutil.swap_memory().used / 2**20, 1)
    except Exception:  # noqa: BLE001 - psutil is optional; None means unmeasured
        pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip().splitlines()[0]
        mem, temp = (float(part) for part in out.split(","))
        snap["gpu_mem_mib"], snap["gpu_temp_c"] = mem, temp
    except Exception:  # noqa: BLE001 - no nvidia-smi: leave None
        pass
    return snap


def preflight_block(snapshot: dict, min_free_ram_gib: float = MIN_FREE_RAM_GIB, server_up: bool = False) -> str | None:
    """Reason the real server must not be started now, or None. Unmeasured RAM blocks too.

    server_up: the backend is already loaded, so the start floor and the GPU-idle check no longer apply;
    only the live abort floor does."""
    if server_up:
        min_free_ram_gib = min(min_free_ram_gib, ABORT_MIN_AVAIL_GIB)
    free = snapshot.get("free_ram_gib")
    if free is None:
        return "BLOCKED: free RAM could not be measured"
    if free < min_free_ram_gib:
        return f"BLOCKED: free RAM {free:.2f} GiB < {min_free_ram_gib:g} GiB floor for a real server"
    mem = snapshot.get("gpu_mem_mib")
    if not server_up and mem is not None and mem > 256:
        return f"BLOCKED: GPU memory in use {mem:.0f} MiB (benchmarks need ~0 MiB)"
    return None


def median_metrics(runs: list[dict]) -> dict:
    """Per-objective medians over measured runs (None when no run measured it)."""
    out = {}
    for key in OBJECTIVES:
        values = [run[key] for run in runs if isinstance(run.get(key), (int, float))]
        out[key] = round(statistics.median(values), 4) if values else None
    return out


def compare_metrics(candidate: dict, parent: dict, band: float = NOISE_BAND) -> dict:
    """Classify each objective against the noise band; relative change vs the parent median."""
    result = {}
    for key in OBJECTIVES:
        new, old = candidate.get(key), parent.get(key)
        if new is None or old is None:
            result[key] = {"status": "unmeasured", "delta_pct": None}
            continue
        better_high = key not in MINIMIZE
        delta = (new - old) / abs(old) * 100 if old else (0.0 if new == old else float("inf"))
        gain = delta if better_high else -delta
        if key == "task_pass_rate":  # absolute: any fall is a regression, no noise excuse
            status = "improved" if new > old else "regressed" if new < old else "within_noise"
        else:
            status = "improved" if gain > band * 100 else "regressed" if gain < -band * 100 else "within_noise"
        result[key] = {"status": status, "delta_pct": round(delta, 2), "candidate": new, "parent": old}
    return result


def verdict(comparison: dict, gates_ok: bool) -> str:
    states = [item["status"] for item in comparison.values()]
    if not gates_ok or "regressed" in states:
        return "regressed"
    return "improved" if "improved" in states else "within_noise"


def _next_round(run_dir: Path) -> int:
    numbers = [int(m.group(1)) for p in Path(run_dir).glob("round_*") if (m := re.fullmatch(r"round_(\d+)", p.name))]
    return max(numbers, default=0) + 1


def propose_for_branch(branch: str, parent: str, candidates_dir: Path, observed: dict) -> dict | None:
    """One hypothesis-driven single-knob edit; None when this branch's neighbourhood is exhausted."""
    parent_cfg = load_config(Path(candidates_dir) / parent)
    existing = set()
    for path in Path(candidates_dir).iterdir():
        if (path / "config.json").is_file():
            existing.add(json.dumps(load_config(path), sort_keys=True))
    truncated = observed["truncated_requests"]
    for knob in BRANCH_KNOB_ORDER[branch]:
        for value in CONFIG_SPACE[knob]:
            if value == parent_cfg.get(knob):
                continue
            if knob == "max_tokens" and (value > parent_cfg.get(knob, 0)) != bool(truncated):
                continue  # evidence picks the direction: truncation -> raise the cap, otherwise lower it
            config = {**parent_cfg, knob: value}
            if json.dumps(config, sort_keys=True) in existing:
                continue
            reason = f"{knob} {parent_cfg.get(knob)} -> {value}"
            if knob == "max_tokens" and truncated and value > parent_cfg.get(knob, 0):
                hyp = (f"{truncated} request(s) in the parent's raw traces stopped at the max_tokens cap, "
                       f"so raising it should keep pass rate while costing wall time ({reason}).")
                pred = "task_pass_rate does not fall; single_stream_tok_s within +/-20%."
            elif knob == "max_tokens":
                hyp = f"No request in the parent's raw traces reached the cap, so a smaller cap may trim decode time ({reason})."
                pred = "single_stream_tok_s improves or stays within noise; task_pass_rate does not fall."
            else:
                hyp = f"{reason} changes the context/engine cost for the {branch} workload."
                pred = "mean_context_tokens or throughput moves beyond +/-20%; task_pass_rate does not fall."
            return {"parent": parent, "mutation": {knob: value}, "config": config,
                    "hypothesis": hyp, "prediction": pred}
    return None


def observe_traces(candidates_dir: Path, parent: str) -> tuple[list, dict]:
    """Read every raw trace line of the parent in full (no summarizing) and count what they show."""
    parent_dir = Path(candidates_dir) / parent
    lines = read_traces(Path(candidates_dir), limit=10**9)
    own = [item for item in lines if parent_dir in item[0].parents]
    truncated = failed = requests = 0
    for _path, _no, raw in own:
        try:
            entry = json.loads(raw)
        except ValueError:
            continue
        if entry.get("kind") == "final" and entry.get("passed") is False:
            failed += 1
        if entry.get("kind") == "request":
            requests += 1
            cap = (load_config(parent_dir).get("max_tokens") or 0)
            if cap and (entry.get("completion_tokens") or 0) >= cap:
                truncated += 1
    files = sorted({_display_path(item[0]) for item in own})
    return lines, {"parent": parent, "trace_files": files, "trace_lines_read": len(own),
                   "all_trace_lines_read": len(lines), "request_lines": requests,
                   "failed_tasks": failed, "truncated_requests": truncated}


def eval_guarded(candidate: Path, backend_url: str, cached_gates: bool = False, *, guard: dict | None = None,
                 poll_s: float = 3.0, snapshot=host_snapshot) -> tuple[int, str]:
    """run_eval with live safety aborts: pagefile growth, available RAM < 1 GiB, GPU temp > 82 C.

    Kills the eval and returns (ABORT_CODE, "ABORTED: ...") with the numbers; `guard` accumulates min/max."""
    guard = guard if guard is not None else {}
    base = snapshot()
    guard.setdefault("min_avail_gib", base.get("free_ram_gib"))
    guard.setdefault("max_temp_c", base.get("gpu_temp_c"))
    guard["pagefile_base_mib"] = base.get("pagefile_used_mib")
    guard.setdefault("max_pagefile_delta_mib", 0.0)
    cmd = [sys.executable, "-m", "meta_harness.eval.run_eval", "--candidate", str(candidate), "--backend-url", backend_url,
           *(["--cached-gates"] if cached_gates else [])]
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env=_subprocess_env())
    reason = None
    while True:
        try:
            out, _ = proc.communicate(timeout=poll_s)
            break
        except subprocess.TimeoutExpired:
            pass
        now = snapshot()
        free, temp, pf = now.get("free_ram_gib"), now.get("gpu_temp_c"), now.get("pagefile_used_mib")
        if free is not None:
            guard["min_avail_gib"] = min(guard["min_avail_gib"] if guard["min_avail_gib"] is not None else free, free)
        if temp is not None:
            guard["max_temp_c"] = max(guard["max_temp_c"] if guard["max_temp_c"] is not None else temp, temp)
        if pf is not None and base.get("pagefile_used_mib") is not None:
            delta = round(pf - base["pagefile_used_mib"], 1)
            guard["max_pagefile_delta_mib"] = max(guard["max_pagefile_delta_mib"], delta)
            if delta >= 1.0:
                reason = f"pagefile grew {delta} MiB (>0)"
        if free is not None and free < ABORT_MIN_AVAIL_GIB:
            reason = f"available RAM {free:.2f} GiB < {ABORT_MIN_AVAIL_GIB:g} GiB"
        if temp is not None and temp > TEMP_GATE_C:
            reason = f"GPU temp {temp:.0f} C > {TEMP_GATE_C:g} C"
        if reason:
            proc.kill()
            proc.communicate()
            guard["abort_reason"] = reason
            return ABORT_CODE, f"ABORTED: {reason}"
    return proc.returncode, out or ""


def eval_repeated(candidate: Path, backend_url: str, repeats: int, cached_gates: bool,
                  evaluator=eval_subprocess) -> tuple[list[dict], str | None]:
    """Run run_eval `repeats` times; keep each run's metrics. Returns (runs, error)."""
    runs = []
    for index in range(repeats):
        code, output = evaluator(candidate, backend_url, cached_gates)
        if code != 0:
            return runs, f"eval crashed (exit {code}) on run {index + 1}: {_tail(output)}"
        metrics = json.loads((candidate / "metrics.json").read_text(encoding="utf-8"))
        (candidate / f"metrics_run_{index + 1}.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        runs.append(metrics)
    return runs, None


def aggregate_runs(candidate: Path, runs: list[dict]) -> dict:
    """Rewrite metrics.json as medians over runs; peak RAM/temp are maxima; gates re-evaluated on the peaks."""
    merged = dict(runs[-1])
    merged.update(median_metrics(runs))
    merged["n_runs"] = len(runs)
    merged["aggregate"] = "median_of_n (peak for ram_gib/temp_c)"
    merged["runs"] = [{key: run.get(key) for key in OBJECTIVES} for run in runs]
    gates = {name: dict(gate) for name, gate in (merged.get("gates") or {}).items() if isinstance(gate, dict)}
    for name, limit in (("ram_gib", RAM_GATE_GIB), ("temp_c", TEMP_GATE_C)):
        values = [r["gates"][name]["value"] for r in runs
                  if isinstance(((r.get("gates") or {}).get(name) or {}).get("value"), (int, float))]
        if values and name in gates:
            gates[name].update(value=max(values), **{"pass": max(values) <= limit})
    merged["gates"] = gates
    (candidate / "metrics.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return merged


def gates_report(metrics: dict, pagefile_delta_mib: float | None) -> tuple[bool, dict]:
    """Candidate gates: pass flags from run_eval, plus pagefile_delta == 0. Unverified (null) gates block."""
    report = {name: {"pass": gate.get("pass"), "value": gate.get("value")}
              for name, gate in (metrics.get("gates") or {}).items() if isinstance(gate, dict)}
    report["pagefile_delta_mib"] = {"pass": None if pagefile_delta_mib is None else pagefile_delta_mib <= 0,
                                    "value": pagefile_delta_mib}
    return all(item["pass"] is True for item in report.values()), report


def run_branch_round(
    branch: str, round_dir: Path, run_dir: Path, candidates_dir: Path, state: dict, *,
    backend_url: str, repeats: int = REPEATS, cached_gates: bool = True, run_tests: bool = True,
    min_free_ram_gib: float = MIN_FREE_RAM_GIB, probe: str | None = None, pareto_path: Path | None = None,
    snapshot=host_snapshot, evaluator=None, test_runner=None, server_up: bool = False,
) -> dict:
    """One 7-stage round for one branch; writes stages.json and returns it."""
    branch_dir = Path(round_dir) / branch
    branch_dir.mkdir(parents=True, exist_ok=True)
    stages: dict[str, dict] = {}
    # 1 Frame: pre-execution routing picks the branch config this round starts from.
    from meta_harness import branch_router

    routed = branch_router.route_request(probe or BRANCH_PROBES[branch], pareto_path or run_dir / "pareto.json")
    parent = state["best"].get(branch) or routed.get("candidate") or BASELINE_NAME
    if not (Path(candidates_dir) / parent / "config.json").is_file():
        parent = BASELINE_NAME
    stages["frame"] = {"branch": branch, "routed_branch": routed["branch"], "routing_matches": routed["branch"] == branch,
                       "rule": routed["rule"], "config_source": routed["config_source"],
                       "fallback_reason": routed["fallback_reason"], "parent": parent,
                       "parent_config": load_config(Path(candidates_dir) / parent)}
    # 2 Observe: full raw traces of the parent, plain reads.
    traces, observed = observe_traces(candidates_dir, parent)
    stages["observe"] = observed
    # 3 Define: hypothesis, prediction, budget, noise band, before any run.
    proposal = propose_for_branch(branch, parent, candidates_dir, observed)
    stages["define"] = {
        "hypothesis": proposal["hypothesis"] if proposal else None,
        "prediction": proposal["prediction"] if proposal else None,
        "objectives": list(BRANCH_ORDERS_FOR[branch]), "edit_budget": EDIT_BUDGET, "noise_band_pct": NOISE_BAND * 100,
        "repeats": repeats,
    }
    result = {"branch": branch, "round_dir": _display_path(round_dir), "stages": stages, "verdict": None, "status": None}

    def finish(status: str, verdict_text: str | None) -> dict:
        result.update(status=status, verdict=verdict_text)
        for name in STAGES:
            stages.setdefault(name, {"status": "skipped", "reason": status})
        result["stages"] = {name: stages[name] for name in STAGES}
        (branch_dir / "stages.json").write_text(json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        return result

    if proposal is None:
        stages["design"] = {"status": "exhausted", "reason": "no untried single-knob edit left"}
        return finish("exhausted", "within_noise")
    # 4 Design: the plan (one knob), not yet materialized.
    stages["design"] = {"parent": parent, "mutation": proposal["mutation"], "config": proposal["config"],
                        "edit_count": len(proposal["mutation"]), "within_edit_budget": len(proposal["mutation"]) <= EDIT_BUDGET}
    write_hypothesis(run_dir, 0, traces, [proposal], path=branch_dir / "hypothesis.md")
    if len(proposal["mutation"]) > EDIT_BUDGET:
        return finish("rejected", "regressed")
    # 5 Run: preflight, then candidate + parent repeats.
    guard: dict = {}
    if evaluator is None:  # default: live-guarded real evals
        def evaluator(cand, url, cached, _guard=guard):
            return eval_guarded(cand, url, cached, guard=_guard, snapshot=snapshot)
    before = snapshot()
    reason = preflight_block(before, min_free_ram_gib, server_up)
    stages["run"] = {"preflight": before}
    if reason:
        stages["run"].update(status="blocked", reason=reason)
        return finish("blocked", None)
    candidate = create_candidate(candidates_dir, proposal)
    stages["run"]["candidate"] = candidate.name
    code, output = validate_subprocess(candidate)
    stages["run"]["validator"] = {"exit": code, "tail": _tail(output, 200)}
    tests_ok = True
    if run_tests:
        runner = test_runner or run_relevant_tests
        tests_ok, tests_tail = runner()
        stages["run"]["pytest"] = {"passed": tests_ok, "tail": tests_tail}
    if code != 0 or not tests_ok:
        rollback(candidate, run_dir, f"validator/pytest gate failed: {_tail(output)}")
        stages["run"]["status"] = "gate_failed"
        return finish("rolled_back", "regressed")
    parent_runs_file = Path(candidates_dir) / parent / "metrics_runs.json"
    parent_runs = json.loads(parent_runs_file.read_text(encoding="utf-8")) if parent_runs_file.is_file() else []
    if len(parent_runs) < repeats:
        runs, error = eval_repeated(Path(candidates_dir) / parent, backend_url, repeats - len(parent_runs), cached_gates, evaluator)
        parent_runs += runs
        parent_runs_file.write_text(json.dumps(parent_runs, indent=2) + "\n", encoding="utf-8")
        if error:
            aborted = guard.get("abort_reason")
            stages["run"].update(status="aborted" if aborted else "error", reason=f"parent re-run: {error}", live=guard)
            rollback(candidate, run_dir, error)
            return finish("aborted" if aborted else "rolled_back", None)
    runs, error = eval_repeated(candidate, backend_url, repeats, cached_gates, evaluator)
    after = snapshot()
    delta = None if None in (before.get("pagefile_used_mib"), after.get("pagefile_used_mib")) else round(
        after["pagefile_used_mib"] - before["pagefile_used_mib"], 1)
    stages["run"].update(post=after, pagefile_delta_mib=delta, runs=[{k: r.get(k) for k in OBJECTIVES} for r in runs])
    stages["run"]["live"] = guard
    if error or not runs:
        aborted = guard.get("abort_reason")
        stages["run"].update(status="aborted" if aborted else "error", reason=error)
        rollback(candidate, run_dir, error or "no runs")
        return finish("aborted" if aborted else "rolled_back", None)
    stages["run"]["status"] = "ok"
    metrics = aggregate_runs(candidate, runs)
    # 6 Analyze: medians vs parent medians inside the noise band, plus gates.
    comparison = compare_metrics(median_metrics(runs), median_metrics(parent_runs))
    gates_ok, gate_detail = gates_report(metrics, delta)
    outcome = verdict(comparison, gates_ok)
    stages["analyze"] = {"parent_median": median_metrics(parent_runs), "candidate_median": median_metrics(runs),
                         "comparison": comparison, "gates_ok": gates_ok, "gates": gate_detail,
                         "gate_evidence": "needle/ppl are engine-level cached artifacts (not this candidate's own run)" if cached_gates else "live",
                         "prediction": stages["define"]["prediction"], "verdict": outcome}
    # 7 Evolve: keep only a real improvement; everything else is rolled back with evidence kept.
    if outcome == "improved":
        state["best"][branch] = candidate.name
        stages["evolve"] = {"action": "keep", "candidate": candidate.name}
    else:
        rolled = rollback(candidate, run_dir, f"{outcome}: {json.dumps(comparison)}")
        stages["evolve"] = {"action": "rollback", "candidate": candidate.name, "evidence": _display_path(rolled)}
    return finish("evaluated", outcome)


def run_relevant_tests() -> tuple[bool, str]:
    result = _run([sys.executable, "-m", "pytest", "-q", "tests/test_meta_harness.py", "tests/test_mh_branches.py",
                   "tests/test_mh_eval_gates.py", "tests/test_mh_variants.py", "tests/test_mh_loop_stages.py"], timeout=600)
    return result.returncode == 0, _tail(result.stdout + result.stderr, 200)


def run_branches(
    branches: tuple[str, ...] | None = None, *, max_rounds: int = 6, flat_stop: int = FLAT_STOP,
    budget_s: float = 120 * 60, workdir: str | Path | None = None, ledger_path: str | Path | None = None,
    backend_url: str | None = None, dry_run: bool = False, **round_kwargs,
) -> dict:
    """Round-robin 7-stage rounds across branches until flat-stop, round cap, block or wall-clock budget."""
    from meta_harness.branch_router import BRANCHES

    branches = tuple(branches or BRANCHES)
    run_dir = Path(workdir) if workdir is not None else _default_run_dir(dry_run)
    candidates_dir = run_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    ledger = Path(ledger_path) if ledger_path is not None else LEDGER_PATH
    _ensure_baseline(candidates_dir)
    mock = None
    if dry_run and backend_url is None:
        mock = MockBackend().start()
        backend_url = mock.url
    backend_url = (backend_url or os.environ.get("MIPMOE_BACKEND_URL", DEFAULT_BACKEND_URL)).rstrip("/")
    state = {"best": {}}
    flat = dict.fromkeys(branches, 0)
    active = list(branches)
    log: list[dict] = []
    started = time.monotonic()
    stop_reason = "round_cap"
    first = _next_round(run_dir)
    try:
        for offset in range(max_rounds):
            round_dir = run_dir / f"round_{first + offset:03d}"
            blocked = out_of_time = False
            for branch in list(active):
                if time.monotonic() - started >= budget_s:
                    out_of_time = True
                    break
                before = {item["candidate"] for item in build_frontier(candidates_dir)["frontier"]}
                res = run_branch_round(branch, round_dir, run_dir, candidates_dir, state,
                                       backend_url=backend_url, pareto_path=run_dir / "pareto.json", **round_kwargs)
                pareto = build_frontier(candidates_dir)
                _write_pareto(run_dir, pareto)
                if res["status"] == "evaluated":
                    flat[branch] = 0 if res["verdict"] == "improved" else flat[branch] + 1
                elif res["status"] in ("exhausted", "rolled_back", "rejected"):
                    flat[branch] += 1
                res["flat_rounds"] = flat[branch]
                res["frontier_changed"] = {item["candidate"] for item in pareto["frontier"]} != before
                log.append(res)
                append_ledger(ledger, [{"round": first + offset, "branch": branch, "run_dir": _display_path(run_dir),
                                        "stages": _display_path(round_dir / branch / "stages.json"),
                                        "status": res["status"], "verdict": res["verdict"], "flat_rounds": flat[branch]}])
                blocked = blocked or res["status"] in ("blocked", "aborted")
                if flat[branch] >= flat_stop:
                    active.remove(branch)
            if out_of_time or blocked or not active:  # a blocked round is logged for every branch, then the loop stops
                stop_reason = "wall_clock_budget" if out_of_time else (
                    "aborted" if any(r["status"] == "aborted" for r in log) else "blocked") if blocked else "max_flat"
                break
    finally:
        if mock is not None:
            mock.stop()
    return {"run_dir": str(run_dir), "stop_reason": stop_reason, "flat_rounds": flat, "best": state["best"],
            "elapsed_s": round(time.monotonic() - started, 1), "round_log": log}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Meta-Harness outer loop for MipMoE.")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--k", type=int, default=K, help="candidates proposed per round")
    parser.add_argument("--flat-stop", type=int, default=FLAT_STOP)
    parser.add_argument("--dry-run", action="store_true", help="use the in-process mock backend")
    parser.add_argument("--workdir", help="run directory (default: meta_harness or a dry-run subdir)")
    parser.add_argument("--ledger", default=str(LEDGER_PATH))
    parser.add_argument("--backend-url", help="OpenAI-compatible backend URL")
    parser.add_argument("--branches", action="store_true", help="run 7-stage rounds across the 3 branches")
    parser.add_argument("--budget-min", type=float, default=120.0, help="wall-clock budget for --branches")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="evals per candidate for --branches")
    parser.add_argument("--min-free-ram-gib", type=float, default=MIN_FREE_RAM_GIB, help="start floor (no server up yet)")
    parser.add_argument("--server-up", action="store_true", help="a real backend is already loaded; use the live abort floor")
    args = parser.parse_args(argv)
    if args.branches:
        summary = run_branches(
            max_rounds=args.rounds, flat_stop=args.flat_stop, budget_s=args.budget_min * 60,
            workdir=args.workdir, ledger_path=args.ledger, backend_url=args.backend_url,
            dry_run=args.dry_run, repeats=args.repeats, cached_gates=not args.dry_run, run_tests=not args.dry_run,
            min_free_ram_gib=0.0 if args.dry_run else args.min_free_ram_gib,  # the mock backend needs no RAM
            server_up=args.server_up,
        )
        for res in summary["round_log"]:
            print(f"{res['round_dir']} {res['branch']}: {res['status']} {res['verdict']} flat={res['flat_rounds']}")
        print(f"stop: {summary['stop_reason']} elapsed={summary['elapsed_s']}s best={summary['best']}")
        return 0
    summary = run(
        rounds=args.rounds,
        k=args.k,
        flat_stop=args.flat_stop,
        dry_run=args.dry_run,
        workdir=args.workdir,
        ledger_path=args.ledger,
        backend_url=args.backend_url,
    )
    print(f"run_dir: {summary['run_dir']}")
    for entry in summary["round_log"]:
        changes = "; ".join(
            f"{item['parent']} + {','.join(f'{key}={value}' for key, value in sorted(item['mutation'].items()))}"
            for item in entry["proposed"]
        )
        print(
            f"round {entry['round']}: {entry['decision']} flat={entry['flat_rounds']} "
            f"frontier={len(entry['frontier'])} [{changes or 'nothing proposed'}]"
        )
        for rollback_entry in entry["rolled_back"]:
            print(f"  rolled back {rollback_entry['candidate']}: {rollback_entry['reason']}")
    print(f"stop: {summary['stop_reason']} after {summary['rounds']} round(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
