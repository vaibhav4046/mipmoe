"""One-command evidence generator.

Runs every check that is possible on this host, then writes
docs/VERIFICATION_REPORT.md with the real command output. No fabricated results.
"""
from __future__ import annotations

import argparse
import datetime
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
REPORT_PATH = ROOT / "docs" / "VERIFICATION_REPORT.md"


def run(cmd: list[str], env: dict | None = None, timeout: int = 600) -> dict:
    print(f"\n$ {' '.join(cmd)}")
    try:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "command": " ".join(cmd),
            "returncode": "TIMEOUT",
            "stdout": exc.stdout or "",
            "stderr": (exc.stderr or "") + "\n[timeout]",
        }
    print(proc.stdout[-4000:])
    if proc.returncode != 0:
        print(proc.stderr[-2000:], file=sys.stderr)
    return {
        "command": " ".join(cmd),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def find_msvc_vcvars() -> Path | None:
    roots = [
        Path("C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools"),
        Path("C:/Program Files (x86)/Microsoft Visual Studio/2022/Community"),
        Path("C:/Program Files/Microsoft Visual Studio/2022/Community"),
    ]
    for root in roots:
        candidate = root / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if candidate.exists():
            return candidate
    return None


def wait_http(url: str, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(0.3)
    return False


def clipped(text: str, limit: int = 6000) -> str:
    if len(text) <= limit:
        return text.rstrip() or "(empty)"
    return text[:limit].rstrip() + f"\n... [truncated, {len(text) - limit} chars omitted]"


def build_report(results: list[dict], env_summary: dict) -> str:
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "---",
        "",
        f"## Verification run — {stamp}",
        "",
        "Appended by `python scripts/verify_all.py`. Each run preserves earlier "
        "sections. All output below was executed on this host; nothing is simulated.",
        "",
        "## Host tooling",
        "",
        "| Item | Value |",
        "|---|---|",
    ]
    for key, value in env_summary.items():
        lines.append(f"| `{key}` | {value} |")

    lines += ["", "### Command results", ""]
    for item in results:
        marker = "PASS" if item["returncode"] == 0 else "FAIL"
        lines += [
            f"### {marker} — `{item['command']}`",
            "",
            "```text",
            clipped(item["stdout"]),
            "```",
            "",
        ]
        if item["stderr"].strip():
            lines += ["stderr:", "", "```text", clipped(item["stderr"]), "```", ""]

    lines += [
        "## Reading the numbers correctly",
        "",
        "The >100 tok/s figures printed by `self_healing_eval.py` in this report come "
        "from the deterministic test fixture, which returns a fixed HTML string and "
        "reports a synthetic token count. They measure the loop, **not model speed**. "
        "Real decode numbers require llama-server and actual weights.",
        "",
        "## Not verified on this host",
        "",
        "- CUDA kernel compilation and Nsight traces (no `nvcc` / NVIDIA profiling here).",
        "- CPU AVX2 kernel compilation: see command results above; MSVC Build Tools "
        "are auto-detected off PATH when installed.",
        "- Real `llama-server` startup and real model weights (not installed/downloaded).",
        "- Live acceptance of `--moe-cache-mib` / `--moe-cache-cpu-share` / `--slot-save-path`: "
        "the dry-run prints a template and explicitly reports `Flag check: UNVERIFIED`.",
        "- `llama_moe_cache:` hit/miss/uploaded summary at `-lv 4`, cached-vs-uncached tok/s, "
        "and Dedicated vs Windows Shared GPU Memory under a real 16K-context load.",
        "- Real-model quality (KL divergence / HumanEval / tool-call parity) and any >100 tok/s claim.",
        "",
        "Run `python scripts/launch.py` on your own machine after installing llama.cpp "
        "to close those gaps, then repeat the native build from `docs/BENCHMARK_PLAYBOOK.md`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a real verification report")
    parser.add_argument("--skip-e2e", action="store_true", help="skip mock + browser loop")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--backend-port", type=int, default=8081)
    args = parser.parse_args()

    results: list[dict] = []
    results.append(
        run([PY, "-m", "compileall", "server", "scripts", "engine", "benchmarks", "tests"])
    )

    # Compile the native kernel BEFORE pytest so the Python<->C++ parity test
    # can find it on this run.
    vcvars = find_msvc_vcvars()
    native_bench = None
    if vcvars is not None:
        build_dir = ROOT / "engine" / "build"
        build_dir.mkdir(parents=True, exist_ok=True)
        native_bench = build_dir / "cpu_avx2_lod_bench.exe"
        source = ROOT / "engine" / "kernels" / "cpu_avx2_lod.cpp"
        compile_bat = build_dir / "compile_cpu_avx2.bat"
        compile_bat.write_text(
            "@echo off\n"
            f'call "{vcvars}"\n'
            f'cl /nologo /O2 /arch:AVX2 /fp:fast /std:c++20 /EHsc /openmp '
            f'/Fe:"{native_bench}" "{source}"\n',
            encoding="utf-8",
        )
        results.append(run(["cmd", "/c", str(compile_bat)]))
        if not native_bench.exists():
            native_bench = None
    if native_bench is not None:
        for mode in ("--verify", "--stream", "--bench"):
            results.append(run([str(native_bench), mode]))

    results.append(run([PY, "-m", "pytest", "-v"]))
    results.append(run([PY, "scripts/launch.py", "--check-env"]))
    results.append(run([PY, "scripts/launch.py", "--dry-run"]))
    results.append(run([PY, "benchmarks/roofline.py"]))
    results.append(run([PY, "benchmarks/trace_replay.py"]))
    results.append(run([PY, "benchmarks/moe_cache_sweep.py", "--dry-run"]))
    results.append(run([PY, "benchmarks/kv_1m_bench.py"]))

    if not args.skip_e2e:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
        env["MIPMOE_ACTIVE_MODEL"] = "mock-local-fixture"
        env["MIPMOE_BACKEND_URL"] = f"http://127.0.0.1:{args.backend_port}"
        env["MIPMOE_API_URL"] = f"http://127.0.0.1:{args.port}/v1/chat/completions"

        mock = subprocess.Popen(
            [
                PY, "-m", "uvicorn", "scripts.mock_backend:app",
                "--host", "127.0.0.1", "--port", str(args.backend_port),
            ],
            cwd=str(ROOT), env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        proxy = None
        try:
            if not wait_http(f"http://127.0.0.1:{args.backend_port}/v1/models"):
                raise RuntimeError("mock backend did not become ready")
            proxy = subprocess.Popen(
                [
                    PY, "-m", "uvicorn", "server.guardrail_proxy:app",
                    "--host", "127.0.0.1", "--port", str(args.port),
                ],
                cwd=str(ROOT), env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            if not wait_http(f"http://127.0.0.1:{args.port}/health"):
                raise RuntimeError("guardrail proxy did not become ready")

            stream_probe = (
                "import httpx; "
                f"r=httpx.post('http://127.0.0.1:{args.port}/v1/chat/completions', "
                "json={'model':'mock-local-fixture','stream':True,"
                "'messages':[{'role':'user','content':'apple homepage clone'}]}, "
                "timeout=30); "
                "assert r.status_code==200, r.status_code; "
                "assert r.headers['content-type'].startswith('text/event-stream'), r.headers; "
                "assert 'data: [DONE]' in r.text, r.text[-200:]; "
                "print('SSE passthrough OK:', len(r.text), 'bytes')"
            )
            results.append(run([PY, "-c", stream_probe], env=env))
            results.append(run([PY, "tests/self_healing_eval.py"], env=env))
            results.append(run([PY, "scripts/reskill_loop.py", "--generations", "3"], env=env))
            report_probe = """
import json
from pathlib import Path
r = json.loads(Path('eval_outputs/eval_report.json').read_text(encoding='utf-8'))
assert r['backend_mode'] == 'mock_test_backend', r.get('backend_mode')
assert len(r['results']) == 3, len(r['results'])
assert all(item['passed'] for item in r['results']), r['results']
assert all(Path(item['screenshot']).exists() for item in r['results'])
assert all(Path(item['output_html']).exists() for item in r['results'])
assert all(item.get('checks') for item in r['results'])
print('eval_report OK: backend_mode=%s, 3/3 apps, screenshots+checks present' % r['backend_mode'])
"""
            results.append(run([PY, "-c", report_probe], env=env))
        finally:
            for proc in (proxy, mock):
                if proc is not None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()

    results.append(run([PY, "benchmarks/plot_pareto.py"]))

    env_summary = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "pytest": "installed" if shutil.which("pytest") else "missing",
        "llama-server": shutil.which("llama-server") or "MISSING",
        "nvcc": shutil.which("nvcc") or "MISSING",
        "c++ compiler": shutil.which("g++")
        or shutil.which("cl")
        or (str(find_msvc_vcvars().parent.parent) if find_msvc_vcvars() else "MISSING"),
        "nvidia-smi": shutil.which("nvidia-smi") or "MISSING",
        "cmake": shutil.which("cmake") or "MISSING",
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("a", encoding="utf-8") as handle:
        handle.write(build_report(results, env_summary))

    failed = [r["command"] for r in results if r["returncode"] != 0]
    print(f"\n=== {len(results) - len(failed)}/{len(results)} checks passed ===")
    if failed:
        for command in failed:
            print(f"FAILED: {command}")
    print(f"Report: {REPORT_PATH}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
