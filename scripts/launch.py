"""MipMoE universal auto-tuning launcher.

Starts the local inference backend (llama-server, or the clearly-labeled test-only
mock backend) and the guardrail gateway + Control Center in front of it.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.hardware_probe import probe_hardware  # noqa: E402


def resolve_profile_model(args: argparse.Namespace, hw) -> str:
    """Resolve an explicit --profile id against configs/model_registry.json."""
    profile_id = getattr(args, "profile", None)
    if not profile_id:
        return hw.recommended_model
    import json

    registry = ROOT / "configs" / "model_registry.json"
    try:
        data = json.loads(registry.read_text(encoding="utf-8"))
        for profile in data.get("profiles", []):
            if profile["id"] == profile_id:
                return str(profile["hf_model"])
    except (OSError, ValueError, KeyError):
        pass
    raise SystemExit(f"[ERROR] unknown --profile {profile_id!r} (see configs/model_registry.json)")

# Optional flags we must verify before handing them to llama-server. Older
# builds exit immediately on an unknown flag; rolling builds (b12191+) accept
# all three of these for hybrid MoE execution.
OPTIONAL_LLAMA_FLAGS = (
    "--moe-cache-mib",
    "--moe-cache-cpu-share",
    "--slot-save-path",
)
_FLAG_RE = re.compile(r"(?<![A-Za-z0-9_-])--[a-zA-Z][a-zA-Z0-9-]*")


def probe_llama_server_flags(help_text: str) -> set[str]:
    """Extract every long flag mentioned in `llama-server --help` text.

    Pure and dependency-free so it is directly unit-testable against both
    legacy and rolling help output without installing llama.cpp.
    """
    return set(_FLAG_RE.findall(help_text or ""))


def detect_supported_flags() -> set[str] | None:
    """Ask the installed llama-server which flags it supports.

    Returns None when llama-server is absent or --help cannot be read, meaning
    flag support is UNKNOWN (dry-run still prints the intended command).
    """
    if shutil.which("llama-server") is None:
        return None
    try:
        result = subprocess.run(
            ["llama-server", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return probe_llama_server_flags(result.stdout + "\n" + result.stderr)
    except Exception:
        return None


def build_llama_command(
    args: argparse.Namespace, hw, supported_flags: set[str] | None = None
) -> list[str]:
    model_spec = args.model or resolve_profile_model(args, hw)
    mode = getattr(args, "ctx_mode", "interactive")
    if mode == "interactive":
        ctx = args.ctx or min(max(hw.recommended_ctx, 16384), 32768)
        k_type, v_type = "q8_0", "q8_0"
    elif mode == "long":
        ctx = args.ctx or 131072
        k_type, v_type = "q8_0", "q4_0"
    elif mode == "1m":
        ctx = args.ctx or 1_048_576
        k_type, v_type = "q4_0", "q4_0"
    else:
        raise ValueError("ctx_mode must be interactive, long, or 1m")
    slot_dir = Path(args.slot_dir).resolve()
    slot_dir.mkdir(parents=True, exist_ok=True)

    def supports(flag: str) -> bool:
        return supported_flags is None or flag in supported_flags

    is_hf_spec = ":" in model_spec and not Path(model_spec).exists()
    cmd = [
        "llama-server",
        "-hf" if is_hf_spec else "-m",
        model_spec,
        "--host", "127.0.0.1",
        "--port", str(args.backend_port),
        "-c", str(ctx),
        "-t", str(hw.cpu_cores_physical),
        "--cache-type-k", k_type,
        "--cache-type-v", v_type,
        "--jinja",
    ]
    if supports("-fa") or supports("--flash-attn"):
        cmd += ["-fa", "on"]
    # Phase 8 live diagnosis: -b 2048 -ub 1024 raised decode 6.83 -> 11.21 tok/s
    # and prefill 7.96 -> 10.22 tok/s vs baseline on this host. CUDA graphs were
    # left enabled (disabling them helped prefill but slightly hurt decode).
    if mode == "interactive":
        cmd += ["-b", "2048", "-ub", "1024"]
    else:
        # Verified 1M/128K long-context recipe (live_1m_verified.json):
        # small batches keep the CUDA compute buffer under 550 MiB, and a
        # single parallel slot is what lets the 1M KV actually fit.
        cmd += ["-b", "256", "-ub", "128", "-np", "1"]

    if hw.architecture == "moe":
        cmd.append("--cpu-moe")
        # At 1M context the KV leaves ~160 MiB VRAM; the verified working cache
        # there is 1024 MiB with one slot, not the auto-sized 3392 MiB.
        if mode == "1m" and not args.cpu_only:
            if supports("--moe-cache-mib"):
                cmd += ["--moe-cache-mib", "1024"]
        elif hw.recommended_moe_cache_mib >= 512 and not args.cpu_only:
            if supports("--moe-cache-mib"):
                cmd += ["--moe-cache-mib", str(hw.recommended_moe_cache_mib)]
            if supports("--moe-cache-cpu-share"):
                cmd += ["--moe-cache-cpu-share", str(hw.recommended_cpu_share)]
        if supports("--slot-save-path") and (
            mode != "interactive" or hw.architecture == "moe"
        ):
            cmd += ["--slot-save-path", str(slot_dir)]
    elif args.cpu_only or hw.vram_total_mb == 0:
        cmd += ["-ngl", "0"]
    else:
        cmd += ["-ngl", "99"]

    if (
        mode in ("long", "1m")
        and supports("--slot-save-path")
        and "--slot-save-path" not in cmd
    ):
        cmd += ["--slot-save-path", str(slot_dir)]

    return cmd


def wait_http(url: str, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(0.25)
    return False


def print_env_table() -> None:
    """Read-only readiness table. Downloads nothing and mutates nothing."""
    import psutil

    rows: list[tuple[str, str]] = [("Python", sys.version.split()[0])]

    for label, command in (
        ("llama-server", "llama-server"),
        ("nvcc", "nvcc"),
        ("nvidia-smi", "nvidia-smi"),
    ):
        found = shutil.which(command)
        rows.append((label, found if found else "MISSING"))

    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            executable = Path(p.chromium.executable_path)
            rows.append(
                (
                    "Playwright Chromium",
                    f"{executable} ({'OK' if executable.exists() else 'MISSING'})",
                )
            )
    except Exception as exc:
        rows.append(("Playwright Chromium", f"MISSING ({exc})"))

    disk_root = "D:/" if Path("D:/").exists() else str(ROOT)
    try:
        free_gb = psutil.disk_usage(disk_root).free / (1024 ** 3)
        rows.append((f"Free disk ({disk_root})", f"{free_gb:.1f} GB"))
    except Exception as exc:
        rows.append((f"Free disk ({disk_root})", f"unavailable ({exc})"))

    print("\n=== MipMoE environment readiness (read-only) ===")
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        print(f"  {label:<{width}} : {value}")
    print("\nNo weights or binaries were downloaded by this command.\n")


def _terminate(process: subprocess.Popen | None) -> None:
    if process is None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="MipMoE universal auto-tuning launcher")
    parser.add_argument("--model", default=None, help="HF repo:quant override or local .gguf path")
    parser.add_argument("--profile", default=None,
                        help="registry profile id (e.g. sovereign_out_of_core_378b_moe)")
    parser.add_argument("--ctx", type=int, default=None, help="context length override")
    parser.add_argument(
        "--ctx-mode", choices=("interactive", "long", "1m"), default="interactive",
        help="context profile: interactive 16-32K, long 128-262K, 1m 1048576",
    )
    parser.add_argument("--port", type=int, default=8080, help="gateway + UI port")
    parser.add_argument("--backend-port", type=int, default=8081, help="internal backend port")
    parser.add_argument("--slot-dir", default=".mipmoe_slots", help="persistent prefix cache dir")
    parser.add_argument("--cpu-only", action="store_true", help="force CPU-only backend mode")
    parser.add_argument("--proxy-only", action="store_true", help="do not start a backend")
    parser.add_argument("--mock", action="store_true", help="use the TEST-ONLY mock backend")
    parser.add_argument("--dry-run", action="store_true", help="print profile + command, launch nothing")
    parser.add_argument("--check-env", action="store_true", help="print a read-only readiness table")
    parser.add_argument(
        "--backend", choices=("llama", "magnitude", "think-infer"), default="llama",
        help="execution backend behind the MipMoE gateway (default: llama-server)",
    )
    args = parser.parse_args()

    if args.check_env:
        print_env_table()
        return

    hw = probe_hardware()
    print("=== MipMoE Universal Hardware Auto-Tuner ===")
    print(
        f"OS: {hw.os_name} (WSL={hw.is_wsl}, VM={hw.is_vm}) | "
        f"CPU: {hw.cpu_cores_physical}P/{hw.cpu_cores_logical}L"
    )
    print(
        f"GPU: {hw.gpu_name} ({hw.vram_total_mb} MB VRAM, "
        f"safe budget={hw.safe_vram_budget_mb} MB)"
    )
    print(
        f"RAM: {hw.ram_available_gb:.1f}/{hw.ram_total_gb:.1f} GB | "
        f"Disk free: {hw.disk_free_gb:.1f} GB"
    )
    model_path = Path(args.model or resolve_profile_model(args, hw))
    if model_path.exists():
        model_gib = model_path.stat().st_size / (1024 ** 3)
        if model_gib > 0.85 * hw.ram_total_gb:
            print(
                f"[WARN] GGUF {model_gib:.1f} GiB is >85% of {hw.ram_total_gb:.1f} GB "
                "system RAM; expect OS pagefile thrashing and disable background apps."
            )

    display_ctx = args.ctx or {
        "interactive": min(max(hw.recommended_ctx, 16384), 32768),
        "long": 131072,
        "1m": 1_048_576,
    }[args.ctx_mode]
    print(
        f"Selected: {args.model or resolve_profile_model(args, hw)} | "
        f"mode={args.ctx_mode} ctx={display_ctx} | "
        f"moe-cache={hw.recommended_moe_cache_mib} MiB"
    )

    if args.backend == "think-infer":
        # think-infer runs inside WSL2 (Ubuntu-24.04) on 127.0.0.1:18096.
        # This launcher only points the guardrail gateway at that endpoint;
        # start the engine with: wsl -d Ubuntu-24.04 ... think-infer serve
        cmd = [sys.executable, "-c",
               "print('think-infer backend is external (WSL2 :18096); "
               "start it with think-infer serve before launching the gateway')"]
        flag_note = (
            "MipMoE gateway -> http://127.0.0.1:18096/v1 "
            "(think-infer must already be serving in WSL2)"
        )
    elif args.backend == "magnitude":
        magnitude = shutil.which("magnitude")
        if magnitude is None:
            print("[ERROR] magnitude CLI not found in PATH; install it first.")
            sys.exit(1)
        cmd = [magnitude, "serve"]
        flag_note = (
            "Magnitude OpenAI endpoint http://127.0.0.1:10100/inference/v1 "
            "(model must already be loaded via Magnitude)"
        )
    elif args.mock:
        cmd = [
            sys.executable, "-m", "uvicorn", "server.mock_backend:app",
            "--host", "127.0.0.1", "--port", str(args.backend_port),
        ]
        flag_note = "not applicable (test-only mock backend)"
    else:
        supported = detect_supported_flags()
        cmd = build_llama_command(args, hw, supported)
        if supported is None:
            flag_note = "UNVERIFIED (llama-server absent; printed command is a template)"
        else:
            missing = [f for f in OPTIONAL_LLAMA_FLAGS if f not in supported]
            flag_note = (
                "all optional flags supported"
                if not missing
                else f"omitted unsupported flags: {', '.join(missing)}"
            )

    print("Backend command:", " ".join(cmd))
    print(f"Flag check: {flag_note}")
    if args.ctx_mode == "1m" and hw.ram_total_gb < 24:
        print(
            "[PHYSICS WARNING] 1,048,576 context on "
            f"{hw.ram_total_gb:.1f} GB RAM: stock llama-server allocates KV "
            "eagerly and will pagefile-thrash. Use chunked persistent slots "
            "(--slot-save-path) and MipMoE's QSA NVMe pager; do not run "
            "single-shot 1M prefill on this host."
        )
    if args.dry_run:
        return

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["MIPMOE_BACKEND_URL"] = {
        "magnitude": "http://127.0.0.1:10100/inference/v1",
        "think-infer": "http://127.0.0.1:18096/v1",
    }.get(args.backend, f"http://127.0.0.1:{args.backend_port}")
    env["MIPMOE_ACTIVE_MODEL"] = args.model or resolve_profile_model(args, hw)

    backend_proc = None
    proxy_proc = None
    try:
        if not args.proxy_only:
            if (
                not args.mock
                and args.backend == "llama"
                and shutil.which("llama-server") is None
            ):
                print(
                    "[ERROR] llama-server not found in PATH. Install llama.cpp "
                    "(b12191+ / v0.6.0+) or use --mock for a test-only backend."
                )
                sys.exit(1)
            backend_proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
            if args.backend == "magnitude":
                time.sleep(3)
            if args.mock and not wait_http(f"http://127.0.0.1:{args.backend_port}/health"):
                raise RuntimeError("mock backend failed to become healthy")

        proxy_proc = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn", "server.guardrail_proxy:app",
                "--host", "127.0.0.1", "--port", str(args.port),
            ],
            cwd=str(ROOT),
            env=env,
        )
        print(f"\n[MipMoE] Control Center: http://127.0.0.1:{args.port}/")
        print(f"[MipMoE] OpenAI API:     http://127.0.0.1:{args.port}/v1")
        if args.mock:
            print("[MipMoE] WARNING: backend is TEST-ONLY mock, not real inference.")
        print("[MipMoE] Press Ctrl+C to stop.\n")
        proxy_proc.wait()
    except KeyboardInterrupt:
        print("\n[MipMoE] Shutting down…")
    finally:
        _terminate(proxy_proc)
        _terminate(backend_proc)


if __name__ == "__main__":
    main()
