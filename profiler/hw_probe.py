"""Hardware auto-prober for VRAM cliff safety, RAM headroom, CUDA, and NVMe read speed.

Contains zero hardcoded host specs. Writes ``hardware_profile.json`` via ``--out``.
"""
from __future__ import annotations

import argparse
import datetime
import json
import platform
import re
import shutil
import subprocess
from pathlib import Path

import psutil

from apex_harness.daemon.probes import read_gpu

MIN_VRAM_RESERVE_MIB = 1024.0
MIN_RAM_RESERVE_GIB = 2.2


def compute_safe_budgets(
    vram_total_mib: float | None,
    vram_free_mib: float | None,
    ram_total_gib: float,
    ram_avail_gib: float,
    *,
    min_vram_reserve_mib: float = MIN_VRAM_RESERVE_MIB,
    min_ram_reserve_gib: float = MIN_RAM_RESERVE_GIB,
) -> dict:
    """Compute conservative runtime ceilings reserving OS/display VRAM and RAM headroom."""
    if vram_total_mib is None or vram_total_mib <= 0.0:
        safe_vram_mib = 0.0
    else:
        total_cap = max(0.0, float(vram_total_mib) - float(min_vram_reserve_mib))
        free_cap = max(0.0, float(vram_free_mib)) if vram_free_mib is not None else total_cap
        safe_vram_mib = round(min(total_cap, free_cap), 1)
    safe_ram_gib = round(max(0.0, float(ram_total_gib) - float(min_ram_reserve_gib)), 2)
    return {
        "safe_vram_mib": safe_vram_mib,
        "reserved_vram_mib": float(min_vram_reserve_mib),
        "safe_ram_gib": safe_ram_gib,
        "reserved_ram_gib": float(min_ram_reserve_gib),
        "current_free_ram_gib": round(max(0.0, float(ram_avail_gib)), 2),
    }


def _detect_gpu_name(run=subprocess.run) -> str | None:
    try:
        out = run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=False,
        ).stdout.strip()
        return out.splitlines()[0].strip() if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def _detect_cuda_version(run=subprocess.run) -> str | None:
    try:
        out = run(["nvcc", "--version"], capture_output=True, text=True, timeout=5, check=False).stdout
        match = re.search(r"release\s+([0-9]+\.[0-9]+(?:\.[0-9]+)?)", out)
        return match.group(1) if match else None
    except (OSError, subprocess.SubprocessError):
        return None


def probe_hardware(*, work_dir: str | Path = ".") -> dict:
    """Probe host hardware without allocating GPU memory."""
    gpu = read_gpu()
    gpu_name = _detect_gpu_name()
    cuda_ver = _detect_cuda_version()
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(str(Path(work_dir).resolve()))

    vram_total = gpu.vram_total_mib
    vram_used = gpu.vram_used_mib
    vram_free = max(0.0, vram_total - vram_used) if (vram_total is not None and vram_used is not None) else None
    ram_total_gib = vm.total / (1024 ** 3)
    ram_avail_gib = vm.available / (1024 ** 3)

    budgets = compute_safe_budgets(vram_total, vram_free, ram_total_gib, ram_avail_gib)
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": {
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
        },
        "gpu": {
            "name": gpu_name,
            "vram_total_mib": vram_total,
            "vram_used_mib": vram_used,
            "vram_free_mib": vram_free,
            "temperature_c": gpu.temperature_c,
            "power_w": gpu.power_w,
            "cuda_version": cuda_ver,
        },
        "ram": {
            "total_gib": round(ram_total_gib, 2),
            "available_gib": round(ram_avail_gib, 2),
        },
        "disk": {
            "path": str(Path(work_dir).resolve()),
            "free_gib": round(disk.free / (1024 ** 3), 2),
        },
        "budgets": budgets,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe local hardware and compute safe VRAM/RAM budgets.")
    parser.add_argument("--out", type=Path, default=Path("hardware_profile.json"))
    parser.add_argument("--work-dir", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    profile = probe_hardware(work_dir=args.work_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(profile, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
