"""Host readings from nvidia-smi / psutil / typeperf. Anything unavailable is None."""
from __future__ import annotations

import csv
import io
import shutil
import subprocess
import sys

TIMEOUT_S = 5.0
MIB = 1024 * 1024


def _run(argv: list[str]) -> str | None:
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def _num(text: str) -> float | None:
    try:
        return float(text.strip())
    except ValueError:
        return None


def gpu() -> dict:
    """VRAM used/total (MiB) and temperature from nvidia-smi."""
    empty = {"vram_used_mib": None, "vram_total_mib": None, "gpu_temp_c": None, "source": None}
    exe = shutil.which("nvidia-smi")
    if not exe:
        return empty
    out = _run([exe, "--query-gpu=memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"])
    if not out or not out.strip():
        return empty
    parts = [_num(p) for p in out.strip().splitlines()[0].split(",")]
    if len(parts) != 3:
        return empty
    return {"vram_used_mib": parts[0], "vram_total_mib": parts[1], "gpu_temp_c": parts[2], "source": "nvidia-smi"}


def shared_gpu_spill_mib() -> float | None:
    """Windows shared GPU memory in use (MiB), summed over adapters via typeperf.

    This is the spill that nvidia-smi does not report. None off Windows or
    when the performance counter cannot be read.
    """
    if sys.platform != "win32" or not shutil.which("typeperf"):
        return None
    out = _run(["typeperf", r"\GPU Adapter Memory(*)\Shared Usage", "-sc", "1"])
    if not out:
        return None
    rows = [r for r in csv.reader(io.StringIO(out)) if r]
    if len(rows) < 2:
        return None
    values = [_num(v) for v in rows[1][1:]]
    values = [v for v in values if v is not None]
    return round(sum(values) / MIB, 1) if values else None


def memory() -> dict:
    try:
        import psutil
    except ImportError:
        return {"ram_used_gib": None, "ram_total_gib": None, "pagefile_used_gib": None}
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    gib = 1024**3
    return {
        "ram_used_gib": round(vm.used / gib, 2),
        "ram_total_gib": round(vm.total / gib, 2),
        "pagefile_used_gib": round(sw.used / gib, 2),
    }
