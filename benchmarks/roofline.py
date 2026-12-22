"""Hardware roofline profiler: measure the pipes that actually bound decode.

Uses a >=256 MB working set so the measurement is not inflated by CPU L3 cache.
When the compiled C++/OpenMP kernel is present, its --stream number is captured
too; Python and C++ results are reported separately, never averaged together.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.hardware_probe import probe_hardware  # noqa: E402

WORKING_SET_MB = 256  # comfortably larger than typical L3


def bench_ram_bandwidth(size_mb: int = WORKING_SET_MB, iters: int = 8) -> float:
    n = (size_mb * 1024 * 1024) // 4
    src = np.ones(n, dtype=np.float32)
    dst = np.empty_like(src)
    np.copyto(dst, src)
    t0 = time.perf_counter()
    for _ in range(iters):
        np.copyto(dst, src)
    dt = max(time.perf_counter() - t0, 1e-6)
    return round((2.0 * size_mb * iters / 1024.0) / dt, 2)  # read + write


def bench_disk_seq_read(size_mb: int = 128) -> float:
    block = os.urandom(1024 * 1024)
    fd, path = tempfile.mkstemp(prefix="mipmoe_roofline_")
    try:
        with os.fdopen(fd, "wb") as fh:
            for _ in range(size_mb):
                fh.write(block)
        t0 = time.perf_counter()
        with open(path, "rb", buffering=0) as fh:
            while fh.read(4 * 1024 * 1024):
                pass
        dt = max(time.perf_counter() - t0, 1e-6)
        return round((size_mb / 1024.0) / dt, 2)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def find_cpu_bench() -> Path | None:
    candidates = [
        ROOT / "engine" / "build" / "cpu_avx2_lod_bench.exe",
        ROOT / "engine" / "build" / "cpu_avx2_lod_bench",
        ROOT / "engine" / "build" / "Release" / "cpu_avx2_lod_bench.exe",
    ]
    return next((path for path in candidates if path.exists()), None)


def run_cpp_stream(executable: Path) -> float | None:
    try:
        result = subprocess.run(
            [str(executable), "--stream"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=300,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    match = re.search(r"\[CPU STREAM[^\]]*\].*?([\d.]+)\s+GB/s", result.stdout)
    if match:
        print(result.stdout.strip())
        return float(match.group(1))
    return None


def main() -> None:
    hw = probe_hardware()
    print("=== MipMoE Hardware Roofline Benchmark ===")
    print(
        f"Host: {hw.os_name} | GPU: {hw.gpu_name} ({hw.vram_total_mb} MB) | "
        f"RAM: {hw.ram_total_gb} GB"
    )
    print(f"Working set: {WORKING_SET_MB} MB (L3-inflation guarded)")

    ram_gbps = bench_ram_bandwidth()
    disk_gbps = bench_disk_seq_read()
    print(f"Measured host RAM copy bandwidth (NumPy):     {ram_gbps:.2f} GB/s")
    print(f"Measured storage read throughput:             {disk_gbps:.2f} GB/s")
    print(f"Auto-tuned dedicated VRAM budget:             {hw.safe_vram_budget_mb} MB")
    print(f"Recommended MoE cache: {hw.recommended_moe_cache_mib} MiB, "
          f"CPU share: {hw.recommended_cpu_share}")

    cpp_gbps = None
    executable = find_cpu_bench()
    if executable is not None:
        cpp_gbps = run_cpp_stream(executable)
        if cpp_gbps is not None:
            print(f"Measured OpenMP C++ STREAM bandwidth:         {cpp_gbps:.2f} GB/s")
    else:
        print("C++ STREAM benchmark binary not found; Python-only roofline.")

    print("\n--- Physical decode ceiling (3B active params, batch=1, no speculation) ---")
    ceilings = {}
    for label, active_gb in (
        ("2bit_lod0", 0.93),
        ("mipmoe_dynamic", 1.25),
        ("4bit_uniform", 1.68),
        ("fp8_parity", 3.00),
    ):
        cpu_ceil = (ram_gbps * 0.65) / active_gb
        ceilings[label] = round(cpu_ceil, 2)
        print(f"  {label:18s} -> CPU-RAM ceiling: ~{cpu_ceil:5.1f} tok/s")

    print("\nNote: GDDR6 and PCIe H2D ceilings require nvcc + Nsight on an NVIDIA host.")

    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "measured on this host; no published or estimated numbers",
        "hardware": {
            "os": hw.os_name,
            "gpu": hw.gpu_name,
            "vram_total_mb": hw.vram_total_mb,
            "vram_free_mb": hw.vram_free_mb,
            "ram_total_gb": hw.ram_total_gb,
            "cpu_physical_cores": hw.cpu_cores_physical,
        },
        "working_set_mb": WORKING_SET_MB,
        "ram_copy_gbps_numpy": ram_gbps,
        "disk_seq_read_gbps": disk_gbps,
        "ram_copy_gbps_cpp_openmp": cpp_gbps,
        "auto_tuned": {
            "moe_cache_mib": hw.recommended_moe_cache_mib,
            "cpu_share": hw.recommended_cpu_share,
            "safe_vram_budget_mb": hw.safe_vram_budget_mb,
        },
        "decode_ceiling_tok_s_cpu_ram": ceilings,
        "unverified": [
            "GDDR6 achieved bandwidth",
            "PCIe H2D bandwidth",
            "llama_moe_cache hit rate",
            "real-model decode speed",
        ],
    }
    results_dir = ROOT / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "roofline_latest.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
