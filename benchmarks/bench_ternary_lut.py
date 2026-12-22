"""Build and run the packed ternary GEMV kernels (engine/kernels/ternary_lut_gemv.{cpp,cu}).

CPU: MSVC /O2 /arch:AVX2 /openmp (the toolchain the repo's AVX2 kernels use). GPU: nvcc -arch=sm_86
if nvcc is reachable. Each binary runs RUNS times; the JSON stores the per-shape median across runs.
Nothing here is an end-to-end tok/s; the projection is a bytes/GBps ceiling only and says so.
Writes benchmarks/results/w2_ternary_vq_bench.json.
"""
from __future__ import annotations

import datetime
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("MIPMOE_WORK_DIR", ROOT / ".mipmoe_work"))
OUT = ROOT / "benchmarks" / "results" / "w2_ternary_vq_bench.json"
KERNELS = ROOT / "engine" / "kernels"
VCVARS = r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin"
RUNS = 3
THREADS = (1, 8)
IQ2_XXS_BPW = 66 * 8 / 256   # 2.0625
TERNARY_BPW = 2.0            # 2-bit codes, row scale excluded (negligible)


def build(name: str, cmd: str) -> tuple[bool, str]:
    WORK.mkdir(parents=True, exist_ok=True)
    bat = WORK / f"build_{name}.bat"
    bat.write_text(f'@echo off\r\ncall "{VCVARS}" >nul\r\nset PATH={CUDA_BIN};%PATH%\r\ncd /d "{WORK}"\r\n{cmd}\r\n', encoding="ascii")
    r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()[-400:]


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out.splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def run_json_lines(exe: Path, *args: str) -> tuple[int, list[dict]]:
    r = subprocess.run([str(exe), *args], capture_output=True, text=True, cwd=WORK, timeout=600)
    return r.returncode, [json.loads(line) for line in r.stdout.splitlines() if line.startswith("{")]


def median_rows(runs: list[list[dict]], keys: tuple[str, ...]) -> list[dict]:
    rows = []
    for i, first in enumerate(runs[0]):
        row = {k: first[k] for k in first if k not in keys}
        row["bit_exact"] = all(run[i]["bit_exact"] for run in runs)
        for k in keys:
            vals = [run[i][k] for run in runs]
            row[k] = round(statistics.median(vals), 3)
            row[k + "_runs"] = vals
        rows.append(row)
    return rows


def active_bytes() -> dict:
    audit = json.loads((ROOT / "benchmarks/results/p0_byte_audit.json").read_text(encoding="utf-8"))
    per = {a["category"]: a["bytes_per_token"] for a in audit["active_per_token"]}
    weights = sum(per[c] for c in ("lm_head", "dense_deltanet", "dense_qsa", "shared_experts",
                                   "routed_experts", "router", "other_dense"))
    scale = TERNARY_BPW / IQ2_XXS_BPW
    return {"source": "benchmarks/results/p0_byte_audit.json active_per_token (IQ2_XXS bytes)",
            "routed_experts_gb": per["routed_experts"] / 1e9, "all_weights_gb": weights / 1e9,
            "ternary_scale_vs_iq2_xxs": round(scale, 4),
            "routed_experts_ternary_gb": per["routed_experts"] * scale / 1e9,
            "all_weights_ternary_gb": weights * scale / 1e9}


def project(gbs: float, gb: float) -> float:
    return round(gbs / gb, 2)


def ms_per_token(gbs: float, gb: float) -> float:
    return round(gb / gbs * 1e3, 2)


def main() -> int:
    mem0, swap0 = psutil.virtual_memory(), psutil.swap_memory()
    doc: dict = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"), "runs_per_config": RUNS,
                 "format": "2-bit codes {-1,0,+1} = 2.0 bits/weight in memory (the 1.585-bit entropy floor is not reached); "
                           "one fp32 scale per row; int8 activations"}
    ok, detail = build("ternary_cpu", f"cl /nologo /O2 /arch:AVX2 /EHsc /openmp /DTERNARY_BENCH /I\"{KERNELS}\" "
                       f"\"{KERNELS / 'ternary_lut_gemv.cpp'}\" /Fe:ternary_msvc.exe /Fo:ternary_msvc.obj")
    cpu: dict = {"toolchain": "MSVC cl /O2 /arch:AVX2 /openmp", "built": ok}
    if ok:
        cpu["by_threads"] = {}
        for t in THREADS:
            runs, rcs = [], []
            for _ in range(RUNS):
                rc, rows = run_json_lines(WORK / "ternary_msvc.exe", str(t))
                rcs.append(rc), runs.append(rows)
            cpu["by_threads"][str(t)] = {"exit_codes": rcs, "shapes": median_rows(
                runs, ("lut_ms", "lut_gbs", "sub_ms", "sub_gbs", "stream_sum_ms", "stream_sum_gbs"))}
    else:
        cpu["error"] = detail
    doc["cpu_avx2"] = cpu

    ver = subprocess.run([str(Path(CUDA_BIN) / "nvcc.exe"), "--version"], capture_output=True, text=True, check=False)
    gpu: dict = {"toolchain": "nvcc -arch=sm_86", "nvcc_version": (ver.stdout.strip().splitlines() or ["unknown"])[-2:],
                 "note": "nvcc is installed on this host (CLAUDE.md's 'nvcc is NOT installed' is stale); built and run here"}
    used = gpu_used_mib()
    gpu["vram_used_mib_before"] = used
    if used is None or used > 64:
        gpu.update(built=False, error=f"GPU not idle (memory.used={used} MiB); not run")
    else:
        ok, detail = build("ternary_cu", "nvcc -O3 -arch=sm_86 -DTERNARY_CU_BENCH "
                           f"\"{KERNELS / 'ternary_lut_gemv.cu'}\" -o ternary_cu.exe")
        gpu["built"] = ok
        if ok:
            runs, rcs = [], []
            for _ in range(RUNS):
                rc, rows = run_json_lines(WORK / "ternary_cu.exe")
                rcs.append(rc), runs.append(rows)
            gpu.update(exit_codes=rcs, shapes=median_rows(runs, ("ms", "gbs")), peak_gbs_reference=163.54)
        else:
            gpu["error"] = detail
    doc["cuda_sm86"] = gpu

    ab = active_bytes()
    best_cpu = max((s["lut_gbs"] for s in cpu.get("by_threads", {}).get("8", {}).get("shapes", [])
                    if "DRAM" in s["tag"]), default=None)
    best_gpu = max((s["gbs"] for s in gpu.get("shapes", [])), default=None)
    proj = {"active_bytes": ab, "kind": "bytes / measured GB/s ceiling for the matrix-vector traffic only; "
            "not a decode prediction (no KV, indexer, router, launch or sync cost). No ternary Qwen4 checkpoint exists locally."}
    if best_cpu:
        proj["cpu_dram_gbs_used"] = best_cpu
        proj["cpu_routed_experts_only_ms_per_token"] = ms_per_token(best_cpu, ab["routed_experts_ternary_gb"])
        proj["cpu_all_weights_tok_s_ceiling"] = project(best_cpu, ab["all_weights_ternary_gb"])
    if best_gpu:
        proj["gpu_gbs_used"] = best_gpu
        proj["gpu_all_weights_resident_tok_s_ceiling"] = project(best_gpu, ab["all_weights_ternary_gb"])
        proj["gpu_note"] = "weights do not fit 6 GiB VRAM resident (22.3 GiB model); this ceiling assumes they did"
    doc["projection"] = proj
    mem1, swap1 = psutil.virtual_memory(), psutil.swap_memory()
    doc["host"] = {"ram_available_mib_before": round(mem0.available / 2**20), "ram_available_mib_after": round(mem1.available / 2**20),
                   "pagefile_delta_mib": round((swap1.used - swap0.used) / 2**20),
                   "variance_note": "run-to-run variance on this host is about +/-20%; medians of 3 runs each, per-run values stored"}
    OUT.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cpu_best_dram_gbs": best_cpu, "gpu_best_gbs": best_gpu, "projection": proj}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
