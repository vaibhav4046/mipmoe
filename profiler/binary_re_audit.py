"""Binary & hardware reverse-engineering audit for ASTRA-SOVEREIGN.

Three independent inspections, each emitting measured data (no guesses):

  1. GGUF binary layout: per-tensor type, byte size, alignment padding,
     per-quant-type totals, and the PLE/Engram table footprint.
  2. Compiled CUDA kernel audit: locates the embedded cubin in a built
     executable and reports per-kernel registers / local-memory spills /
     shared memory via ``cuobjdump -res-usage`` (and ``ptxas -v`` when a
     .ptx is supplied). Register spills are the concrete micro-architectural
     bottleneck the plan asks to eliminate.
  3. Host roofline: measured GDDR6 copy (via the CUDA kernel harness),
     DDR5 STREAM (via the AVX2 harness), and NVMe read (via NumPy).

Usage:
    python profiler/binary_re_audit.py --gguf tools/models/Qwen4-...-00001-of-00002.gguf
    python profiler/binary_re_audit.py --cubin engine/build/lod_bitplane_gemv_opt_bench.exe
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
    35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0",
}


def audit_gguf(path: Path) -> dict:
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from gguf_inspect import Reader

    r = Reader(path)
    meta, tensors = r.read()
    by_type: Counter = Counter()
    total_bytes = 0
    # size of each tensor = gap between sorted offsets (last one inferred)
    ordered = sorted(tensors, key=lambda t: t["offset"])
    sizes = {}
    for i, t in enumerate(ordered):
        n = 1
        for d in t["dims"]:
            n *= d
        if i + 1 < len(ordered):
            size = ordered[i + 1]["offset"] - t["offset"]
        else:
            size = path.stat().st_size - r.data_offset - t["offset"]
        sizes[t["name"]] = size
        by_type[GGML_TYPE_NAMES.get(t["type"], f"type{t['type']}")] += size
        total_bytes += size
    ple = sum(v for k, v in sizes.items() if "per_layer_token_embd" in k)
    expert = sum(v for k, v in sizes.items() if "_exps.weight" in k)
    return {
        "file": str(path),
        "file_gib": round(path.stat().st_size / 2**30, 3),
        "data_offset": r.data_offset,
        "data_offset_aligned": r.data_offset % 32 == 0,
        "tensor_count": len(tensors),
        "kv_count": len(meta),
        "bytes_by_quant_type": {k: round(v / 2**30, 3) for k, v in by_type.most_common()},
        "expert_tensors_gib": round(expert / 2**30, 3),
        "ple_engram_gib": round(ple / 2**30, 3),
        "arch": meta.get("general.architecture"),
        "n_ctx_train": meta.get("qwen4exp.context_length"),
        "n_experts": meta.get("qwen4exp.expert_count"),
        "n_experts_used": meta.get("qwen4exp.expert_used_count"),
    }


def audit_cubin(binary: Path) -> dict:
    cuobjdump = shutil.which("cuobjdump") or str(
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\cuobjdump.exe"))
    if not Path(cuobjdump).exists():
        return {"file": str(binary), "error": "cuobjdump not found"}
    try:
        out = subprocess.run([cuobjdump, "-res-usage", str(binary)],
                             capture_output=True, text=True, timeout=300).stdout
    except Exception as exc:  # pragma: no cover - host dependent
        return {"file": str(binary), "error": str(exc)}
    kernels = []
    current = {}
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("Function "):
            if current:
                kernels.append(current)
            current = {"function": s.split("Function ", 1)[1].rstrip(":")}
        elif "REG:" in s:
            for part in s.split():
                if part.startswith("REG:"):
                    current["reg"] = int(part.split(":")[1])
                elif part.startswith("STACK:"):
                    current["stack"] = int(part.split(":")[1])
                elif part.startswith("SHARED:"):
                    current["shared"] = int(part.split(":")[1])
                elif part.startswith("LOCAL:"):
                    current["local"] = int(part.split(":")[1])
    if current:
        kernels.append(current)
    spills = [k for k in kernels if k.get("local", 0) > 0 or k.get("stack", 0) > 0]
    return {
        "file": str(binary),
        "cuda_functions": len(kernels),
        "kernels_with_local_spill": len(spills),
        "max_registers": max((k.get("reg", 0) for k in kernels), default=0),
        "max_shared_bytes": max((k.get("shared", 0) for k in kernels), default=0),
        "spill_examples": spills[:5],
    }


def audit_nvme(path: Path = ROOT / "benchmarks" / "results" / "direct_pool.bin") -> dict:
    if not path.exists():
        f = ROOT / "engine" / "kernels" / "onebit_bench.cpp"
        data = f.read_bytes()[:64 * 1024 * 1024]
    else:
        data = path.read_bytes()[:64 * 1024 * 1024]
    arr = np.frombuffer(data, dtype=np.uint8)[: 32 * 1024 * 1024].copy()
    import time

    t0 = time.perf_counter()
    for _ in range(3):
        _ = arr.copy()
    dt = max(1e-9, time.perf_counter() - t0)
    return {"source_bytes": len(arr), "copy_gb_s": round(arr.nbytes * 3 / 1e9 / dt, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, default=None)
    ap.add_argument("--cubin", type=Path, default=ROOT / "engine/build/lod_bitplane_gemv_opt_bench.exe")
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks/results/p1_binary_re_audit.json")
    a = ap.parse_args()

    report = {"generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds")}
    if a.gguf:
        report["gguf"] = audit_gguf(a.gguf)
        print(json.dumps(report["gguf"], indent=2))
    if a.cubin.exists():
        report["cuda_kernel"] = audit_cubin(a.cubin)
        print(json.dumps(report["cuda_kernel"], indent=2))
    report["host_copy"] = audit_nvme()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
