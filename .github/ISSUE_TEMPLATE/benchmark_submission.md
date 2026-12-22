---
name: Benchmark Submission
about: Submit verified hardware roofline, kernel, or live MoE inference measurements
title: "[bench] <GPU / RAM> — <Model / Context>"
labels: ["benchmark"]
assignees: []
---

> **Strict Credibility Rule:** Every number must come from an unedited run on real hardware with raw JSON/log output attached. Never extrapolate microbenchmark numbers into end-to-end `tok/s`.

## Hardware Profile
- **Host / OS:** (e.g., Lenovo LOQ, Windows 11)
- **CPU:** (model, physical/logical cores)
- **GPU:** (model, architecture e.g. `sm_86`, VRAM GiB, memory bus width)
- **System RAM:** (GiB, DDR4/DDR5, measured OpenMP STREAM GB/s)
- **Storage:** (NVMe model, measured sequential read GB/s)

## Workload & Configuration
- **Model & Quant:** (e.g., `Qwen4-35B-A3B-UD-IQ2_XXS` or REAP `M=128`)
- **Engine & Commit/Build:** (e.g., `llama.cpp b13002`, `Colibri v2.4.0 CUDA`, `lod_bitplane_gemv_v3`)
- **Exact Command / Flags:**
```powershell
# Paste exact command line
```

## Measured Results

| Metric | Value | Artifact / Log |
|---|---:|---|
| GPU VRAM peak read (`stream_peak`) | GB/s | |
| Host RAM STREAM copy | GB/s | |
| Context length | tokens | |
| Prompt prefill speed / TTFT | tok/s or s | |
| Sustained decode speed | tok/s | |
| Peak VRAM | MiB / MiB | |
| Peak Host RAM (RSS) | GiB / GiB | |
| Quality check (cosine / PPL / NIAH) | | |

## Raw JSON / Log Evidence
Attach or paste the exact JSON output from `benchmarks/results/*.json` (e.g., `roofline_latest.json`, `cuda_kernel_v3_latest.json`, or live harness output).

```json
{
}
```

## Honesty Checklist
- [ ] Uncontested GPU run (0 MiB orphan VRAM before launch)
- [ ] No fabricated or extrapolated numbers
- [ ] Cold vs. warm cache / L2 vs. DRAM-resident working set explicitly noted
- [ ] Both wins and bottlenecks/failures reported plainly
