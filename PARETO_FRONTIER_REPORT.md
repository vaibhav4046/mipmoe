# PARETO FRONTIER REPORT — 1M context vs throughput on RTX 3050 6 GB / 16 GB RAM

Date: 2026-12-17. Host: Lenovo LOQ, Windows 11, i5-12450HX (6P/12L), 15.71 GiB RAM, RTX 3050 Laptop 6 GiB (`sm_86`, 96-bit bus).
Model: Qwen4-35B-A3B UD-IQ2_XXS (only local checkpoint; no BF16/FP8 source) + 40-layer REAP-sliced variants (`M=128/104/96`).
All figures below are **independently verified** on this host; full raw evidence, commands, and 10 Hz telemetry live in `VERIFICATION_EVIDENCE.json` and `benchmarks/results/`.

## 1. Revised Physical Roofline (Measured)

| Quantity | Value | Source |
|---|---:|---|
| GPU VRAM peak read | **163.36–163.54 GB/s** | `stream_peak.exe` (97.3% of 168 GB/s bus) |
| Custom CUDA GEMV v3 (4-bit DRAM) | **153.02 GB/s (93.7% peak)** | `cuda_kernel_v3_latest.json` (`max_abs=0.0`) |
| Custom CUDA GEMV v3 (2-bit DRAM) | **125.34 GB/s** | same (`4.90x` vs v2; 9-expert MoE `0.0704 ms/L`) |
| Host RAM (OpenMP STREAM) | 33.91 GB/s | `roofline_latest.json` |
| PCIe H2D | 12.9 GB/s | engine log |
| **Actual bytes/token (`UD-IQ2_XXS`)** | **2.044 GB/tok** | **1.78 GB dense trunk + `output.weight` (Q4_K/Q6_K/Q8_0/F32)** + 0.264 GB active 2-bit experts |

**Key Roofline Correction:** `BASELINE_FACTS.json` originally estimated `0.75 GB/tok` (218 tok/s ceiling). Actual measured VRAM reads per token in `UD-IQ2_XXS` are **2.044 GB/tok** (87% dense trunk + `output.weight`), placing the **absolute batch=1 hardware speed-of-light ceiling on RTX 3050 at `163.54 / 2.044 = 80.0 tok/s`** (`12.5 ms/tok`). Breaking 100 tok/s requires compressing the 1.78 GB dense trunk + `output.weight` to <=1.0 GB/tok or achieving >=2.2x net speculative speedup without verify-batch blowup.

## 2. Measured Context / Throughput / Quality Frontier (Hostile Audit)

| Engine & Config | Context (Cap / Tested) | Verified Decode tok/s | Peak VRAM | Shared GPU Delta | Host RAM Peak | Held-Out PPL | Quality / Audit Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `llama.cpp` Baseline 256 (`--cpu-moe`) | 128K / 10K | **11.85** | 5993 MiB | — | ~15.5 GiB | **4.6255 ± 0.35** | **PASS (baseline reference)** |
| `llama.cpp` Baseline 256 (`-np 1`) | 1M / 45 tok | 1.05–1.42 | 5981 MiB | — | ~15.4 GiB | 4.6255 | runs, too slow for 1M prefill |
| Colibri v2.4 + `kv_compact.h` Baseline 256 (`Q38_KV=q4`) | **1M cap** / 64 tok | **2.43** | 3073 MiB | +106 MiB | 12.10 GiB | — | **PASS parity** (100% token-identical to f16 at 32K) |
| `llama-server` REAP96 `draft-mtp n=1` (`-ngl 99`) | 4K / 280 tok | **42.86** (53.53 on 128t) | 5587 MiB | +190.5 MiB | 13.89 GiB | **5.7029 ± 0.46** (+23.3%) | **FAIL quality** (1/3 coding+reasoning; SyntaxError + math err) |
| Colibri `qwen38` + `kv_compact` REAP96 (`q4`, short loop) | 1M cap / 64 tok | *69.04*\* | 5611 MiB | +99.8 MiB | 8.94 GiB | 5.7029 | **REFUTED**: degenerate repetition loop + lazy 8K KV only |
| Colibri `qwen38` + `kv_compact` REAP96 (`q4`, 280t code) | 1M cap / 280 tok | **22.51** (`88.4%` hit) | 4585 MiB | +108.0 MiB | 10.93 GiB | 5.7029 | **FAIL quality** (broken markdown/grammar; Shared >64 MiB) |
| Colibri `qwen38` + `kv_compact` REAP96 (`seal2`, 280t code) | 1M cap / 280 tok | **24.11** (`89.2%` hit) | 4523 MiB | +108.0 MiB | 10.72 GiB | 5.7029 | **FAIL quality** (PPL +23.3%; Shared >64 MiB) |
| Colibri `qwen38` + `kv_compact` REAP96 (`q4`, **32K NIAH**) | 1M cap / **32K real** | **TIMEOUT (>480s)** | 4660 MiB | +222.0 MiB | **15.712 GiB** | — | **FAIL**: 0% recall, `+2778.8 MiB` swap thrash, `<67 tok/s` prefill |

## 3. Quality Gate Audit (256-Expert Baseline vs REAP128 / REAP104 / REAP96)

| Variant | Held-Out PPL (`llama-perplexity`, 2048 tok) | PPL Delta | 40-Layer REAP Mean / Min Cosine | Layers <0.95 | 6 GB VRAM Fit (`-ngl 99`) | Cosine >=0.985 Gate |
|---|---:|---:|---|---:|---|---|
| **Baseline 256** | **4.6255 ± 0.349** | — | 1.0000 / 1.0000 | 0 | No (8.67 GiB experts) | PASS |
| **REAP 128** | **5.0610 ± 0.384** | **+9.42%** | 0.9755 / 0.9371 (L21) | 1 | **NO** (5991 MiB + 966 MiB Shared) | **FAIL** |
| **REAP 104** | **5.5811 ± 0.443** | **+20.66%** | 0.9489 / 0.9013 (L21) | 19 | Marginal (5613–5797 MiB) | **FAIL** |
| **REAP 96** | **5.7029 ± 0.456** | **+23.29%** | 0.9372 / 0.8915 (L21) | 27 | Yes (5333–5587 MiB) | **FAIL** |

## 4. Wall-1 (1M Context) & Wall-2 (100 tok/s) Verified Findings

- **Wall-1 (Colibri `kv_compact.h`):** Genuine engineering win for context capacity — eliminates full-1M FP32 host/device KV mirrors via lazy 8192-tok chunks (`q4_0` ~5.95 GiB / `seal2` ~3.29 GiB @ 1M) + 80 MiB fixed active VRAM slab, achieving 100% token-identical parity to `f16` at 32K while cutting RSS 6.57 -> 3.28 GiB. **However**, on a real non-repeating 32K prompt, Colibri's prefill hit host RAM exhaustion (`15.712 GiB` used, `+2.78 GiB` Windows pagefile thrash, `<67 tok/s` prefill) and timed out at 480s, meaning real cold 1,048,576-token prefill + 10/50/90% NIAH is **NOT YET VERIFIED / NOT VIABLE** on this 16 GB host without reducing host RAM pressure and accelerating prefill.
- **Wall-2 (REAP + Speed):** Custom CUDA v3 kernel (`lod_bitplane_gemv_v3.cu`) genuinely hits **153.02 GB/s (93.7% peak)** and **4.90x** speedup on 9-expert MoE (`max_abs=0.0`). In live engines, REAP96 reached **42.86 tok/s** (`llama-server` `draft-mtp n=1`, 280 tok) and **22.51–24.11 tok/s** (Colibri 280-tok diverse coding), while the headline **69.04 tok/s** was an artifact of a degenerate repetition loop. More fundamentally, uniform REAP slicing to `M<=128` fails the `0.985` cosine gate and degrades PPL by +9.4% to +23.3%.

## 5. Final Hostile Verdict

| Target Gate | Status | Evidence |
|---|---|---|
| 1M context allocation without OOM | **PASS (lazy cap only)** | Colibri `Q38_MAXT=1048576` (`q4`/`seal2`) boots & generates on short prompts in <=4.6 GiB VRAM |
| Real 1,048,576-token non-repeating prefill + 10/50/90% NIAH | **FAIL** | Timed out at 480s on 32K non-repeating NIAH (`15.71 GiB` RAM, `+2.78 GiB` swap thrash, 0% recall) |
| >=100 tok/s real >=256-tok wall-clock decode | **FAIL** | Best valid 280-tok decode: **42.86 tok/s** (`llama-server` REAP96 MTP-1); physical ceiling on `UD-IQ2_XXS` is **80.0 tok/s** |
| Output cosine >=0.985 & PPL/coding parity | **FAIL** | REAP128/104/96 min cosine `0.937/0.901/0.892`, PPL `+9.4%/+20.7%/+23.3%`, REAP96 coding+reasoning `1/3` |
| 10 Hz VRAM <=6050 MiB / Shared ~0 / RAM <=14.5 GiB | **PARTIAL FAIL** | Dedicated VRAM passes (`4523–5587 MiB`), but WDDM Shared GPU delta `+108–222 MiB` (>64 MiB) and 32K prefill hits `15.71 GiB` RAM |
