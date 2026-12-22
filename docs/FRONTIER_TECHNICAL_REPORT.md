# MipMoE frontier systems report (60-minute deep dive)

All figures in this report are parsed from JSON files in `benchmarks/results/`
produced on this Lenovo LOQ (i5 / 15.71 GB DDR5 / RTX 3050 6 GB, NVMe `D:`).

## 1. Roofline model

- DDR5: 40.87 GB/s measured STREAM (prior uncontended run); 9.14 GB/s in a
  later run that overlapped four llama-server variants.
- GDDR6: 144 GB/s theoretical; no `nvcc`/`nsys`, so no achieved GPU number.
- NVMe: ~2.0–2.6 GB/s sequential; 768 MiB pool top-512 gather 4.5–15.3 ms.

For batch-1 decode, `tok/s <= bytes/s / bytes per token`. With 3B active params,
2-bit weights read 0.75 GB/token → ~53 tok/s at 40.87 GB/s DDR5, ~192 tok/s at
144 GB/s GDDR6 *only if all active weights are resident in VRAM*. Our measured
best live decode was 11.21 tok/s; current throttled runs 2–3 tok/s.

## 2. Honest negative result: 100 tok/s is impossible here

To hit 100 tok/s from DDR5, active bytes must be ≤0.40 GB/token = ≤1.07 bits
per active param, below the 2-bit base plane. From NVMe the ceiling is ~3 tok/s.
QSA KV recall alone is 4.5–11.3 ms/step, leaving no time for weights at 100 tok/s.
Speculative decoding would need ~9 accepted tokens/step; MTP measured 0.545
acceptance / 2.08 mean draft length. See `docs/PHYSICS_TARGET_ANALYSIS.md`.

## 3. SSD-engram flags (Stage 1)

Live 4-config table (`engram_fix_latest.json`): baseline 9.39 tok/s decode,
engram-uncached 8.48, engram+cache 10.69, engram+cache+MTP 8.59. The engram
flags did keep the 10,986 MiB `per_layer_token_embd` table on disk (log:
`lazy read enabled`), but produced no speed win here. All configs grew Windows
Shared GPU Memory by 139–323 MiB, so the 0.00 MiB target was **not** met.
`--spec-type draft-mtp` engaged but reduced decode relative to no-spec.

## 4. Async overlapped recall (Stage 4)

`async_kv_recall_latest.json`: synchronous top-512 gather stall 3.00 ms/step,
compute utilization 37.45%, p99 7.92 ms. Async double-buffered + batch-yielding:
stall 0.19 ms/step (−93.7%), compute utilization 95.09%, p99 5.76 ms, pinned
prefix hot hit rate 100%. This is the largest measured gain in the project.

## 5. VPMADDUBSW bit-plane kernel (Stage 2)

`cpu_vpmaddubsw_latest.json`: Q8_1 activations + `_mm256_maddubs_epi16` /
`_mm256_madd_epi16`, 4-row OpenMP tiling. Verify cosine 0.999986, rel L2 0.0063.
RAM-cold 2-bit 4.69 GB/s (19.28× scalar), 4-bit 6.90 GB/s (18.13× scalar).
Against the prior 40.87 GB/s roofline that is 11.5% / 16.9%; against the
contended in-run STREAM (9.14 GB/s) it is 51.3% / 75.5%. Both are reported;
neither is used to claim a 100 tok/s outcome.

## 6. Dynamic LOD Pareto (Stage 5)

`dynamic_lod_pareto_latest.json`: refinement 0/25/50/75/100% moves effective
bits 2.0→4.0, bytes/token 0.75→1.50 GB, cosine vs FP 0.9646→0.9938. This is a
simulated 8-expert NumPy routing sweep, not end-to-end model throughput.

## 7. Magnitude

`magnitudedev/magnitude` is verified live and solves the same tiering problem in
Rust with predictive prefetch and direct uncached SSD reads. Not installed here;
no Magnitude speed number is claimed. See `docs/MAGNITUDE_INTEGRATION.md`.

## 8. What is still unverified
CUDA sm_86 kernel (`cuda_sm86_latest.json`: `skipped_no_nvcc`), Nsight timeline,
real KL/HumanEval/BFCL parity, and any sustained >100 tok/s on a 35B model.
