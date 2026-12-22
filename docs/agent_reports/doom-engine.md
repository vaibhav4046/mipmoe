# doom-engine report (2026-12-21)

GPU work was run one benchmark at a time; `nvidia-smi` showed 0-73 MiB before each, 0 MiB at the end. Only processes
started here were stopped. Nothing was committed or pushed.

| Task | Status | Artifact | Key measured number |
|---|---|---|---|
| 1 fast-coding matrix + `--mode fast-coding` | DONE | `benchmarks/results/polystrata_fast_coding.json` (+ `_rerun.json`, `_single_sample.json`) | 128K swarm4 median server 9.4 / client 7.61 tok/s (the old single sample said 27.6) |
| 2 layer redundancy / Depth-Flux | DONE, prototype not built | `benchmarks/results/w2_layer_redundancy.json`, `docs/DEPTH_FLUX_STUDY.md` | 40 layers x 12 prompts; longest contiguous run with BI < 0.03 is 3 layers |
| 3 KVQSA open checks | PARTIAL | `benchmarks/results/w2_kvqsa_64m.json`, `docs/KVQSA_REA.md` | license: none granted; model RMS eps 1e-6 vs upstream trainer 1e-5; real-key recall BLOCKED |
| 4 ternary GEMV | DONE (CPU and CUDA both built and run) | `benchmarks/results/w2_ternary_vq_bench.json` | CPU AVX2 29.3 GB/s (8 threads, DRAM), CUDA sm_86 158.3 GB/s, bit-exact |
| 5 profiles + `doctor --deep` | DONE | `mipmoe/daemon/{profiles,preflight}.py`, tests | 27 tests pass, `doctor --deep` exit 0 |
| 9 nvfp4 retry | BLOCKED (host RAM) | `benchmarks/results/nvfp4_retry_gate.json` | 4.46 GiB free < 8 GiB, not retried |

## 1. Fast-coding matrix

Run: `benchmarks/polystrata_fast_coding_matrix.py` (PolyStrata engine behind its serve/server.py, `--kv q4_0`, MTP draft
block = engine default, warm `--expert-profile` (copy of `expert-profile-qwen4.txt`), `STRATA_RAM_KEEP_GIB=4`,
`--parallel 4`, coding prompts, 64 tokens). 3 runs per row after a discarded warm pass; medians, per-run values stored.
The existing file held one sample per row, so it was re-run and overwritten (the single-sample file is kept next to it).

| ctx | mode | server tok/s (runs) | client tok/s | VRAM MiB | shared-GPU growth MiB | RSS MiB | pagefile MiB | min host RAM avail MiB |
|---|---|---|---|---|---|---|---|---|
| 32K | single | 14.6 (11.4, 14.6, 17.6) | 13.75 | 4391 | 340 | 5498 | 0 | 3234 |
| 32K | swarm4 | 29.4 (28.0, 37.8, 29.4) | 24.62 | 4507 | 340 | 6335 | 0 | 2429 |
| 64K | single | 15.1 (12.5, 25.9, 15.1) | 14.76 | 4399 | 340 | 5382 | 0 | 3064 |
| 64K | swarm4 | 22.6 (15.0, 22.6, 26.0) | 18.30 | 4473 | 340 | 5612 | 0 | 2708 |
| 128K | single | 16.1 (12.2, 16.1, 20.4) | 15.78 | 4399 | 340 | 4888 | 0 | 3472 |
| 128K | swarm4 | 9.4 (7.1, 10.9, 9.4) | 7.61 | 4491 | 340 | 3354 | 64 | 2221 |

Reading it honestly:
- Server tok/s for swarm4 is the sum of per-request rates; client tok/s is total tokens over wall time and is the
  safer aggregate. Single stream and swarm aggregate are different numbers.
- The earlier 128K swarm4 figure (27.6 server / 15.42 client) is not reproduced: the median is 9.4 / 7.61. The best
  measured swarm4 aggregate is now 32K (24.62 client, 29.4 server). Host RAM was 8.7 GiB free at start (11.5 GiB is the
  recommended floor) and fell to 2.2 GiB at the low point; the 128K swarm4 row is the one that touched the pagefile.
  Variance across runs is large (64K single: 12.5 to 25.9).
- 40-70 tok/s was not measured.
- Shared-GPU growth is the NVIDIA adapter counter minus the pre-launch baseline; it read 340 MiB in every run.
- MTP: engine log "MTP window 8 (cumulative confidence threshold 0.52)". `--spec-type draft-mtp` is a llama-server flag;
  PolyStrata has no such flag and drafts by default.

Wiring (`mipmoe/cli.py`, `mipmoe/daemon/profiles.py`): `mipmoe serve --mode raw-1m|fast-coding`. `raw-1m` is the previous
1M default plus `MIPMOE_KV_TIER=1`. `fast-coding` selects PolyStrata, 128K, 4 slots, Q4_0 KV, RAM keep 4 GiB, and prints
the saved matrix (labelled "median of n_runs" or "ONE sample") read from the JSON at run time, the best saved swarm4
context, and the virtualized-1M pager command as the long-context fallback. With no saved JSON it prints no tok/s. It
needs a run config: `python benchmarks/polystrata_fast_coding_matrix.py --write-config-only` writes one to
`$MIPMOE_WORK_DIR`. With `--run`, pre-flight warnings print first and `--supervise` uses the profile's RAM floor.
Tests: `tests/test_profiles.py`.

## 2. Depth-Flux

The earlier "compile failed" was the capture helper running against the stock DLLs in `tools/llama`. With the fork build
(`tools/llama_src/build/bin`) all 12 captures (4 coding, 4 chat, 4 retrieval) succeeded, 534 s. Redundancy is scattered
(layers 19, 27, 30-32, 34-35, 38 below 0.02, next to 22/25/26/33/36 at 0.08-0.17), the three prompt classes correlate
0.94-0.99, and BI does not give an acceptance rate. This GGUF has `output_hc_*` tensors, so a plain logit lens would be
invalid. Prototype not built; reasons and what would change the call are in `docs/DEPTH_FLUX_STUDY.md` and the JSON.

## 3. KVQSA

- License: none granted for `kvqsa` (GitHub license API 404, `LICENSE`/`LICENSE.md`/`COPYING` 404, no root license
  file). Sibling `kvmem` and `kvmem-qw3` are Apache-2.0. No upstream code is copied.
- `STUDY_KV_LOCATION`: documented in `engine/README.md` (default `gpu`; `host` = KV in pinned host RAM;
  `STUDY_HOST_MAP=1` = zero-copy mapping). The reader is in no published source (searched all 946 text files of
  `kvmem/kvmem` and the whole `kvqsa` repo); an svg caption ("Index in GPU") disagrees with the patch (indexer caches
  follow the offload flag). Not run locally.
- RMSNorm epsilon: engine uses the model's `f_norm_rms_eps`; upstream trainer hardcodes 1e-5; our GGUF stores 1e-6.
  `engine/runtime/kvqsa_64m.h` default changed to 1e-6 (`kModelRmsEps`); `kvqsa_64m_test` rebuilt with MSVC and PASS.
- Recall vs exact scan on real Qwen4 indexer keys: BLOCKED. The layer tap exposes residual inputs, not indexer keys;
  a synthetic-key number would not be about this model and is not reported.

## 4. Ternary GEMV

`engine/kernels/ternary_lut_gemv.{h,cpp,cu}`; harness `benchmarks/bench_ternary_lut.py`. Format: 2-bit codes
{-1,0,+1} (2.0 bits/weight, not the 1.585-bit floor), one fp32 scale per row, int8 activations. CPU: `vpshufb` register
LUT then `vpsignb` (ternary multiply) and `vpmaddubsw`/`vpmaddwd`, no BF16/FP16 unpack, MSVC `/O2 /arch:AVX2 /openmp`
(g++ 16.1 on this host exits 1 silently in cc1plus, so MSVC was used). Bit-exact against a scalar reference (int32
dot and float output, memcmp) on every shape. 3 runs, medians:

| path | shape | GB/s (packed bytes) |
|---|---|---|
| CPU 8 threads, LUT | 64 MiB / 128 MiB (DRAM) | 29.1 / 28.9 (run 2: 29.3 / 29.2) |
| CPU 8 threads, arithmetic decode (`code-1`) | 64 MiB / 128 MiB | 29.9 / 26.9 |
| CPU read-only byte-sum ceiling, 8 threads | 128 MiB | 46.9 |
| CPU 1 thread, LUT | 16-128 MiB | about 10 |
| CUDA sm_86 dp4a (`__vsub4` decode) | 4 / 16 / 64 MiB | 124.1 / 150.3 / 158.3 (97% of 163.5 peak) |

The LUT and the arithmetic decode are equal within noise: the kernel is memory-bound. `nvcc` 13.5.37 is installed and
works (CLAUDE.md's "nvcc is NOT installed" is stale); the .cu was built and run, not left untested.
Projection (bytes / GB/s only, no KV, indexer, router, launch or sync; no ternary Qwen4 checkpoint exists): routed
experts alone 0.296 GB/token ternary-equivalent = 10.1 ms/token on the CPU path; all active weights 2.06 GB/token =
14.2 tok/s ceiling on CPU at 29.3 GB/s, 77 tok/s ceiling if everything were VRAM-resident (it does not fit). No speedup
over the existing repacked IQ2_XXS path (26.18 GB/s) is claimed: that path moves a different format and was not
re-measured here.

## 5. Profiles and pre-flight

`--profile 6gb-vram|4gb-vram` on `serve`: 4gb-vram = llama backend, 64K engine ctx, `--moe-cache-mib 64 -b 128 -ub 64`,
`MIPMOE_KV_TIER=1`, virtual-1m pager with a 32K hot window, 3584 MiB VRAM budget. The 3.5 GiB cap is a design budget:
no saved run measured that configuration, and the profile says `verified: no`.
`doctor --deep [--profile P]` adds checks that only PASS or WARN: sysmem fallback policy (unreadable from outside the
NVIDIA driver profile DB, so WARN until `MIPMOE_SYSMEM_FALLBACK_CONFIRMED=1`), desktop/other-process VRAM, free host RAM
vs 8 GiB (nvfp4) and 11.5 GiB (fast coding), nvfp4 retry gate. A raising probe becomes a WARN. Tests:
`tests/test_doctor_deep.py`.

Final gates: `python -m pytest tests/test_profiles.py tests/test_doctor_deep.py -q` -> 27 passed;
`python -m mipmoe doctor --deep` -> exit code 0 (also with `--profile 4gb-vram`); full suite earlier in the session:
1103 passed, 1 skipped.

## Not done / follow-ups
- nvfp4 expert-pool retry (item 9): host-RAM-gated; free RAM was 8.7 GiB only at the start of the matrix, which was used
  for the matrix, and 4.5 GiB afterwards.
- Real-key KVQSA recall; 4gb-vram VRAM measurement; a fast-coding re-run with >= 11.5 GiB free.
- CLAUDE.md still says nvcc is missing (not in this agent's file ownership).
