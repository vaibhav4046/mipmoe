# Contributing to Apex

Apex is a **bandwidth-honest** local MoE inference and research harness. We value reproducible measurements, clean falsifications, and minimal working code over hype.

> **Negative results are first-class contributions.** If you test a kernel, codec, or pruning idea on real weights and prove it fails the quality gate or bandwidth roofline, submit the PR or benchmark issue with raw JSON artifacts. Killing dead ends publicly saves the entire local-AI community weeks of wasted effort.

---

## The Anti-Hype Contract (Required for Every PR)

1. **Zero fabricated or extrapolated numbers.** Every `GB/s`, `tok/s`, `MiB`, `cosine`, or `PPL` figure must come verbatim from a command you ran on real hardware, backed by a committed JSON/log artifact under `benchmarks/results/`.
2. **Never extrapolate microbenchmarks into end-to-end throughput.** A `153.02 GB/s` DRAM-resident GEMV kernel or a `0.0704 ms/L` MoE-only dispatch is a **kernel roofline**, not sustained end-to-end `tok/s`. Label the measurement scope explicitly.
3. **Label synthetic/mock modes visibly.** Code and JSON outputs that use synthetic activations or mock backends must state `"synthetic"` or `"mock"` in their output schema.
4. **Enforce quality and memory gates.**
   - Default output cosine gate on real weights: **`>= 0.985`** (or explicit NIAH pass / PPL parity vs. unpruned baseline).
   - Numerical kernel parity vs. reference: **`0` mismatches** (exact bit-plane ops) or **`max_abs <= 1e-4`** (floating-point paths).
   - Consumer laptop safety envelope (6 GiB VRAM / 16 GiB RAM reference host): **`VRAM <= 6050 MiB`**, **`RAM <= 14.5 GiB`**, no silent Windows Shared GPU Memory spill.

---

## Development Setup

```powershell
git clone https://github.com/<your-fork>/apex_harness.git
cd apex
python -m pip install -e ".[dev]"
playwright install chromium   # only needed for interactive UI loop in verify_all.py
```

Run the full zero-weights verification gate before opening a PR:

```powershell
pytest -q
python scripts/verify_all.py
```

Check your local hardware roofline and environment readiness:

```powershell
python scripts/launch.py --check-env
python benchmarks/roofline.py
```

---

## Four High-Impact Ways to Contribute

### 1. Submit Hardware Roofline & Live Inference Benchmarks
We want verified measurements across consumer GPUs (RTX 3060/4060/4070/5060, AMD RX 7600–7900, Apple M1–M4 Unified Memory, Intel Arc).

1. Run the hardware roofline probe:
   ```powershell
   python benchmarks/roofline.py
   ```
2. If you have CUDA (`nvcc`), build and run the memory peak + v3 kernel benchmark:
   ```powershell
   engine\kernels\build_v3.bat
   ```
3. Open a **[Benchmark Submission](.github/ISSUE_TEMPLATE/benchmark_submission.md)** issue with your unedited JSON output.

### 2. Add or Optimize GPU / CPU Kernels (`engine/kernels/`)
Current native kernels live in `engine/kernels/`:
- `lod_bitplane_gemv_v3.cu` — CUDA `uint4` vectorized, fused gate/up, batched 9-expert CUDA Graph kernel (`153.02 GB/s` DRAM-resident 4-bit on RTX 3050 `sm_86`, **93.7%** of measured `163.36 GB/s` peak read BW).
- `cpu_avx2_lod.cpp` — AVX2+FMA LOD GEMV baseline + OpenMP STREAM probe.
- `stream_peak.cu` — Hardware VRAM peak read/copy roofline probe.

**Wanted ports:**
- **HIP / ROCm** port of `lod_bitplane_gemv_v3.cu` for RDNA3/RDNA4 consumer GPUs.
- **Metal (MSL)** port for Apple Silicon unified memory.
- **AVX-512 / ARM NEON (i8mm/dotprod)** unpack+FMA kernels that beat our current AVX2 byte-unpacking bottleneck.

Every kernel PR must include:
- A standalone reference parity test (`--verify`) reporting `max_abs`, `max_rel`, and mismatch count.
- Both L2-sized (`M=4096, K=4096`) and cache-busting DRAM-resident (`M=16384, K=4096`) bandwidth numbers vs. `stream_peak`.

### 3. Add KV Codecs & QSA Engine Integrations (`engine/kv/`)
- `engine/kv/qsa_mmu.py` & `engine/kv/qsa_paged_kv.py` — VRAM-pinned indexer + RAM/NVMe paging prototype.

**Wanted contributions:**
- Higher-cosine (`> 0.985`) sub-3 bpw KV codecs (e.g., Hadamard rotation / PolarQuant / vector-quantized QSA blocks) benchmarked against the ggml `Q3_K` rows of the host KV tier.
- Direct C/CUDA integration of compact QSA-only KV into `llama.cpp` or `Colibri` forks so 1M context fits under 14.5 GiB RAM without dense 41-layer allocation.

### 4. Add MoE / QSA Model Profiles & REAP Saliency Profiles
- Model profiles live in `configs/model_registry.json`.
- 40-layer saliency profiling and zero-loss raw-byte GGUF slicing live in:
  - `scripts/reap_40layer_profile.py`
  - `scripts/gguf_reap_slice.py`

**Wanted contributions:**
- Verified profiles for new sparse MoE / hybrid linear-attention models (e.g., Qwen3-Next, DeepSeek-V3/R1-lite, Mixtral, GLM-MoE) with exact layer geometry (`gdn_linear_layers`, `qsa_layers`, `n_experts`, `n_active_experts`, routed bytes).
- Post-REAP lightweight healing (e.g., layer-21 targeted calibration or router-only fine-tuning) that pushes 40-layer `M=128` min-layer cosine from `0.9371` past `0.985`.

---

## Pull Request Process

1. Open an issue first for large kernel/codec proposals using the [Kernel or Codec Proposal](.github/ISSUE_TEMPLATE/kernel_or_codec_proposal.md) template with your roofline math and kill criteria.
2. Keep diffs focused and minimal. Do not add speculative abstractions or unused dependencies.
3. Run `pytest -q` and `python scripts/verify_all.py`, and fill out the [Pull Request Template](.github/PULL_REQUEST_TEMPLATE.md) with verbatim output.
