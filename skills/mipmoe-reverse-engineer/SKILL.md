---
name: mipmoe-reverse-engineer
version: 3.0.0
description: Study proven MoE offloading/precision implementations and fold only verified techniques into MipMoE with roofline evidence.
---

# MipMoE Reverse-Engineering Protocol (Phase 1–2 rules)

1. **Baseline first.** Run `python benchmarks/roofline.py`, `pytest -v`, and the native `--stream` / `--bench` before any optimization. Record the machine's measured ceilings.
2. **Read upstream source, not summaries.** Targets verified live on 2026-12-04:
   - `ggml-org/llama.cpp` — MoE cache and hybrid CPU offload flags. Confirm exact flag names in the installed build (`probe_llama_server_flags()`); never assume a flag exists.
   - `martianacademy/deimos-stream` — disjoint TinyLFU VRAM slots, zero-PCIe CPU miss engine, `madvise(MADV_DONTNEED)`, MTP/n-gram drafting.
   - `PKU-SEC-Lab/HybriMoE` (arXiv:2504.05897) — dynamic intra-layer scheduling, impact-driven lookahead, score-based caching.
   Anything else is `[confirm before citing]`.
3. **Every optimization PR reports:** bytes read per token, achieved GB/s vs measured roofline, peak VRAM/RAM, bit-exactness where applicable, and output parity against the Python oracle.
4. **Trace, don't guess.** Use `python benchmarks/trace_replay.py` for cache policy claims; its JSON clearly says "synthetic seeded trace replay".

## Evolved Failure Patches
- [v3.0.0] Baseline: group-wise `group_size=128` is the canonical bit-plane layout; CUDA source is source-aligned but unverified without `nvcc`.
