# Proven repos & papers — reverse-engineering targets

Verification policy: a lead found in conversation is **not** a citation. Entries
below are marked by what was actually opened on 2026-12-04. Anything marked
UNVERIFIED must be opened before you cite it in a README, interview, or blog post.

## Verified live (opened during build)

| Source | URL | Mechanism to study |
|---|---|---|
| ggml-org/llama.cpp (v1.0.0) | https://github.com/ggml-org/llama.cpp | Verified live 2026-12-04: repo declares v1.0.0 and documents `llama serve` as the server CLI. Mainline GGUF runtime; CPU MoE offload, MoE cache, MTP speculation. Check the installed build with `probe_llama_server_flags()` before passing any flag — names move between releases. |
| martianacademy/deimos-stream | https://github.com/martianacademy/deimos-stream | MIT. Disjoint TinyLFU VRAM slots, zero-PCIe C++17 Q8_1 x Q4 AVX2/NEON miss engine, `madvise(MADV_DONTNEED)`, `__dp4a` CUDA kernels, MTP/n-gram speculative verification, OpenAI-compatible `serve`. Published benchmarks: 35B MoE on a 15 GB T4 at 29-47 tok/s across VRAM tiers; 422 tok/s OLMoE on M4 Max. |
| HybriMoE (DAC 2025) | https://arxiv.org/abs/2504.05897 | Dynamic intra-layer CPU/GPU scheduling, impact-driven inter-layer prefetch, score-based cache. 1.33x prefill / 1.70x decode over the prior hybrid framework. Implemented on kTransformers. |
| kvcache-ai/ktransformers | https://github.com/kvcache-ai/ktransformers | Production hybrid CPU-GPU MoE kernel injection; NUMA-aware CPU dispatch. |

## UNVERIFIED leads from prior context — open before citing

| Claimed source | Claimed URL/ID | Why it matters to MipMoE |
|---|---|---|
| MixMoMo | https://arxiv.org/html/2611.33981 | Quality-constrained 2/4/8/16-bit expert assignment; claimed 3.72x over uniform Q4_0 |
| DPA-MoE (EMNLP Findings 2026) | https://aclanthology.org/2026.findings-emnlp.1076/ | Training-free runtime precision from router gates + offline residual LUT |
| PagedMoE | https://arxiv.org/html/2611.03173v1 | Cross-precision expert caching via shared bit-plane pages |
| Rimuru | https://arxiv.org/pdf/2610.40305 | Elastic unified KV/expert memory offloading |
| ReSkill (Amazon Science) | arXiv:2606.01619 | RL-in-the-loop skill versioning / co-evolution |
| kanyun-inc/reskill | https://github.com/kanyun-inc/reskill | Declarative `skills.json` package management |

These are plausible and directionally consistent with our design, but they were not
reachable/checked in this environment. Treat them as reading list items, not evidence.

## Recommended study order
1. Run `python benchmarks/roofline.py` on your host. Record the ceilings.
2. Run llama.cpp with a real MoE across several `--moe-cache-mib` values; record hit rate and tok/s.
3. Read `deimos-stream`'s disjoint cache + CPU miss engine and compare hit-rate strategy.
4. Read HybriMoE's scheduling/prefetch rules; port the scoring idea into `engine/scheduler/`.
5. Only then touch the bit-plane kernels. Measure achieved GB/s vs the roofline you recorded in step 1.
