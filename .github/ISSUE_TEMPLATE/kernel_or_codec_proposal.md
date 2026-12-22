---
name: Kernel, Codec, or Model Profile Proposal
about: Propose a new GPU/CPU kernel, KV codec, pruning method, or MoE model profile
title: "[proposal] "
labels: ["enhancement", "research"]
assignees: []
---

## Hypothesis & Target Wall
Which physical bottleneck does this attack?
- [ ] **Wall-1 (Context / KV memory):** e.g., sub-3 bpw QSA KV codec, paging, indexer
- [ ] **Wall-2 (Weight bandwidth / VRAM residency):** e.g., CUDA/ROCm/Metal/AVX2/AVX-512 kernel, REAP slicing, quantization
- [ ] **Model Profile / Harness:** e.g., new MoE/QSA model in `configs/model_registry.json`

## Roofline Math First
Show the back-of-the-envelope physics before writing code:
```text
bytes_per_token_before = ...
bytes_per_token_after  = ...
target_pipe_bandwidth  = ... GB/s
theoretical_ceiling    = ... tok/s
```

## Falsification Gate (Kill Criteria)
Like our `Probe A` (`MoBE-Delta-1Bit`) and `M9` (`SLBF`/`dtANS`/`ACE`) gates, what exact measurement will **falsify** this proposal so we stop early if it does not hold?
- **Quality gate:** (default: output cosine `>= 0.985` on real weights, or NIAH pass / no PPL collapse)
- **Numerical parity gate:** (e.g., `0` mismatches or `max_abs <= 1e-4` vs. reference)
- **Speed / Memory gate:** (e.g., beats existing `lod_bitplane_gemv_v3` `153.02 GB/s` DRAM-resident or cuts 1M KV below `3.008 GiB`)

## Proposed Files & Tests
- Implementation path(s):
- Benchmark script path:
- Unit / parity test path:
