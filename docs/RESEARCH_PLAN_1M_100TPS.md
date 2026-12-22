# Research plan: 1M context @ 100 tok/s (three-agent swarm synthesis)

Date: 2026-12-18. Method: three independent read-only subagents, each grounded in
this workspace's real artifacts. No implementation was done this round.
Evidence sources are cited per claim; subagent briefs are summarized, not trusted blindly.

## Question 1: Minimum 1M KV (agent: 1M KV minimal design)

**Finding: KV is no longer the binding wall for 1M.**
- Minimum quality-preserving design: quantized KV on the 10 QSA layers +
  int8 pooled indexer + fp16 DeltaNet state, in host RAM.
- Correction accepted: the earlier 350 MiB pinned figure is low by ~100-260 MiB
  because the C engine keeps one 128-dim K head per attention layer.
- **The real wall is prefill staging**: 15.712 GiB host RAM measured at only 32K
  prefill (PARETO_FRONTIER_REPORT.md), plus expert streaming.
The host KV tier (`MIPMOE_KV_TIER=1`) implements this design. It stores cold rows as ggml `Q3_K`.

## Question 2: Quality-preserving expert pruning to <= 4.2 GiB (agent: pruning)

**Finding: no measured path passes the quality gate.**
- Full-model REAP measurements (VERIFICATION_EVIDENCE.json:34-83):
  M=128 (4.335 GiB): PPL **+9.42%**, min-layer cosine **0.9371 at layer 21**;
  M=104: +20.66%; M=96: +23.29% and 1/3 coding cases pass.
- M=124 is the exact 4.2 GiB point and is worse than M=128 by monotonicity.
- 39/40 layers are >=0.95 at M=128: the failure is **localized to layer 21**.
- Healing (router LoRA ~40 MiB, per-expert scales, layer-21 targeted) is
  proposed in the docs but **never run on real weights**; the only router
  calibration number in the repo is explicitly synthetic.
- Corrections to pasted claims: +9.4% PPL is M=128, not REAP96; the
  DenseCompact GGUF has no quality measurement on disk at all.

Ranked: REAP + L21 healing (conditional GO for one bounded experiment,
kill if L21 cosine < 0.97 after healing) > domain masks (layer-0 only) >
gate-first (passes at 0.988 but only 26.7%) > MoBE/SLBF/dtANS/ACE (falsified).

## Question 3: Kernel gap 136.31 -> 163.4 GB/s (agent: kernel)

**Finding: latency hiding, not bandwidth, spills, or ALU saturation.**
- cuobjdump on the shipped binary: 96 registers, **0 spills**, 2 blocks/SM =
  **16 warps = 33% occupancy** (register-limited; smem would allow 6 blocks).
- Issue efficiency = **0.51** for both 2-bit and 4-bit; no pipe exceeds ~50%.
- Little's law: to reach 95% you need ~0.66 outstanding 512-B loads per warp
  vs ~0.58 today: only **+20% in-flight bytes** required.
- Correction to my earlier label: **L2 is 1.50 MiB** - nothing is L2-resident;
  the "L2-cached" arm difference was grid/tail effect.

Ranked: (1) ROWS_PER_WARP 2->4 for 4-bit (+8-13%), (2) register double
buffering of next-iteration loads (+8-15%), (3) fix 16-way STS staging bank
conflict (+2-6%), (4) I2FP->mantissa-OR trick (+2-5%), (5) occupancy via
register reduction (high risk). Projected after 1+2+3: **~158-163 GB/s
(97-100%)**, DRAM-capped; a practical ceiling of ~155-160 GB/s for GEMV access
patterns is possible.

## Cross-cutting conclusion

All three briefs agree on the shape of the answer: the memory systems are
fixable in software (KV fits, kernel projects to ~95% of peak), but **quality**
is the harsh constraint - the pruning path needs an unproven L21 healing
experiment, and sub-2-bit KV needs a trellis encoder port. The 100 tok/s at 1M
target therefore remains unproven, with a concrete experiment queue rather
than a verdict of physical impossibility for every component.

## Experiment queue (highest expected information gain first)
1. v3 kernel: rpw=4 (4-bit) + double buffering -> re-measure GB/s (fast, low risk).
2. Quantized cold KV in host RAM (done: the host KV tier).
3. End-to-end recall with the cold KV at 32K/128K (quality gate).
4. Bounded L21 healing on REAP128 -> min-layer cosine.
5. GPU indexer for 1M retrieval.
