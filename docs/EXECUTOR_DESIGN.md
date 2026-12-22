# Persistent Async Executor - design decision record

Status: design. Numbers are from this machine (16 GB RAM, RTX 3050 6 GB) and
docs/PHASE0_EXECUTION_LOG.md.

## Why

At 1M context with the current defaults the decode graph is ~160 ms
(compute ~110, copies ~50). With 4K used tokens it is ~900 ms
(compute ~585, copies ~348). Prefill graphs run at ~13 s per 256 tokens
(compute ~4.4 s, copies ~9 s). The copies are expert uploads and slot maps; the
scheduler executes copy and compute back to back on the same stream, so they never
overlap.

## What can overlap

The transformer chain is sequential: attention of layer L+1 needs the MoE output of
layer L, and the next decode step needs the sampled token. So kernel-level overlap
across layers is mostly not possible. The overlap that is provably independent:

1. H2D expert upload for layer L+1 while layer L computes. The upload writes the
   cache bank, which layer L already reads; layer L+1 reads it only after the event.
   Needs a second stream plus per-bank events and deferred reuse.
2. D2H slot-map read of layer L while the GPU runs unrelated work. Today the host
   is blocked on a full backend sync per layer (40 per token).
3. Prefill: the copy of the next split's weights overlaps the current split's
   matmul. Measured headroom: a 13 s graph is 9 s copies + 4.4 s compute, so the
   best case is ~9 s (-30%) unless the upload itself is faster.

Not overlappable: CPU MoE of layer L with GPU attention of layer L+1 (dependency),
cross-token decode work (dependency through sampling).

## Ceiling

If all copies overlapped perfectly: prefill graphs ~9 s instead of 13 s, decode
~110 ms instead of 160 ms at 45 tokens. That is 1.4x, not the 20x the objective
needs. It is still worth doing, but it does not change the conclusion that the
remaining gap needs active-byte cuts or a different model.

## Components

- Job graph: nodes are {op, backend, inputs, outputs, placement}, edges are
  happens-before. Built from the llama.cpp split list at first.
- Streams: one compute stream per device, one copy stream per device, events per
  buffer version.
- Placement table: tensor -> {VRAM, pinned host, pageable host, NVMe}. Explicit,
  versioned, validated against the measured buffer types.
- Worker: one persistent host thread per backend plus a submission thread; no
  per-layer synchronize in the steady state.
- Lifetime: buffers carry a version; a copy may only reuse a buffer after the
  event of its last reader.

## Slices and gates

- S1: copy stream + events for the expert upload path in the MoE cache. Gate:
  GGML_SPLIT_TIMING shows copies overlapping compute, decode at 1M not slower,
  canonical PPL within noise of 4.8899, 1M needle recalled.
- S2: prefetch depth 2 (upload layer L+1 during L) at 4K used tokens. Gate: same
  plus measured graph time drop.
- S3: move the slot-map planning off the critical path (pinned staging buffer,
  event instead of full sync). Gate: same.
- S4: placement table for experts/PLE/KV. Gate: same plus RAM headroom.

## Risks

- Buffer reuse across streams: a missed event corrupts weights silently. Every
  slice needs the PPL gate, not only speed.
- Windows WDDM copy engines: measured with overlap_bench.cu (512 MiB pinned H2D,
  one compute kernel): compute 1663.4 ms, copy 41.7 ms (12.9 GB/s), serial 1708.3 ms,
  two streams 1671.6 ms - 88% of the copy hidden. Overlap works on this driver, so
  S1 is viable.
- The PCIe link is shared: overlapping a copy with compute does not raise the
  total bandwidth, it only hides latency when one side is idle.

## S1 gate result (2026-12-19)

The copy stream for async H2D uploads was implemented in ggml-cuda.cu
(copy stream + upload event, compute stream waits on the event, synchronize covers
both streams) and built. It does not pay off in the real path:

- 4K prompt prefill graphs: 13964 / 13158 ms vs 13418 / 13175 ms before - unchanged.
  The uploads are pageable H2D (only ~1 GB of the 8880 MiB of experts can be pinned
  on 16 GB RAM), and the host blocks in the copy while the driver stages them, so
  there is no idle compute to hide them behind.
- Short-context decode regressed: 550-730 ms vs 160 ms at 45 tokens.
- PPL and needle parts of the gate were not needed: the change fails the overlap
  criterion and was reverted.

The microbenchmark overlap (88%) needs a fully pinned source buffer, which the
16 GB RAM budget does not allow at 1M. Overlap is not reachable on this machine
without more pinned memory.

After the revert, the same 45-token run measured 506-634 ms/token with only
132 MiB of experts pinned. The earlier 160 ms run had 1254 MiB pinned. Short-context
decode speed is dominated by how much expert memory the loader could pin, which
depends on free RAM at load, not on the code state.

