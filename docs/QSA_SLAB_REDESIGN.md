# QSA dynamic KV slab: source-grounded redesign plan

Status: REVISED 2026-12-18 after source inspection. Basis: the self-built llama.cpp
at `tools/llama_src` (native-ISA build validated at 10.24 tok/s, 128K).

## VERIFIED FINDING: Phase A already exists upstream

`qwen4exp.cpp:858-869` and `:956-981`: the QSA path builds a per-group row list
(`qsa_top_k_rows` -> `ggml_internal_top_k_rows`) consumed by
`ggml_flash_attn_ext_rows`, and the source comment states "flash attention reads
only the listed rows, so the other sequences of a unified cache cost nothing".
The fused KV-row / top-k-mask path (`cparams.fused_kv_rows`,
`fused_top_k_mask`) is the gather a slab would implement, already fused into
flash attention. A separate VRAM slab would therefore NOT reduce KV read traffic.

What still costs time at 1M, in order:
1. routed-expert streaming (8.67 GiB arena vs ~4.2 GiB VRAM) - dominant,
   measured via the CPU pool timings and the cpu-share sweep;
2. indexer scoring over all pooled keys (O(ctx) per step; ~19 MB/layer at q4_0);
3. KV storage residency (the full cache must stay addressable in host RAM).

Phases B (quantized cold store) and C (expert/slab co-scheduling) remain valid
memory levers; Phase A is cancelled as redundant.

## What llama.cpp does today (verified in source)

- QSA block selection produces `top_k` indices on device (`llama-graph.cpp:3726-3770`).
- `build_top_k_mask` does NOT gather blocks: it builds a sparse KQ mask by
  `ggml_set_rows` over the full-context mask (`llama-graph.cpp:3750-3770`).
- Attention then runs `build_attn_mha(q, k, v, kq_mask_top_k, ...)` over the
  **full KV tensor** (`llama-graph.cpp:3825`), so the KV storage must hold every
  position and the attention kernel walks it (flash-attention skips fully
  masked tiles, but the KV bytes still have to be resident and addressable).
- KV for attention layers lives in `llama_memory_hybrid` (KV) plus
  `llama_memory_hybrid_idx` (indexer keys, `llama-memory-hybrid-idx.cpp:19-72`).

## Measured facts that size the design

| Quantity | Value | Artifact |
|---|---:|---|
| Full 1M KV, `Q3_K` rows (host KV tier) | 4.297 GiB | 10 layers x 1024 values x 110/256 bytes x 1,048,576 |
| Full 1M KV, q4_0 (llama.cpp) | ~5.6-7 GiB | `qsa_mmu_accounting_latest.json` |
| Indexer keys (int8) | 320 MiB | `qsa_mmu.py` |
| 1M decode, current best | 1.598 tok/s | `M39_1m_cpu_share` |

## Proposed design (three phases)

### Phase A - slab for the ACTIVE blocks only (bounded, testable)
1. Keep the existing KV cache as the cold store (host RAM, `-nkvo`).
2. Add a small VRAM slab (target 192-256 MiB) holding the current step's
   top-512 blocks for the 10 QSA layers.
3. After `top_k` is computed, run a gather kernel that copies the selected
   blocks into the slab (from the cold store, async on a side stream).
4. Replace the masked full-KV attention with attention over the slab, remapping
   `top_k` cell indices to slab rows.
- Patch points: `build_top_k_mask` (`llama-graph.cpp:3738`), `build_attn_mha`
  call (`:3825`), a new ggml op for the gather, KV cache accessors in
  `llama-kv-cache.cpp`.
- Expected gain: removes PCIe reads of the non-selected KV at 1M. Measured KV
  read traffic is the second-largest 1M cost after expert streaming.
- Risk: data-dependent gather inside the graph needs the gather to run after
  `top_k` and before attention - same stream, so ordering is simple; the
  double-buffer per layer is the main complexity.

### Phase B - quantized cold store
Built as the host KV tier (`MIPMOE_KV_TIER=1`): rows outside a raw window are stored as ggml `Q3_K` (3.44 bits per
value) and decoded on read.

### Phase C - expert/slab co-scheduling
With KV off the VRAM budget, assign the freed VRAM to the MoE expert cache and
re-tune `--moe-cache-mib` and `--moe-cache-cpu-share` (both measured to matter:
cpu-share 1.0 gave +73% at 1M).

## Kill switches / gates
- Gate A: slab path token-identical to the mask path on 32K, then measured at 1M
  with the same needle prompt. Revert if cosine < 0.985 or tok/s does not improve.
- Never merge a change that breaks the verified 128K fallback (11.85 tok/s).

## Honest expectation
The slab targets the KV half of the 1M cost. Expert streaming (8.67 GiB over
PCIe) remains the dominant cost, so the slab is expected to give a fraction of a
speedup, not reach 100 tok/s. The 100 tok/s target additionally requires the
expert arena to be VRAM-resident, which this 6 GB card cannot hold.
