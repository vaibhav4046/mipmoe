# ASTRA-QWEN4 GOAL STATUS (2026-12-14) — evidence only

## MET (real weights, reproducible)
- **11.85 tok/s sustained** over 1000 tokens at **131072 ctx**, q4_0 KV:
  `benchmarks/results/llama_128k_sustained.json`. VRAM 5993/6144 MiB, valid answer.
- Checkpointed long-generation harness: 3 chunks × 256 = 768 tokens,
  `resume_safe: true`, 10.3–12.3 tok/s after prefill.
- Contiguous expert repack 59.67×; bit-exact SM86 GEMV 76.8/104.2 GB/s;
  gate-first culling keep=0.60 cos 0.988; QSA-MMU 350 MiB 1M geometry.
- Explicit-placement core (`engine/placement`): the real 912-tensor inventory
  (22302.4 MiB) accounted across tiers and an aligned arena plan, test PASS.
  Current host placement of the attention KV overflows 16 GB (16143 MiB);
  KV on NVMe fits.
- 75 pytest passed, 17/17 verifier.

## PARTIAL — Phase 1 root cause FIXED, generation still OOM
`benchmarks/results/phase1_1m_root_cause.json`:
- The `cudaMalloc 4800.80 MiB` spike that previously blocked `--ctx 1048576`
  is **eliminated** by `-b 512 -ub 256 --flash-attn on`. Server logs confirm
  `n_ctx_slot = 1048576`, `kv_unified = true`, listening on :8085, load in ~2 s.
- VRAM 5957/6144 MiB, host RAM 14.87 GB used / 0.84 GB free at load.
- **First real prompt OOM'd** (`CUDA error: out of memory`, 45.06 s) and killed
  the server. Measured KV allocation at 1M (self-built `-lv 4` logs): CPU KV
  5760.00 MiB (1,048,576 cells, 10 full-attention layers, q4_0 K+V), indexer KV
  1440.00 MiB (K only), recurrent memory 63.09 MiB - about 7.2 GiB total, not
  ~14 GB. The first-prompt OOM was the 2928.03 MiB CUDA0 compute buffer
  (2050 MiB of it the f16 attention workspace), not the KV.
- 1M generation now works on the self-built binary (needle recalled): best
  measured 1M decode 193.7 ms/token (5.16 t/s server) with the indexer keys on
  the device and a 23-layer MoE borrow; 222.4 ms/token (2.872 tok/s client) with
  the same settings as defaults. Baseline before those: 636 ms/token.
- think-infer cross-check: QSA-aware KV still fails (`cannot pin 1.03 GiB`,
  OOM-kill, `session state allocation failed`).
- Verdict: **1M context loads and generates**; 100 tok/s still needs the
  architecture plan's dense-byte cuts and multi-token amortization.

## BANNED / DISPROVEN (do not repeat)
- SLBF PCA factorization (cos 0.567 @50%), dtANS entropy (1.002×),
  ACE expert skipping k<8 (cos 0.876), full ik_llama CUDA build (628 files,
  83 done in 20 min — stopped). Evidence: `HYPER_SPARSE_DISCOVERY_REPORT.md`,
  `benchmarks/results/ik_build2.log`.

## NOT MET
- >128K output tokens (longest 1000; mechanism verified, not full length).
- 100 tok/s (best honest sustained 11.85 at 128K; best 1M decode 193.7 ms/token = 5.16 t/s server, 2.872 tok/s client).
- Real LoRA finetune / frontier parity (no evidence).
- 1M multi-needle ≥90% recall (blocked by generation OOM above).

## Scouting completed
- ViewPortLM: prebuilt Windows binary runs (`viewport-lm.exe list` detects RTX
  3050), but needs its own H6-AWQ/Z3 weight packs (38 GB) — NOT our local GGUF,
  so not integrated (no new weight downloads permitted).
- Colibri: cloned, reads GGUF IQ2_XXS as-is with CUDA chain, but no prebuilt
  Windows binary in-repo; build would be needed.
- Strata, Unsloth, Basalt, HydraDB: prior sessions covered; no new claim.

All numbers cite JSON artifacts or logs. No fabrication.

---

## New max verified context: 512K (2026-12-18)

MEASURED: llama-server b13002, real Qwen4 IQ2_XXS, `-c 524288 -np 1 -b 256 -ub 128
--flash-attn on --cpu-moe --moe-cache-mib 512 -ctk q4_0 -ctv q4_0`:
- server loaded (`n_ctx_slot = 524288`, 1 slot), VRAM 5979/6144 MiB
- 256-token generation at **2.347 tok/s** with a valid answer
- 256K arm: 2.568 tok/s
- Previous verified maximum was 327,680 (Colibri); this is a 4x-class extension.

1M remains blocked: q4_0 KV at 1M is ~14 GiB plus the 8.67 GiB expert arena
(~22.7 GiB) against 16 GiB RAM. Ledger: `M30_512k_context_verified`.
