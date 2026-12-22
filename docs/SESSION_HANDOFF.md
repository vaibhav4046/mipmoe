# Session handoff - MipMoE / Qwen4-35B-A3B on RTX 3050 6 GB

Everything below is from this session's measured work. Each claim has an artifact path.
Nothing is extrapolated.

## Mission and fixed constraints

- Goal: 100+ tok/s at 1M context on a 6 GB RTX 3050 (sm_86) + 16 GB RAM + i5-12th, Windows.
  Zero hardware upgrades, zero model-size downgrades.
- Model: Qwen4-35B-A3B, UD-IQ2_XXS GGUF in tools/models (NEVER delete, never pull unapproved).
- Full 1M context must keep needle recall.
- Sub-agents do the long builds. The main thread does decisions and ledger updates.

## Headline result (honest)

- **100+ aggregate tok/s has NEVER been measured.**
- Best verified swarm aggregate: **18.0 tok/s** (PolyStrata, batch 4, 62.8% expert-cache hits,
  2.31x its own single-stream 7.79). Artifact: benchmarks/results/backend_shootout.json.
- Best single-stream at 1M: **6.4-7.1 tok/s** with the host KV tiers (best sample 7.14,
  one run 6.23). Mantissa reached 8.6 tok/s at 1M.
- Best at 64K/128K: **Mantissa 9.7 / 10.2 tok/s** (needle PASS).
- Measured model roofline: **~79 tok/s** at peak VRAM bandwidth (2.07 GB active/token at 163.5 GB/s).

## Verified wins (this session)

| Win | Evidence |
|---|---|
| Host KV tier (attention + indexer), env `MIPMOE_KV_TIER` | private RAM 13055 -> 5953 MiB; VRAM 5961 -> 4201 MiB; shared spill 13.9 -> 5.7 GiB; decode graph 168.5 -> 84.4 ms; needle intact |
| Indexer KV also tiered | same ledger entry M15_indexer_kv_tier |
| Mantissa at 1M (needs `--expert-cache 64 --vram-reserve-mib 512`) | 8.6 tok/s, needle PASS, backend_shootout.json mantissa_1m |
| PolyStrata true batching | 10.9 warm @ b4, 13.61 best @ b11, 18.0 tuned best aggregate |
| Repacked AVX2 expert GEMV | 26 GB/s vs ggml 13.28 (engine/kernels/repack_vnni) |
| Five live backends | llama, Mantissa, Pithos, PolyStrata, Strata (`mipmoe doctor`) |
| Filled-context needle | PASS to 23,595 tokens (also 19,671 and 15,747); a true 1M fill is impractical (days of prefill) |

## Measured failures and closed levers (do not repeat without new evidence)

- Dense requant: uniform -48% -> PPL 6.1366 vs 4.8899; sensitivity-guided -11.4% -> 4.6981 vs 4.3840.
- INT4 indexer: cosine min 0.9821 (< 0.99); two-level exact scan 112 MiB/token vs the 14 target;
  hierarchy adds nothing (bound slack is 2-5x the score spread).
- MTP at 1M: draft KV needs 2048 MiB, OOM.
- ngram speculation: slower. Request batching on llama/Mantissa: below single-stream.
- S1 copy-stream overlap: no gain, reverted.
- LM-head shortlist: the bound rarely proves the argmax (min gap -67.8), 1M needle failed,
  the server fallback read NaN.
- CASE expert skipping: best +5.7% PPL, no speed gain.
- Thread count 12 vs 8: no difference. Active window 64 vs 256 MiB: no difference.
  Prefill batching 512 vs 128: no TTFT gain (26.52 vs 25.41 s).
- AVX2 bitplane kernel: slower than ggml. AVX-VNNI is present (CPUID 7.1 EAX[4]) but MSVC emits
  EVEX; gcc measured ~25.5 GB/s (no gain), and a real prep_x bug was found.

## Root causes (ranked, all measured)

1. Hardware capacity/bandwidth: 2.02 GB active per token -> ~79 tok/s ceiling one stream.
2. Windows shared-GPU spill: 13.9 GiB before the tiers, 5.7 GiB after
   (~4.0-4.6 GiB workload, ~1.1 GiB desktop baseline). Dominant runtime term.
3. Expert streaming and cache residency, clamped by free host RAM (hot pool 1024-2373 MiB).
4. Indexer scan, 1440 MiB/token at full 1M.
5. Prefill TTFT, 16-27 s for a short prompt.
6. Compression quality floor: the ~21% byte cut the roofline needs fails PPL on this model.
7. Cross-request batching does not amortize except on PolyStrata.

## Hardware and model facts (measured)

- GPU peak 163.5 GB/s; STREAM copy 31.57 GB/s; PCIe H2D 12.9 GB/s.
- Tensors total 22,302.41 MiB: PLE table 10,986.57; experts 9,312 (incl. MTP block 40);
  dense non-expert 1,698.79.
- 41 blocks: 30 linear-attention (DeltaNet) + 10 full-attention QSA (layers 3,7,...,39)
  + MTP block 40. Indexer in the 10 QSA layers and block 40.
- KV at 1M: attention 5760 MiB (10 layers, q4_0 K+V, 576 B/row), indexer 1440 MiB (K only),
  recurrent state 63.09 MiB.
- Display is driven by the Intel iGPU (nvidia-smi display_active Disabled), so the iGPU cannot
  be disabled to test shared-memory behavior.

## Where things live

- Repo: D:\project\mipmoe
- Engine source: tools/llama_src (git checkout at 630552e with uncommitted changes: q4_0 rows
  kernel, split timing, MoE-cache instrumentation, KV tiers, quantize imatrix guard, ...)
- Docs: docs/PHASE0_EXECUTION_LOG.md (every measurement), docs/REA_SYNTHESIS.md (717 lines),
  docs/EXECUTOR_DESIGN.md, docs/GOAL_STATUS.md
- Ledger: ASTRA_BUILD_LEDGER.json (milestones M14/P0 root cause, M15 KV tiers, M16-M20
  levers, backend_shootout, meta_harness_rounds, meta_loop_rounds)
- Benchmark artifacts: benchmarks/results/*.json
- Runtime prototypes and tests: engine/runtime/ (placement, arena, model_store, model_compute,
  kv_arena, ple_reader, kv_slab, suffix_drafter, indexer_scan, ...), engine/CMakeLists.txt
- Helper scripts for runs: $MIPMOE_WORK_DIR (default .mipmoe_work/) (start_server_ctx.ps1, short_gen.py,
  long_prompt_gen8k.py, ppl_corpus_small.txt, imatrix). WARNING: that directory gets wiped on
  session restarts; recreate helpers as needed.

## Harness and Meta-Harness state

- mipmoe/ package: CLI (models, pull, doctor [--deep], serve [--backend, --ctx], serve-api,
  ui, connectors, mcp-server, pager, watchdog, meta, bench), FastAPI Protocol Hub
  (Ollama /api/*, OpenAI /v1/*, Anthropic /v1/messages, MCP swarm tools), Web UI on 8088,
  watchdog, swarm scheduler, context pager, discovery wizard, workload router, `.bak`-safe
  connectors (opencode, claude, antigravity, openai-ide, hermes, openclaw), install.ps1/sh.
- Meta-Harness (meta_harness/): immutable eval/ (pre-eval validator; run_eval refuses the held-out file),
  full raw traces per task, Pareto frontier, mh_loop.py. 8 real rounds: frontier improved
  1.161 -> 1.761 single and 1.328 -> 1.603 swarm. One-shot held-out evaluation promoted
  cand_0004 (benchmarks/results/release_report_20261221.json).
- Gates: 551 pytest passed, `mipmoe doctor --deep` exit 0, zero hardcoded user paths.

## Remaining work (ordered, with prerequisites)

1. PolyStrata fast-coding matrix at 32K/64K/128K. DONE: benchmarks/results/polystrata_fast_coding.json
   server tok/s (single -> swarm4): 32K 15.7 -> 22.3; 64K 15.3 -> 16.2; 128K 7.0 -> 27.6.
   client aggregate 12.08 -> 13.22 / 12.08 -> 9.65 / 6.18 -> 15.42. Shared GPU spill only 340 MiB
   at every context (vs 5.7 GiB at 1M). Best aggregate now 27.6 tok/s (128K, b4).
   40-70 tok/s was NOT observed. `--mode fast-coding` was therefore not wired as default.
2. Layer-redundancy / Depth-Flux audit -> w2_layer_redundancy.json, then the prototype
   if the numbers support it.
3. KVQSA 64M indexer prototype -> w2_kvqsa_64m.json. DONE this session:
   engine/runtime/kvqsa_64m.h + test PASS, measured 64.0002 MiB at 1M tokens (limit 80 MiB,
   exactly 0.0625 KiB/token, 256 B per 4-token pooled block), REA in docs/KVQSA_REA.md.
   Unconfirmed there: license, STUDY_KV_LOCATION behavior, exact RMSNorm epsilon, vendor speedups.
4. Ternary LUT GEMV kernel -> w2_ternary_vq_bench.json.
5. Tokenomics controller + Web UI metrics (Wave 3).
6. `--profile 4gb-vram` / `--profile 6gb-vram` presets and doctor --deep pre-flight checks
   (sysmem fallback, desktop VRAM theft, free-RAM floor).
7. Final: pytest, doctor --deep, one-shot held-out on the final pareto, README + invention report.
8. CI ubuntu leg unverified (needs GitHub Actions).
9. nvfp4 expert-pool retry is BLOCKED: needs >= 8 GiB free host RAM (currently ~7 GiB;
   it failed to load twice). Manual step: close applications.

## Handoff notes

- No model server is left running (GPU 0 MiB at handoff).
- Do not trust any single tok/s sample on this host: run-to-run variance is +/-20%.
  Always record VRAM, shared GPU, RAM and pagefile with each number.
- Keep every claim attached to a JSON artifact under benchmarks/results/.
