# Target analysis: 1M context, minimum RAM, >100 tok/s on this laptop

Date: 2026-12-06. Every speed number below was executed on this Lenovo LOQ
(i5 / 15.71 GB DDR5 / RTX 3050 6 GB); every byte figure is an exact calculation.
Nothing is from a paper or a vendor claim.

## 1. Best measured decode on this host

| Source | Prompt | Decode tok/s | Conditions |
|---|---|---:|---|
| `diagnose_bottleneck_latest.json`, arm d | 528 tokens | **11.21** | `-cmoe -b 2048 -ub 1024 -fa on -c 4096`, 42/42 layers on GPU |
| `diagnose_bottleneck_latest.json`, arm a | 528 tokens | 6.83 | same without larger micro-batch |
| `max_ceiling_latest.json`, 10-config sweep | 336 tokens | 1.63–2.95 | same flags, later session (throttled / RAM pressure) |
| repeat of winning config after thermal load | 336 tokens | 2.06 | same flags, different session |

The spread (2.06 → 11.21 tok/s for the *same command*) is itself the diagnosis:
free RAM fell to 0.10–0.35 GB during runs and disk read 66–515 MB/s. The machine
was faulting model pages from disk, so results depend on file-cache state and
thermals. The honest ceiling observed is **11.21 tok/s**, not 100.

## 2. What 100 tok/s would require

For batch-1 decode, `tok/s <= effective bytes/s / bytes read per token`.

| Precision of active 3B params | Bytes/token | Ceiling at measured 40 GB/s DDR5 | Ceiling at 144 GB/s GDDR6 |
|---|---:|---:|---:|
| 2-bit (our LOD-0) | 0.75 GB | 53 tok/s | 192 tok/s |
| Dynamic LOD (2.415 bits) | 0.91 GB | 44 tok/s | 159 tok/s |
| 4-bit | 1.50 GB | 27 tok/s | 96 tok/s |
| FP8 | 3.00 GB | 13 tok/s | 48 tok/s |

To reach 100 tok/s from DDR5, active bytes must be <=0.40 GB/token, i.e.
**<=1.07 bits/param** for 3B active params — below our 2-bit base plane. From
GDDR6 it is possible in arithmetic, but only if ~0.75 GB of active experts are
resident in VRAM with near-100% cache hit. Our best measured cache hit rate was
45.72% (live) / 98.13% (synthetic at 128 slots), and enabling the cache *lowered*
decode on this host.

Speculative decoding would need `100 / 11.21 = 8.9` accepted tokens per memory
pass at the best observed rate, or ~34 at the throttled rate. No draft model is
available locally; prompt-lookup n-gram typically accepts 2–5 on repetitive code.

**Conclusion:** 100 tok/s on a 6 GB / 16 GB laptop with a 35B-class MoE is not
achievable with the current engine and weights. It would require either a dense
4–8B model fully resident in VRAM, >=24 GB VRAM / 64 GB RAM, or a proven
speculative drafter with ~9 accepted tokens/step. None was present.

## 3. 1M context with minimum RAM

Stock `llama-server -c 1048576` cannot run here: Q4_0 KV alone is 5.625 GiB and
the 2-bit model file is 11.06 GiB, before Windows and compute buffers. Our
`engine/kv/qsa_paged_kv.py` keeps only the 320 MiB FP8 indexer + 60 MiB GDN
state + a hot block ring in fast memory and pages cold 4-token QSA blocks from
NVMe. Measured gathers (768 MiB pool, 2,048 tokens/step): 4.04–15.32 ms/step at
90–50% hot hit rates. At 100 tok/s the entire step budget is 10 ms, so KV paging
alone consumes most or all of it — another independent reason the target is not
reachable on this host.

## 4. Magnitude

`magnitudedev/magnitude` (verified live 2026-12-06) implements the same tiering
idea in production Rust with predictive expert prefetch, per-chip kernel tuning,
direct uncached SSD reads, elastic KV and shared prefix caches. It supports
Ampere (our RTX 3050). It was **not installed or benchmarked** here; no Magnitude
speed number is claimed. See `docs/MAGNITUDE_INTEGRATION.md` for the design diff
and the drop-in path through our OpenAI-compatible gateway.
