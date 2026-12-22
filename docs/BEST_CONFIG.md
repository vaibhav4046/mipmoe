# Best verified configuration on this laptop (2026-12-18)

> Out of date since 2026-12-22. `serve --mode resident-full` (32K) and `serve --mode resident-128k` are faster; the current
> numbers are in the main [README](../README.md).

Host: Lenovo LOQ, RTX 3050 Laptop 6 GB (sm_86, 96-bit bus, measured 163.4 GB/s
peak read), i5-12450HX 6P/12L, 15.71 GiB RAM, Windows 11. Model: Qwen4-35B-A3B
UD-IQ2_XXS (local GGUF, 21.79 GiB).

## Measured frontier (every point live-tested with real weights)

| Context cap | Speed | Engine / notes | Artifact |
|---:|---:|---|---|
| 16K | **12.07 tok/s** | llama.cpp, best decode sweep | `speed_push_latest.json` |
| 128K | **11.85 tok/s** sustained (1000 tok) | llama.cpp, q4_0 KV | `llama_128k_sustained.json` |
| 128K | 10.24 tok/s | self-built llama.cpp source (native ISA) | `llama_src_native_128k_sustained.json` |
| 256K | 2.568 tok/s | llama.cpp, `-np 1` | `llama_256k_stderr.log` |
| 320K | ~2.4 tok/s | Colibri CUDA (max for Colibri) | `colibri_live_c320k.json` |
| **512K** | **2.347 tok/s** | llama.cpp, `-np 1`, cache 512 | `M30_512k_context_verified` |
| **1M** | **1.338 tok/s** | llama.cpp `-nkvo --moe-cache-mib 128 --spec-type draft-mtp,ngram-simple` | `sweep_1m_spec.json` |
| 1M (no spec) | 0.924 tok/s | same, no speculation | `M32_1m_nkvo_verified` |

1M needs `-nkvo` (KV in host RAM) plus `-np 1 -b 256 -ub 128 --flash-attn on`; every other KV
placement OOMs. Indexer-on-GPU (`LLAMA_IDX_ON_GPU=1`, self-built source) regressed 1M by 23%
and is opt-in only. Speculation at 1M: MTP+ngram best (+10%); n-max 4 regressed.

## Exact best commands

### Fast daily use (128K, 11.85 tok/s)
```
llama-server -m tools\models\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf `
  --host 127.0.0.1 --port 8081 -c 131072 -t 8 `
  --cache-type-k q4_0 --cache-type-v q4_0 --cpu-moe --moe-cache-mib 2048 `
  -b 1024 -ub 512 --jinja
```

### Maximum context (512K, 2.35 tok/s, verified)
```
llama-server -m tools\models\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf `
  --host 127.0.0.1 --port 8086 -c 524288 -t 8 `
  --cache-type-k q4_0 --cache-type-v q4_0 --cpu-moe --moe-cache-mib 512 `
  -b 256 -ub 128 --flash-attn on --no-webui -np 1
```

### Through the MipMoE gateway (guardrails + UI + telemetry)
```
python scripts/launch.py            # auto-tunes; gateway on http://127.0.0.1:8080/v1
python scripts/launch.py --ctx-mode 1m --dry-run   # print the 1M template
```

## Thread / cache findings (measured)
- 8 threads beat 12 at 512K (2.347 vs 2.162) and at 128K (11.85 vs 11.70).
- At 128K a 1534 MiB MoE cache was slightly faster than 2048 MiB (82.85 vs 85.46 ms).
- `-nkvo` (KV on host) is worse: 4.548 vs 5.204 tok/s.
- Speculation (`--spec-type ngram-simple` / `draft-mtp`) gave no gain in controlled A/Bs
  (prose 5.20 -> 4.40 / 1.57; code reverse-order 2.31 -> 1.66).

## Hard limits (measured, not assumed)
- 1M with cache: needs ~22.7 GB (14 GiB KV + 8.67 GiB experts) vs 16 GB RAM.
- 100 tok/s sustained: above the 45 tok/s RAM-bandwidth ceiling at 2-bit/3B-active
  unless the whole working set is VRAM-resident, which 6 GB cannot hold.
- Quality-safe compression beyond 2-bit: SLBF 0.57, dtANS 1.002x, ACE 0.876,
  MoBE 0.53, REAP128 +9.4% PPL, traffic mask 7.56 PPL - all falsified on real weights.

## What remains (needs hardware or engine work, not config)
1. >=24-32 GB RAM (or >=16 GB VRAM) for 1M context generation.
2. A llama.cpp source build with async CPU/GPU expert overlap and a faster CPU
   expert kernel to approach the RAM-bandwidth ceiling (research estimate +10-18 tok/s).
