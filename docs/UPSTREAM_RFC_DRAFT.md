# RFC draft for ggml-org/llama.cpp — Qwen4 SSD-engram on 16 GB Windows

Status: **draft, maintainer review requested**. This is not a merged contribution.
All numbers come from `benchmarks/results/engram_fix_latest.json` on this host.

## Problem
Qwen4-35B-A3B stores a ~10,986 MiB `per_layer_token_embd` (n-gram/engram) table.
On a 16 GB RAM Windows laptop, loading it eagerly collapses free RAM to 0.08–0.45 GB
and disk reads reach 111–221 MB/s during a short prompt.

## Proposed fix
Use `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU -fit off` so
the engram stays on disk and is read on demand.

## Reproduction
```powershell
# A: baseline (no lazy engram flags)
llama-server -m <local-qwen4-iq2_xxs.gguf> -ngl 99 -ncmoe 40 --moe-cache-mib 0 `
  -fit off -fa on --jinja -c 16384 -b 1024 -ub 512 --load-mode auto `
  --cache-type-k q8_0 --cache-type-v q8_0 --spec-type none -t 8 -lv 4 `
  --host 127.0.0.1 --port 8081

# B: engram fix (add these flags)
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
```

## Measured before/after (528-token prompt, 128-token decode, P-core affinity 0–7)

| Config | Prefill tok/s | Decode tok/s | Min RAM GB | Disk peak MB/s | Shared GPU growth MiB |
|---|---:|---:|---:|---:|---:|
| A baseline | 10.00 | 9.39 | 0.45 | 111.39 | 139.29 |
| B engram-uncached | 7.82 | 8.48 | 0.35 | 195.60 | 247.36 |
| C engram + 1536 MiB cache | 8.19 | 10.69 | 0.26 | 221.39 | 194.74 |
| D engram + cache + draft-mtp | 9.14 | 8.59 | 0.13 | 134.16 | 322.70 |

## Honest conclusion
The flags did keep the engram table on disk (verified in `-lv 4` log), but the
weaker quantization used here means this specific laptop saw **no reliable speed
win**; results vary 5× between sessions because of page-cache state and thermals.
No configuration achieved 0 MiB Shared GPU Memory growth. We are asking maintainers
to confirm whether a different KV cache placement or `-lm` mode removes the WDDM
spill on 6 GB cards before proposing a docs change.
