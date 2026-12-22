# KVQSA REA: the 4-token NoPE QSA indexer

Reverse-engineering notes for the public KVQSA project (github.com/kvmem/kvqsa),
the sub-project of KVmem that retrofits Qwen4-style Query-Selective Attention
heads onto local LLMs. Everything here comes from public text fetched on
2026-12-21 with webfetch. Web search was not needed because the repository and
its raw files were directly reachable.

## Sources

| Source | URL | Status |
| --- | --- | --- |
| README | https://github.com/kvmem/kvqsa | fetched (HTML to markdown) |
| Engine patch | https://raw.githubusercontent.com/kvmem/kvqsa/main/engine/patches/qsa_glimmer_engine.patch | fetched (full text) |
| GGUF packer | https://raw.githubusercontent.com/kvmem/kvqsa/main/pipeline/4_pack/pack_qsa_glimmer_gguf.py | fetched (full text) |

The patch applies to a KVmem / llama.cpp checkout; the packer is pure Python +
numpy and injects the distilled indexer weights into a GGUF v3 file.

## License

No license is granted (checked 2026-12-21 with the GitHub API and raw
fetches). `repos/kvmem/kvqsa/license` returns 404 and the repo's `license`
field is null; `LICENSE`, `LICENSE.md` and `COPYING` all return 404 on `main`;
the root listing (`.gitignore README.md docs engine eval models paper pipeline
reports`) has no license file and the README has no license statement. The
sibling repos `kvmem/kvmem` and `kvmem/kvmem-qw3` are Apache-2.0, but that
license file does not cover `kvqsa`. Treat the code as all rights reserved: no
upstream code (patch, packer, distillation script) is copied here, and
`engine/runtime/kvqsa_64m.h` is written from the derived arithmetic only.

## Mechanism 1: the compact 4-token NoPE QSA indexer

### What it does

On every global (non-SWA) layer of Muse-Glimmer, a lightweight indexer scores
coarse blocks of the KV cache and hands the winning block ids to a sparse
flash-attention call:

- A key projection maps the hidden state to a 128-dim indexer key (one KV
  head). The key cache is F16 and NoPE (`rope_type = LLAMA_ROPE_TYPE_NONE`).
- A query projection maps the hidden state to `head_count x 128` (4 heads by
  default), followed by RMSNorm.
- Indexer keys are pooled per block of `r = 4` consecutive tokens: the mean of
  the four member keys, followed by RMSNorm with the indexer `k_norm` weight.
  The pooled block cache is the compact index that gives the method its
  memory profile.
- Each token scores every pooled block with `relu(block . q)` summed over the
  4 query heads, adds a visibility bias, and keeps the top
  `top_k / r = 512` blocks (`top_k = 2048` by default).
- The selected blocks plus a pinned recent tail are gathered and fed to a
  D=128 sparse flash-attention kernel with a per-token F16 selection mask.

### Exact format details visible in the fetched text

From the patch and the packer:

- GGUF metadata keys: `muse-glimmer.attention.indexer.head_count` = 4,
  `...indexer.key_length` = 128, `...indexer.top_k` = 2048,
  `...attention.compress_ratios` = 52 uint32 values, 4 on the 13 global
  layers `[3, 7, 11, ..., 51]` and 0 on the SWA layers.
- Per global layer, 4 tensors: `indexer.q_proj` F16 `[6656, 512]`,
  `indexer.k_proj` F16 `[6656, 128]`, `indexer.q_norm` F32 `[128]`,
  `indexer.k_norm` F32 `[128]`. That is 52 tensors, matching the README's
  `+106 MiB` FP16 figure (13 layers x ~8.13 MiB).
- The indexer key cache is created as a separate `llama_kv_cache` with
  `n_head_kv = 1` for every layer, `n_embd_head_k = 128`, F16 keys, NoPE.
- The pooled block cache is F16 keys / F32 values, sized
  `GGML_PAD(size_base / blk_ratio + 1, n_pad_blk)` entries with
  `blk_ratio = 4`.

### Byte layout (derived arithmetic)

| Item | Formula | At 1,048,576 tokens |
| --- | --- | --- |
| Raw index key entry | 128 x F16 = 256 B per token | 0.25 KiB/token, 256 MiB |
| Pooled block entry | 256 B per 4 tokens | 0.0625 KiB/token |
| Pooled block index | `(n/4 + 1) x 256 B` | 262,145 entries = 67,109,120 B = 64.0002 MiB |
| Same, padded to 32 entries | `GGML_PAD(n/4 + 1, 32) x 256 B` | 262,176 entries = 67,117,056 B = 64.0078 MiB |

The `0.0625 KB/token -> ~64 MiB at 1M` claim therefore describes the pooled
block index only. The raw per-token indexer keys are 4x larger (256 MiB at 1M)
and live wherever the KV cache lives, so under Host-KV they sit in host
memory while the compact block index stays small.

## Mechanism 2: Host-KV (`STUDY_KV_LOCATION=host`)

README-documented: for 8-16 GB consumer GPUs, set
`STUDY_KV_LOCATION=host` and `STUDY_HOST_MAP=1`. The README reports 512K
Host-KV decode at 18.09 tok/s versus 0.37 tok/s dense (48.89x).

Checked 2026-12-21: `engine/README.md` documents `STUDY_KV_LOCATION` (default
`gpu`, `host` for 8-16 GB GPUs: offload KV to pinned host RAM) and
`STUDY_HOST_MAP` (default 0, `1` with `host`: zero-copy pinned mapping). The
string is absent from the patch and from all 946 text files of `kvmem/kvmem`
(master); the only reader in `kvqsa` is `eval/long_context/run_8gpu_benchmarks.py`,
which sets both variables. The KV-layer code that reads them is not in the
published text, so the behavior stays documented-only. One discrepancy: the
`HostKV_49x_Speedup.svg` caption says "Main KV in Host RAM, Index in GPU",
while the patch creates the indexer caches with the same offload flag as the
base KV cache.

What the patch shows: the indexer caches (`idx_` and `blk_`) are created with
the same `offload` flag as the base and SWA KV caches, and
`memory_breakdown()` merges their bytes into the reported KV memory. Nothing
in the two named files reads `STUDY_KV_LOCATION`; the variable is handled by
the surrounding KVmem / llama.cpp KV layer, not by this patch.

## Mechanism 3: `PIN_RECENT=12288` active-window pinning

Verified in the patch (`GLIMMER_QSA_PIN_RECENT`, read in
`glimmer_qsa_pin_recent()`; default 0 when unset, 12288 recommended by the
README). With `r = 4`:

- `n_pin = PIN_RECENT / r = 3072` blocks are pinned for the current token.
- For a token in block `own`: `pin0 = own - n_pin`. The selection bias is set
  to `pin0`, so only blocks `[0, pin0)` can win top-k; pinned blocks
  `[pin0, own)` are never selected. That is the "zero overlap" property.
- The tail id list is `[pin0 .. pin0 + 3071]` plus the own block: 3073 ids.
- The selection mask has `n_wblk x r = 14592` cells at defaults, where
  `n_wblk = GGML_PAD((n_sel + n_pin + 1) x r, 256) / r`. The first
  `(n_sel + n_pin) x r = 14336` cells are always visible; the own block
  exposes `pos % r + 1` cells (causal).
- Fast mode requires `ubatch_cell0 / r >= n_sel + n_pin`, i.e. at least
  14,336 cached tokens, so selection and pinning never overlap.
- Pinned footprint: 12,288 x 256 B = 3 MiB of raw token keys, or 3,072 x
  256 B = 0.75 MiB of pooled blocks.

## Verified vs unconfirmed

| Claim | Status |
| --- | --- |
| Index key: 128 dims, 1 KV head, F16, NoPE | Verified in patch |
| Block ratio 4, mean pooling + RMSNorm | Verified in patch |
| 4 query heads, top_k 2048, 512 selected blocks | Verified in patch and packer |
| 13 global layers, 52 tensors, +106 MiB FP16 | Verified in packer |
| 0.0625 KiB/token for the pooled index | Derived from patch geometry (not stated verbatim in the fetched README) |
| ~64 MiB at 1M tokens | Derived: 64.0002 MiB logical, 64.0078 MiB padded |
| 12288-token pinned window, zero overlap | Verified in patch |
| Host-KV follows the KV offload flag | Verified in patch |
| `STUDY_KV_LOCATION` / `STUDY_HOST_MAP` behavior | Documented in engine/README.md; reader not in any published source; svg vs patch disagree on where the index lives |
| Speedups (5.18x, 48.89x, ...) | Vendor-reported in README, not reproduced here |
| Exact RMSNorm epsilon | Engine uses the model's `f_norm_rms_eps` from GGUF; the upstream trainer hardcodes 1e-5; our Qwen4 GGUF stores 1e-6, now the default in `kvqsa_64m.h` |
| License | None granted for `kvqsa` (404 on the license API and on LICENSE/LICENSE.md/COPYING); sibling repos are Apache-2.0 |
| Recall vs exact scan on real Qwen4 indexer keys | Not measured: needs a model prefill that exposes indexer keys; blocked on host RAM (3.3 GiB free) |
