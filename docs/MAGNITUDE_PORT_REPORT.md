# Magnitude install + port report (2026-12-11)

## Installed
Official Magnitude CLI 0.3.27 installed via `irm https://magnitude.dev/install.ps1 | iex`.
Checksum, signatures and release were verified by the installer. No model weights
were downloaded by this step. `magnitude --version` confirms 0.3.27.

Source shallow-cloned code-only to `tools/magnitude/`. Verified from its docs:
`magnitude serve` exposes OpenAI at `http://127.0.0.1:10100/inference/v1` and
Anthropic at `http://127.0.0.1:10100/inference/anthropic`.

## Integrated
- `scripts/launch.py --backend magnitude` starts `magnitude serve` and points the
  MipMoE guardrail gateway at its OpenAI endpoint. Harness configs still use
  `http://127.0.0.1:8080/v1`.
- `configs/magnitude_backend.json` records endpoints and launch command.
- Predictive expert prefetch ported into `engine/scheduler/lod_allocator.py`
  (`prefetch()`), using the same byte-budgeted admission as normal routing;
  2 new tests pass.
- Direct uncached SSD reads prototyped in `engine/kv/qsa_paged_kv.py`
  (`uncached=True`, Windows `FILE_FLAG_NO_BUFFERING` + sector-aligned buffers);
  1 correctness test passes.

## Measured results
| Mechanism | Source | Result | Adopted as default? |
|---|---|---|---|
| Persistent prefix checkpoint | `persistent_prefix_latest.json` | 4,226/4,769 tokens cached; prefill 114.35 s -> 5.95 s (19.2x) | Yes — 1M strategy |
| Async overlapped recall | `async_kv_recall_latest.json` | stall 3.00 -> 0.19 ms; utilisation 37.45% -> 95.09% | Yes |
| Direct uncached SSD reads | `direct_read_latest.json` | 28.16 ms / 419 MB/s buffered vs 245.17 ms / 48 MB/s uncached | No — slower here |
| Predictive prefetch | `tests/test_core.py` | correctness only; no live tok/s measured | No speed claim |

## Honest boundary
No Magnitude benchmark was run (its model is managed separately and none was
downloaded). No 100 tok/s claim on 4 GB RAM. Best live decode on this machine
remains 12.07 tok/s (`speed_push_latest.json`). Cold 1M prefill remains minutes;
the usable 1M path is repo-once persistent checkpoint + diff-only prefill.
