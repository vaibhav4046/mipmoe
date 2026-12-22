# doom-ui report

No model load, no inference server, no GPU use. The UI was run with uvicorn on `mipmoe.server.app` (port 8088) and stopped afterwards.

## Status

| # | Item | Status |
|---|------|--------|
| 1 | Control Center (tokenomics, provenance, model hub, vault, jobs, connectors) | DONE |
| 2 | `scripts/make_charts.py` + 4 PNGs | DONE (see sources) |
| 3 | Screenshots, 1440x900 | DONE |
| 4 | Single `docs/ARCHITECTURE.md` + `docs/assets/architecture.svg` | DONE |
| 5 | `tests/test_ui_pages.py`: 45 passed, ruff clean | DONE |

## Control Center

Pages: `/ui/` (tokenomics + registry), `/ui/models` (standard, uncensored, LoRA state, 4 GB / 6 GB fit), `/ui/telemetry`, `/ui/provenance`, `/ui/vault`, `/ui/jobs`, `/ui/connectors`. Code: `mipmoe/server/ui_pages.py`, assets in `mipmoe/server/ui_static/` (`control.css`, `control.js`, `icons.json`). `app.py` got two small edits: `app.include_router(ui_pages.router)` and `render_connectors` now receives `connectors.core.list_apps()` (13 apps, v2 API) instead of the six legacy targets. The legacy `POST /ui/connectors/{target}/{action}` is untouched.

- Tokenomics is fetched from `/metrics/tokenomics` every 4 s. `null` renders as `-` plus "no data yet: <reason>". Cloud cost is tagged ESTIMATE ONLY. Pagefile is a level, not a delta.
- Fit badges use the registry's stated `fit` where present, else `fit_rule` applied to the stated `size_bytes`. No size is invented. LoRA state is read from `<work dir>/adapters/state.json`; nothing is toggled from the page. Both listed adapters are marked as not matching the local base quant (doom-os finding).
- Provenance runs `verify_chain()` on each load; a missing log is an explicit "NO LOG" state, a tampered one shows "CHAIN BROKEN" with the line.
- Vault and jobs are read through read-only SQLite URIs, so viewing never creates a file.
- Connect, Disconnect and Restore first return a dry-run preview (HTTP 409 `confirm_required`), the page shows it, and only a second request with literal `confirm: true` writes. The result shows the `.bak` path. Test calls `connectors.core.probe` (one 1-token request to 127.0.0.1:8081), so it reports unreachable until a gateway and backend run.
- Job approval records a human approval for the exact CV hash (`gate.approve`); nothing is sent. The test patches `socket.connect` to refuse non-loopback.
- Mutating endpoints (`/ui/api/apps/*`, `/ui/api/jobs/*/approve`) require a loopback Host, `Sec-Fetch-Site: same-origin`, and no `X-MipMoE-Agent-Id`. This is a speed bump, not isolation: a local process can forge those headers. The hard controls remain the confirm step, the `.bak`, and governance denying agents `submit_external` (same limit as doom-os noted).
- Paths under the connector home render as `~` and under the repo as `<repo>` (`display_path`, and `tilde()` in JS from `data-home`), so screenshots carry no username or session path. The API still returns real paths.
- Icons: one hand-drawn 24px set, single 1.6 stroke, `currentColor`, in `icons.json`, emitted once as an inline `<symbol>` sprite and referenced with `<use href="#i-...">`. All are `aria-hidden` and sit beside text. Connector glyphs are neutral (terminal, brackets, arrow, pincer, braces, ...), no vendor marks. Tests fail on emoji, `<img>`, icon fonts, external URLs, inline style or handlers, and any icon that points outside the sprite.
- CSP is a `<meta>` tag (`default-src 'none'; script-src 'self'; style-src 'self'; ...`); `frame-ancestors` cannot be set that way.

## Charts

`python scripts/make_charts.py` regenerates all four PNGs and is safe to re-run; `polystrata_fast_coding.json` may be rewritten by doom-engine, and the loader accepts a bare list or `{"rows": [...]}`. The PNGs on disk were generated from the file as it was when I ran the script (rows with `n_runs: 3` medians); re-run after doom-engine finishes.

Source notes (data that is not in `benchmarks/results/*.json` is flagged):
- AVX2 26.18 vs ggml 13.28 GB/s and the host KV tier numbers come from `ASTRA_BUILD_LEDGER.json`; the results JSONs do not hold them. The chart also shows MipMoE AVX2 at 8 threads (20.79) so the thread count is matched with ggml.
- Bus peak 163.54 GB/s is `w2_ternary_vq_bench.json` `cuda_sm86.peak_gbs_reference`; the 4-bit kernel is therefore 93.6% of it (CLAUDE.md says 93.7%, which matches the 163.36 `stream_peak` read inside `cuda_kernel_v3_latest.json`).
- Spill: ledger values are 13,895.8 and 5,700.7 MiB, i.e. 13.57 and 5.57 GiB. CLAUDE.md and SESSION_HANDOFF write "13.9 -> 5.7 GiB", which is MiB divided by 1000. The chart labels MiB and notes this.
- `backend_shootout.json` has rows only for llama, Mantissa and PolyStrata; Pithos and Strata render as "no row". PolyStrata bars are medians over the 12 recorded 1M configs (max 18.35 aggregate, above the 18.0 quoted in CLAUDE.md). Mantissa single is the thinking-on 1M run.

## Screenshots

`ui_dashboard.png`, `ui_connectors.png`, `ui_provenance.png`, taken with Playwright at 1440x900 against a temporary HOME (every store under it). Tokenomics shows real host readings and honest dashes (no inference was served). Provenance records are real: two manifests were saved with `PolicyStore` and requests were sent to the running gateway with agent headers, so the middleware logged its own decisions. The Connect shown on Codex ran against a temporary HOME with a pre-existing `config.toml`, and the `.bak` is real. Before each shot the page text was scanned for `D:\`, `tmp\claude`, `scratchpad`, the username and the session id: none found.

## Architecture

`docs/ARCHITECTURE.md` is the single source: the root file's measured physics sections plus the old docs file's LOD mapping, bit-plane details and allocator, and a rewritten harness section (five protocols, governance, routing, tokenomics, Control Center, connectors, vault). Stale items removed: "234 tests pass", the 40.46 GB/s STREAM figure (three STREAM figures are now listed with their artifacts), and the "four live backends" claim. Root `ARCHITECTURE.md` is a 3-line pointer; the PR template link still resolves.

## Open items

- `pyproject.toml` has no package-data entry, so `ui_static/` and `registry/models.json` do not ship in a wheel (the registry already had this limit). Not changed: outside my ownership.
- Not exercised live: Test against a running gateway and backend, and the typeperf spill reading beyond the idle reads seen here.
