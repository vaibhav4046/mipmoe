# Strata port plan (inspected 2026-12-07)

Repo: `Niko1221/Strata` (MIT, C++/CUDA, v0.2.28, engine 0.1.74), shallow-cloned
code-only to `tools/strata/`. No weights downloaded from that repo.

## Verified hooks in the source

| File | Line | What is there |
|---|---|---|
| `engine/src/core/verify.cpp` | 137–198 | `STRATA_ROUTE_RESIDENT=<margin logits>` plus `STRATA_ROUTE_RESIDENT_RANKS=lo-hi` (default 6–9), with per-device counters and stats printing swaps |
| `engine/src/program/generate.cpp` | 13657 | Same `STRATA_ROUTE_RESIDENT_RANKS` parse for generation |
| `terminal/data/settings-register.json` | 61686 | `STRATA_ROUTE_RESIDENT_RANKS` registered setting |

`MTP_DROP_TAIL=2` was **not found** in the shallow clone (case-insensitive grep).
Treat it as `[confirm before citing]` until the user or maintainer points to it.

## Step 1 — Dynamic Gate-Margin Resident Routing

Port `engine/scheduler/gate_margin_router.py` into `verify.cpp`'s `RouteResidentCfg`:
- Add `float gate_delta` parsed from a new opt-in env `STRATA_ROUTE_GATE_MARGIN`.
- At the routing decision, compare `g_cold - g_best_resident < gate_delta`; if
  true, substitute the resident expert (reroute), matching our `reroute_vram`.
- If normalized gate entropy exceeds `baseline * STRATA_ROUTE_ENTROPY_SPIKE`
  and rank >= tail rank, keep the exact CPU path (`keep_exact_cpu`).
- Reuse the existing `h[0..7]` counters: add two words for reroutes and exact keeps.
- Default path must stay byte-identical; feature is opt-in (gate_delta=0 off).

## Step 2 — 6 GB core-weighted per-layer VRAM quota

In `verify.cpp` / `generate.cpp`, replace static rank range with a per-layer
quota `q[l]` computed from layer sensitivity (attention-coupled/high-variance
layers get more resident slots). Constrain `sum(q[l])` to the 4.5 GiB safe WDDM
cap; expose `STRATA_LAYER_QUOTA=path` to load a JSON/CSV table. Keep existing
`RANKS=lo-hi` as fallback. Validate with `python tools/check` from the Strata
root before any PR, per its AGENTS.md.

## Step 3 — Rank-0 CPU miss engine + MTP

Our `cpu_avx2_lod.cpp` already implements Q8_1 + VPMADDUBSW, measured
RAM-cold 19.90 GB/s (2-bit) / 23.25 GB/s (4-bit) on this host
(`cpu_vpmaddubsw_latest.json`). Porting means wiring its integer dot product
into Strata's exact CPU miss path while CUDA graphs replay resident experts.
MTP acceptance measured here was 0.545 with mean draft length 2.08
(`engram_speed_full.json`), not 4–7 tokens/pass; the 80–110 tok/s burst claim
is therefore **not verified on this hardware**.

## Status

- Prototype + 4 tests merged into MipMoE: `tests/test_gate_margin_router.py`.
- No C++/CUDA change was applied to the Strata clone; no PR was opened.
- Full port requires a maintainer-scoped issue first per Strata CONTRIBUTING.md.
