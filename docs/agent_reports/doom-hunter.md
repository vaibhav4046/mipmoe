# doom-hunter report, 2026-12-21

Deliverables: `docs/BREAKTHROUGH_RADAR.md` (new), `docs/REA_SYNTHESIS.md` section 14 (appended).

Method: `gh api` / `gh search` / WebFetch / WebSearch; ps5-linux-moe-stream patch downloaded to the
session scratchpad and read with grep only (not applied, not run). No code, tests, benchmarks or GPU touched.

Result: 20 radar entries, all 20 verified to exist at a fetched URL. UNVERIFIED sub-claims: ps5 repo licence
(no LICENSE file), kvqsa licence (no LICENSE file), Pack of Pups "1.58-bit" label (card says ternary),
Mantissa local 2.1.0 vs latest release 2.0.4, flash-moe platform. Pack of Pups rejected.

Top tickets: (1) MoE-cache policy A/B (prefill-transient recycling, tunable CRF half-life, prefill-seeded usage);
(2) routing-trace predictability gate before any shadow-router prefetch build; (3) refresh Strata 0.2.37 /
Magnitude 0.3.47 and rerun the shootout (needs approval to download); (4) DXGI/NVML live memory sensing in the
watchdog; (5) prefill read-ahead (llama.cpp #35007), gated on a profile.

Flags for the owner: `nvcc` 13.5 resolved on bash PATH although CLAUDE.md says it is absent; CLAUDE.md model size
(22,302 MiB) vs REA_SYNTHESIS (11.061 GiB file) not reconciled.
