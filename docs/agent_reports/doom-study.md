# doom-study report

Full study: `docs/ARCH_STUDY_STRATA_MAGNITUDE_VLLM.md`. Read-only; nothing under `tools/` modified, nothing run.

Versions: `tools/strata` is engine 0.1.88 / app 0.2.36 (radar said 0.2.28); `tools/strata_0.2.37` is binaries only
(engine 0.1.89, installer sha256 verified); Magnitude 0.3.47; vLLM main 0122acd15.
Licences: Strata MIT (tarball bundles NVIDIA runtime DLLs, not reusable); Magnitude Apache-2.0; vLLM Apache-2.0.

Top findings:
1. `ngram` drafters get no recurrent-state snapshot budget on this hybrid model (`tools/llama_src/common/common.h:427-437`),
   so every speculative round saves a state checkpoint and partial acceptance restores it and replays through a second
   forward (`server-context.cpp:4208-4222,5231-5262`). A replay mode for QWEN4EXP already exists in the fork
   (`llama-context.cpp:203-207`). ESTIMATE up to about 2x of the round time, about 17% floor; measurement step first.
2. llama-server defaults to an 8 GiB host prompt cache and 32 checkpoints per slot on a 15.7 GiB host
   (`common.h:682-685`); RAM governor from DXGI/NVML/commit headroom (Magnitude `aperture.rs:30-45`, Strata
   `kv_auto_spill.hpp:63-117`) would size `-np`, `--cache-ram`, `-ncmoe`.
3. Per-expert placement with CPU execution of misses (Strata `cpu_moe_pool.hpp`) is the route to an unpruned model that
   behaves as resident; gate on held-out routing coverage C(128 of 256) >= 0.90.

Not determined: Strata `pin_tier()` diff body, Strata 0.1.89 on this host, p_reject and checkpoint cost, PLE resident set.
