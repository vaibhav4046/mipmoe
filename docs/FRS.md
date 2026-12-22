# MipMoE FRS — requirements mapped to implemented files and tests

## Functional requirements

| ID | Requirement | Implemented in | Verified by |
|---|---|---|---|
| FR-01 | Universal hardware discovery (OS/WSL/VM, CPU, RAM, disk, NVIDIA/ROCm/Apple/CPU-only) | `server/hardware_probe.py` | `tests/test_server.py::test_hardware_probe_schema_and_headroom`, `tests/test_core.py::test_hardware_probe_fields` |
| FR-02 | Adaptive auto-tuning: 64 MiB alignment, 1536/768 MiB headroom, CPU share, model tier | `server/hardware_probe.py`, `scripts/launch.py` | `tests/test_server.py::test_hardware_probe_schema_and_headroom`, `scripts/launch.py --dry-run` |
| FR-03 | Model registry / `--model` override | `configs/model_registry.json`, `scripts/launch.py` | `tests/test_server.py::test_harness_configs_are_consistent` |
| FR-04 | OpenAI-compatible gateway (models, chat completions, health, metrics) | `server/guardrail_proxy.py` | `tests/test_server.py::test_gateway_endpoints` |
| FR-05 | Harness configs (OpenCode / Hermes / DeepSeek) | `configs/opencode.json`, `configs/hermes_agent.yaml`, `configs/deepseek_harness.json` | `tests/test_server.py::test_harness_configs_are_consistent` |
| FR-06 | RAM guardrail 503 + block counter | `server/guardrail_proxy.py` | `tests/test_server.py::test_ram_guardrail_503_and_counter` |
| FR-07 | Token economics, rolling tok/s telemetry | `server/guardrail_proxy.py` | `tests/test_server.py::test_non_stream_passthrough`, `/metrics` |
| FR-08 | Zero-build Control Center UI | `server/ui/index.html` | `tests/test_server.py::test_ui_has_valid_css_and_mock_banner` |
| FR-09 | Group-wise bit-plane repacker (2-bit + 2-bit planes, exact 4-bit codes) | `engine/repacker/bitplane_repacker.py` | `tests/test_core.py::test_bitplane_repacker_shapes_and_bit_exact_codes`, `test_groupwise_exact_codes_and_npz_roundtrip` |
| FR-10 | Group-wise MSE improvement over per-row | `engine/repacker/bitplane_repacker.py` | `tests/test_core.py::test_groupwise_quantization_beats_per_row_mse` |
| FR-11 | Router-guided risk-budget LOD allocator + 3 cache policies | `engine/scheduler/lod_allocator.py` | `tests/test_core.py::test_dynamic_lod_allocator_prioritizes_high_gate_experts`, `test_allocator_policies_and_cache_stats` |
| FR-12 | Scalar + AVX2/FMA bit-plane GEMV, parity, STREAM | `engine/kernels/cpu_avx2_lod.cpp` | `tests/test_core.py::test_python_to_compiled_avx2_parity`, `--verify`, `--parity`, `--bench` |
| FR-13 | CUDA source aligned to group-wise layout (sm_86/89/90) | `engine/kernels/lod_bitplane_gemv.cu` | Source only — `nvcc` absent, explicitly unverified |
| FR-14 | Hardware roofline profiler + structured JSON | `benchmarks/roofline.py` | `python benchmarks/roofline.py`, `benchmarks/results/roofline_latest.json` |
| FR-15 | Self-healing interactive Playwright loop + ReSkill evolution | `tests/self_healing_eval.py`, `scripts/reskill_loop.py`, `skills/` | `tests/test_self_healing_loop.py`, `tests/self_healing_eval.py` |

Additional implemented requirements:

| ID | Requirement | Implemented in | Verified by |
|---|---|---|---|
| FR-16 | MoE cache sweep harness with unit-tested log parser | `benchmarks/moe_cache_sweep.py` | `tests/test_benchmarks.py::test_parse_llama_moe_cache_log`, `--dry-run` |
| FR-17 | Trace replay policy shootout | `benchmarks/trace_replay.py` | `tests/test_benchmarks.py::test_trace_replay_result_invariants` |
| FR-18 | Dependency-free Pareto HTML/SVG report | `benchmarks/plot_pareto.py` | `python benchmarks/plot_pareto.py` |

## Non-functional requirements

| ID | Target | Evidence |
|---|---|---|
| NFR-01 | Honest physics: separate prefill / decode / speculative; report % of roofline | `docs/ARCHITECTURE.md`, `benchmarks/results/roofline_latest.json` |
| NFR-02 | No Windows Shared GPU Memory cliff | `server/hardware_probe.py` headroom + `vram_guardrail_warning`; live spillover test pending `llama-server` |
| NFR-03 | Portability Windows/Linux/WSL2/macOS/VM | `scripts/setup_windows.ps1`, `scripts/setup_linux.sh`, `Dockerfile`, `docker-compose.yml` |
| NFR-04 | Reproducibility | `scripts/verify_all.py` appends exact command outputs to `docs/VERIFICATION_REPORT.md` |
| NFR-05 | Safety: no silent downloads, drivers, or spend | `scripts/launch.py --check-env`, `benchmarks/moe_cache_sweep.py` requires a local GGUF |

## Explicitly out of scope
Local pre-training / post-training / fine-tuning of 35B–1T models; replacing the
agent harness layer; any claim of sustained 100+ tok/s for a 35B model on 6 GB VRAM.
