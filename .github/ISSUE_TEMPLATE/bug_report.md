---
name: Bug Report
about: Report a reproducible bug, crash, OOM, or numerical mismatch in MipMoE
title: "[bug] "
labels: ["bug"]
assignees: []
---

## Summary
Concise description of what broke and what you expected instead.

## Environment
Run `python scripts/launch.py --check-env` and paste the output below:

```text
# Paste --check-env output here
```

- **OS:** (e.g., Windows 11 24H2 / Ubuntu 24.04)
- **GPU & VRAM:** (e.g., RTX 3050 Laptop 6 GiB, sm_86)
- **System RAM:** (e.g., 16 GiB DDR5)
- **Storage:** (e.g., NVMe Gen4)
- **Python / CUDA / Compiler:** (e.g., Python 3.13, CUDA 13.5, MSVC 19.4x / GCC 13)
- **Engine / Backend:** (e.g., `llama-server`, `colibri`, `mock_backend`, `lod_bitplane_gemv_v3`)
- **Model & Quantization:** (e.g., `Qwen4-35B-A3B-UD-IQ2_XXS`, or `none / mock`)

## Exact Reproduction Steps
```powershell
# Exact commands from repo root
```

## Exact Error / Telemetry Output
Paste the verbatim error, traceback, or `benchmarks/results/*.json` snippet. Do not paraphrase error messages.

```text
# Verbatim output
```

## Verification Checklist
- [ ] Reproduced on a clean state (no orphan GPU processes holding VRAM)
- [ ] Checked `python scripts/verify_all.py` or `pytest -q`
- [ ] Included exact command and verbatim error output
