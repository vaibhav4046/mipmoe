# Systems-engineering portfolio playbook

Four artifacts separate an infrastructure engineer from a wrapper author. Produce
all four **with real logs** before claiming portfolio readiness.

## 1. Roofline proof (done on this host)

```powershell
python benchmarks/roofline.py
.\engine\build\cpu_avx2_lod_bench.exe --stream
.\engine\build\cpu_avx2_lod_bench.exe --bench
```

Results go to `benchmarks/results/roofline_latest.json`. State measured GB/s and
the achieved percentage of that roofline. Current host numbers: C++ STREAM
40.46 GB/s, native GEMV ~0.72–1.33 GB/s (~1.8–3.3 % of STREAM).

## 2. Live llama-server MoE cache proof (pending — llama-server absent)

Once llama.cpp v1.0.0+ with MoE cache support is installed and you supply a local
GGUF (no automatic download):

```powershell
python scripts/launch.py --check-env          # confirm flags via probe_llama_server_flags()
python benchmarks/moe_cache_sweep.py --model D:\models\qwen4-35b-a3b-iq2_xxs.gguf
```

The sweep runs `-lv 4`, parses the `llama_moe_cache:` summary
(hits / misses / misses on CPU / hit rate / MiB uploaded), polls dedicated VRAM,
and flags configurations slower than the uncached baseline or at risk of WDDM
Shared GPU Memory spillover. Confirm actual Shared GPU Memory in Task Manager —
nvidia-smi does not report it directly.

## 3. CUDA / Nsight proof (pending — nvcc absent)

```powershell
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build --config Release
.\engine\build\lod_bitplane_gemv_bench.exe
nsys profile -o benchmarks/traces/mipmoe_trace .\engine\build\lod_bitplane_gemv_bench.exe
ncu --set full -o benchmarks/traces/lod_gemv_profile .\engine\build\lod_bitplane_gemv_bench.exe
```

Include a timeline screenshot where `cudaMemcpyAsync` DMA overlaps kernel compute
with no serialization bubble, and the achieved % of the RTX 3050's 144 GB/s GDDR6
theoretical peak. Do not publish a CUDA number until this runs locally.

## 4. Quality-vs-speed Pareto proof

```powershell
python benchmarks/trace_replay.py
python benchmarks/plot_pareto.py
```

`benchmarks/results/pareto_report.html` renders the roofline ceilings, synthetic
trace hit rates, and the mock-labeled interactive app results. For a real Pareto
curve, add measured KLD / HumanEval / BFCL points from live model runs; the current
report deliberately contains none.

## Citation hygiene

Verified live on 2026-12-04:
- `ggml-org/llama.cpp` — https://github.com/ggml-org/llama.cpp
- `martianacademy/deimos-stream` — https://github.com/martianacademy/deimos-stream
- `PKU-SEC-Lab/HybriMoE`, arXiv:2504.05897 — https://arxiv.org/abs/2504.05897

Everything else from prior context (MixMoMo, DPA-MoE, PagedMoE, Rimuru, ReSkill)
is marked `[confirm before citing]` in `docs/PROVEN_REPOS_REVERSE_ENGINEERING.md`.
Open the source before quoting a number in an interview or README.

## Honest writeup checklist
- Separate prefill, sustained decode, and speculative burst rates.
- State where physics stops scaling (16 GB RAM, WDDM cliff, prose vs code speculation).
- Never publish "100 tok/s 100B on RTX 3050" without Nsight traces and a roofline.
