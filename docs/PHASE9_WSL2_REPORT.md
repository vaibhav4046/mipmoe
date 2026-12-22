# Phase 9 — WSL2 / think-infer attempt (2026-12-12)

## Step 1 audit (read-only, completed)
- WSL2 default distro `OmniRushBox` is **broken**: disk
  `D:\wsl\OmniRushBox\ext4.vhdx` not found, so `wsl nvidia-smi` fails.
- `Ubuntu-24.04` works: GPU visible (RTX 3050, 6144 MiB, driver 620.73.04,
  CUDA UMD 13.5), kernel 6.6.87.2-microsoft-standard-WSL2.
- Active `%UserProfile%\.wslconfig` caps WSL2 at **memory=3GB, processors=4**.
  Inside WSL2: total 2.8 GiB, free 1.9 GiB, swap 1.0 GiB, 4 CPUs.
  A 21.79 GiB GGUF cannot load under this cap. Recommended 12 GB / 12 cores
  written to `configs/wslconfig.recommended`; **active file NOT modified**.
- Model shards verified on `D:`: 11.06 GiB + 10.73 GiB = 21.79 GiB.
  No weights downloaded.

## Step 2 build (in progress)
- Cloned `think-infer` MIT repo into WSL2 ext4 `/root/think-infer` (not `/mnt/d`
  9P, per the I/O warning).
- Installed cmake 3.28.3, ninja, python3-pip, and Ubuntu `nvidia-cuda-toolkit`
  12.0 (`nvcc V12.0.140`) inside the Ubuntu distro.
- `scripts/build.sh --arch 86 -j 4` crashed the 3 GB WSL VM (WSL
  `E_UNEXPECTED`); after `wsl --shutdown`, partial artifacts existed
  (`libstrata_core.a`, no `strata` binary). Single-threaded rebuild running.
- `doctor` and `pack` were not run because the build is not complete.

## Step 3 live benchmark (blocked, no fabricated numbers)
`benchmarks/bench_think_infer_live.py` implements Arms A–D and records RAM
before/peak, dedicated VRAM, prefill/decode tok/s, sanity checks, and explicit
`None` for draft acceptance / resident slots when the engine does not expose
them. With no backend running it wrote
`benchmarks/results/think_infer_sm86_live.json` with
`status=BLOCKED_BACKEND_UNREACHABLE` and **no tok/s**.

## Step 4 gateway wiring (completed)
- `scripts/launch.py --backend think-infer` points the gateway at
  `http://127.0.0.1:18096/v1`; gateway stays `127.0.0.1:8080/v1`.
- `configs/think_infer_backend.json` records endpoints, WSL distro, sm_86.
- Parser test added and passing.
- Live self-healing eval against think-infer was NOT run (backend unreachable).

## Step 5 source comparison (completed)
See `docs/THINK_INFER_SM86_INTEGRATION.md`. Key upstream hooks verified:
`STRATA_ROUTE_RESIDENT` (default margin 0 = off, ranks **6–9**),
`natural_mmvq`/`native_mmvq_il` hot GEMV, VRAM resident expert slots.
No PR/patch proposed: our 76.8/104.2 GB/s kernel has no same-host A/B against
`native_mmvq`, so no superiority can be claimed.

## Honest conclusion
The 12.07 tok/s wall is **not broken** in this phase. Root cause of blockage is
the 3 GB WSL2 cap (plus a broken default distro disk), not a missing engine.
Raising the cap to 12 GB and restarting WSL2 is a user action explicitly guarded
by the "do not overwrite silently" rule. Once applied, the build and all four
live arms can be run without any further code changes.

### Step 2/4 later progress (2026-12-12)
- Built `think-infer` sm_86 engine in WSL2: `scripts/build.sh --arch 86` completed
  RC=0, binary `/root/think-infer/build/strata` (100 MB).
- Installed the CLI (`pip install -e .`); `think-infer doctor` works:
  tier=compact-6gb, kv=int8+grow/res=8192, ctx=1,048,576, spec=4@0.18,
  sm_86 GPU visible. It explicitly reports `RAM < 12 GiB: falling back to --mmap-experts`.
- `think-infer pack` generated `draft_vocab_en.bin` (159 KB, `en` preset;
  available presets are en/zh-en-fast/zh-en-full/cjk-en, not `en-fast`) from the
  local GGUF — no weights downloaded.
- Split the merged GGUF into a trunk view with `qwen4_split_gguf.py`
  (`/root/qwen4-trunk40.gguf`, 11 GiB, 1021 tensors, RC=0). First attempt was
  truncated by a server restart; redone atomically.
- `iq_pack.py --compat-bf16` converted 901 tensors / 382 conversions
  (max |err| 0.0155) and wrote dense.bin/index.txt; tokenizer step needed the
  `regex` module, now installed, conversion re-running.
- Live `serve`/benchmark still blocked by the 3 GB WSL2 cap; no live tok/s claimed.

### Step 3/4 completion note
- `iq_pack.py --compat-bf16` completed RC=0: 901 tensors, 382 conversions
  (80 exact, 302 rounded, max |err| 0.0155), tokenizer vocab 248320, merges 247587,
  pack dir `/root/qwen4-pack/pack-iq2` with dense.bin/index.txt/tokenizer/.
- `think-infer serve /root/qwen4-pack --dry-run --ctx 1m` succeeded with full
  resolved config: backend=cuda, sm_86 binary, --kv int8, --kv-resident 8192,
  --max-context 1048576, --spec 4 @ --spec-min-p 0.18, --mtp-q4 proj,
  draft vocab from local GGUF. RAM 2.8 GiB => `--mmap-experts` fallback.
- Live serve/benchmark NOT run: the 3 GB WSL2 cap is unchanged (user action).
  bench_think_infer_live.py records BLOCKED_BACKEND_UNREACHABLE with no tok/s.
- The pack conversion produced NO new model weight downloads; all inputs were
  the existing local GGUF shards.

### Step 3 live attempts (2026-12-12, user authorized config change)
- Active `%UserProfile%\.wslconfig` backed up to `configs/wslconfig.active.backup`,
  then set to memory=13GB, swap=8GB, processors=12 (configs/wslconfig.recommended
  was the 12GB proposal; 12GB yielded 11.7 GiB inside WSL and still took the
  `RAM < 12 GiB -> --mmap-experts` path, so 13GB was used to reach 12 GiB).
- After `wsl --shutdown`: WSL2 reports 12 GiB RAM, 12 CPUs, 6001 MiB free VRAM.
  `think-infer doctor` now shows `adapt_async=on` and "Resident RAM mode", no
  mmap-experts fallback. Host Windows had 6.5 GiB free.
- Engine needed `LD_LIBRARY_PATH=/usr/lib/wsl/lib` to see the CUDA driver.
- 1M context failed: "cannot pin 1.03 GiB of RAM for a layer's KV copy (6.19 GiB
  pinned so far)" -> session_init failed.
- 64K context reached "session is up" but: expert cache auto = 0 slots, draft
  layer dropped for lack of VRAM, PLE DirectFile only 19 MB/s, prefill 0.9 tok/s,
  and `--spec` aborted because it needs a device residency table. No live tok/s
  was recorded as a success; these are failure-path observations.
- MTP runtime generated from local shard 1 (`qwen4_mtp_rt.py`, experts.bin 432 MB,
  dense.bin 65 MB), so the missing `dense.txt` blocker is resolved.
- Lean 16K/q4_0/no-MTP arm is being tested next.
