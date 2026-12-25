"""Serve presets: `--profile 4gb-vram|6gb-vram` and `--mode raw-1m|fast-coding|resident-full|resident-128k|
resident-edit|resident-write`.

A profile is data: it picks the engine, context, KV format, slots and environment, and names the
host-RAM floors that `apex doctor --deep` checks. Nothing here measures anything. Each profile carries
`evidence` (saved result files) and `verified` (False until a saved JSON measured that exact configuration
on this host); `measured_fast_coding()` reads the saved matrix at call time so the CLI never prints a
number the artifact does not hold.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks" / "results"
FAST_CODING_JSON = RESULTS / "polystrata_fast_coding.json"
MIN_RUNS_FOR_MEDIAN = 3
GIB_MIB = 1024


@dataclass(frozen=True)
class Profile:
    name: str
    description: str
    backend: str                    # "auto" picks by the measured shootout
    ctx: int                        # engine context length
    kv: str = "q4_0"
    slots: int = 1
    vram_cap_mib: int | None = None  # budget the profile is sized for; enforced by doctor/daemon, not the engine
    env: tuple[tuple[str, str], ...] = ()
    engine_overrides: tuple[tuple[str, str], ...] = ()   # llama-style flag -> value applied to the argv
    model: str | None = None        # repo-relative GGUF the profile is sized for; --model overrides it
    resident_cpu_moe_layers: int | None = None   # llama only: keep experts in VRAM except this many layers
    lock_experts: bool = False      # llama only: keep the experts on the CPU locked in RAM when they fit
    ubatch: int | None = None   # llama only: tokens read in one step. Larger reads faster and takes more video memory
    kv_in_host: bool = False   # resident layout with K/V in host RAM, where the host KV tier keeps it
    ngram_rollback: bool = True     # llama only: keep 64 copies of the recurrent state; too large for Mamba layers
    drafter: str | None = None      # llama only: repo-relative GGUF of a small model that drafts new text
    draft_type: str = "draft-dflash2"    # llama only: "draft-mtp" runs a small dense model wholly on the card
    pager_mode: str | None = None   # context pager mode that supplies the long context
    hot_window_tokens: int | None = None
    ram_keep_gib: float = 4.0
    min_free_ram_gib: float = 8.0   # `doctor --deep` warns below this
    recommended_free_ram_gib: float = 11.5
    verified: bool = False
    evidence: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def env_dict(self) -> dict[str, str]:
        return dict(self.env)


KV_TIER_ENV = (("MIPMOE_KV_TIER", "1"),)
CASCADE = "tools/models/Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0.gguf"
CASCADE_IQ4 = "tools/models/Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-IQ4_NL.gguf"
LIGHT = "tools/models/model-Paretrix-Mini-30pc.gguf"       # NeoHorse 4B, apache-2.0
LIGHT_DRAFT = "tools/models/mtp-lite32K-Paretrix-Balanced.gguf"

PROFILES: dict[str, Profile] = {
    "6gb-vram": Profile(
        name="6gb-vram", description="RTX 3050 6 GB class: the verified 1M-context configuration",
        backend="auto", ctx=1048576, slots=1, vram_cap_mib=4608, env=KV_TIER_ENV,
        pager_mode="virtual-1m", hot_window_tokens=131072, verified=True,
        evidence=("benchmarks/results/backend_shootout.json", "ASTRA_BUILD_LEDGER.json M15_indexer_kv_tier"),
        notes=("VRAM budget 4608 MiB = 6144 minus the 1536 MiB desktop/driver margin (ledger host rule)",
               "host KV tier on (MIPMOE_KV_TIER=1): 6.4-7.1 tok/s samples at 1M with the earlier codec, not measured again; for speed use --mode raw-1m")),
    "4gb-vram": Profile(
        name="4gb-vram", description="4 GB class cards: at most 3.5 GiB VRAM, host KV tier, virtualized 1M pager",
        backend="llama", ctx=65536, slots=1, vram_cap_mib=3584, env=KV_TIER_ENV,
        engine_overrides=(("--moe-cache-mib", "64"), ("-b", "128"), ("-ub", "64")),
        pager_mode="virtual-1m", hot_window_tokens=32768, min_free_ram_gib=8.0, verified=False,
        notes=("the 3.5 GiB cap is a design budget: no saved run has measured this configuration's VRAM",
               "1M of context is virtual: the pager keeps an index plus a 32K hot window, the engine holds 64K",
               "a smaller expert cache lowers VRAM and the expert hit rate; the tok/s cost is unmeasured")),
}

MODES: dict[str, Profile] = {
    "raw-1m": Profile(
        name="raw-1m", description="1M window, unpruned model: 10 of 40 expert layers in VRAM, K/V in host RAM, one stream",
        backend="llama", ctx=1048576, slots=1, vram_cap_mib=6144, min_free_ram_gib=7.0, recommended_free_ram_gib=8.5,
        env=(*KV_TIER_ENV, ("MIPMOE_KV_ACTIVE_MIB", "64")), resident_cpu_moe_layers=30, kv_in_host=True, verified=True,
        evidence=("benchmarks/results/kv_tier_1m.json",),
        notes=("measured with a 1M window allocated and a short prompt; a filled 1M window has not been measured",
               "host RAM is nearly full, so close other applications")),
    "fast-coding": Profile(
        name="fast-coding", description="PolyStrata, 4 streams of 32K, Q4_0 KV, MTP draft, warm expert profile",
        backend="polystrata", ctx=32768, slots=4, vram_cap_mib=4608, ram_keep_gib=4.0,
        min_free_ram_gib=8.0, recommended_free_ram_gib=11.5, pager_mode="virtual-1m", hot_window_tokens=32768,
        verified=True,
        evidence=("benchmarks/results/polystrata_fast_coding.json",
                  "benchmarks/results/polystrata_fast_coding_rerun.json"),
        notes=(("4 streams of 128K were much slower than 4 of 32K (9.4 against 29.4 tok/s); beyond 32K use the virtualized 1M pager "
                "(`apex pager plan ... --ctx-mode virtual-1m`), or `--mode raw-1m` for a full 1M fill"),)),
    "resident-full": Profile(
        name="resident-full", description="unpruned model, 32K window, 14 of 40 expert layers in VRAM and the rest in host RAM, one stream",
        backend="llama", ctx=32768, slots=1, vram_cap_mib=6144, min_free_ram_gib=6.0, recommended_free_ram_gib=8.0,
        resident_cpu_moe_layers=26, ubatch=1024, verified=True,
        evidence=("benchmarks/results/prompt_read.json", "benchmarks/results/filled_context.json", "benchmarks/results/new_text_drafter.json", "benchmarks/results/agent_tasks.json"),
        notes=("full quality: no experts removed",
               "serve reads the CPU experts into RAM once the engine is ready (benchmarks/results/cold_start.json); host RAM is nearly full, so close other applications")),
    "resident-128k": Profile(
        name="resident-128k", description="unpruned model, 128K window, 11 of 40 expert layers in VRAM and the rest in host RAM, one stream",
        backend="llama", ctx=131072, slots=1, vram_cap_mib=6144, min_free_ram_gib=7.0, recommended_free_ram_gib=8.5,
        resident_cpu_moe_layers=29, verified=True, evidence=("benchmarks/results/filled_context.json",),
        notes=("full quality: no experts removed; three facts hidden in 120,125 tokens were all found",
               "reading a full window takes about 8 minutes; VRAM and host RAM are nearly full, so close other applications")),
    "fast": Profile(
        name="fast", description="Cascade-3 30B at 2 bits, 32K window, about half of the experts in VRAM, one stream",
        backend="llama", ctx=32768, kv="q8_0", slots=1, vram_cap_mib=6144, min_free_ram_gib=5.0, recommended_free_ram_gib=7.0,
        model=CASCADE, resident_cpu_moe_layers=26, lock_experts=True, ubatch=1024, ngram_rollback=False, verified=False,
        # at 2 bits this model sometimes reasons in circles; the limit makes it act
        engine_overrides=(("--reasoning-budget", "4096"), ("--reasoning-budget-message", " I have reasoned enough and act now."),
                          ("--spec-ngram-mod-n-max", "192")),     # file edits: 110 tok/s against 89 with 64 (resident_code_edit.json)
        notes=("no experts removed; repeated text is drafted from the context, so edits of a file are much faster than new text",
               "get the model with: apex pull cascade3-30b-a3b")),
    "fast-iq4": Profile(
        name="fast-iq4", description="Cascade-3 30B at 4 bits (IQ4_NL), 32K window, unmeasured",
        backend="llama", ctx=32768, kv="q8_0", slots=1, vram_cap_mib=6144, min_free_ram_gib=8.0, recommended_free_ram_gib=11.0,
        model=CASCADE_IQ4, resident_cpu_moe_layers=32, ngram_rollback=False, verified=False,
        engine_overrides=(("--reasoning-budget", "4096"), ("--reasoning-budget-message", " I have reasoned enough and act now."),
                          ("--spec-ngram-mod-n-max", "192")),
        notes=("unmeasured preset awaiting IQ4_NL download and 3-run benchmarks",
               "16.74 GiB file sits close to 16 GB RAM + 6 GB VRAM; watch pagefile and free RAM")),
    "resident-edit": Profile(
        name="resident-edit", description="REAP128 pruned model held in VRAM with n-gram drafting, for editing existing files",
        backend="llama", ctx=8192, slots=1, vram_cap_mib=6144, min_free_ram_gib=6.0, recommended_free_ram_gib=8.0,
        model="tools/models/reap/Qwen4-35B-A3B-REAP128-UD-IQ2_XXS-00001-of-00002.gguf",
        resident_cpu_moe_layers=8, verified=True,
        evidence=("benchmarks/results/resident_code_edit.json",),
        notes=("pruned model (128 of 256 experts per layer): 21 of 24 small functions pass, the unpruned model passes 24; check its output",
               "the speed comes from output that repeats the prompt (renames, small edits); for new text use resident-write",
               "not for `apex agent`: this pruned model breaks its tool calls (3 of 24 agent tasks, against 23 for resident-full)")),
    "light": Profile(
        name="light", description="NeoHorse 4B with its drafter, wholly on the card: quick, and for small graphics cards",
        backend="llama", ctx=32768, kv="q8_0", slots=1, vram_cap_mib=4096, min_free_ram_gib=4.0, recommended_free_ram_gib=6.0,
        model=LIGHT, drafter=LIGHT_DRAFT, draft_type="draft-mtp", verified=False, evidence=("benchmarks/results/workers.json",),
        notes=("a small model: quick, and weaker than the 30B model on long or hard work",
               "new code 111 tok/s, one stream, 16K window, median of 3 (workers.json); not measured at this 32K window",
               "get the model with: apex pull neohorse-1-4b")),
    "resident-write": Profile(
        name="resident-write", description="REAP128 pruned model held in VRAM with a DFlash2 drafter, for writing new code and prose",
        backend="llama", ctx=4096, slots=1, vram_cap_mib=6144, min_free_ram_gib=6.0, recommended_free_ram_gib=8.0,
        model="tools/models/reap/Qwen4-35B-A3B-REAP128-UD-IQ2_XXS-00001-of-00002.gguf",
        resident_cpu_moe_layers=10, drafter="tools/models/dflash2_hf/DFlash2-Q4_0.gguf", verified=True,
        evidence=("benchmarks/results/new_text_drafter.json", "benchmarks/results/code_function_eval.json"),
        notes=("pruned model (128 of 256 experts per layer): 21 of 24 small functions pass, the unpruned model passes 24; check its output",
               "code drafts better than prose; for edits that repeat the prompt use resident-edit",
               "not for `apex agent`: the same pruned model passed 3 of 24 agent tasks in resident-edit, against 23 for resident-full")),
}


def get(name: str) -> Profile:
    table = {**MODES, **PROFILES}
    if name not in table:
        raise KeyError(f"unknown profile or mode {name!r}; known: {', '.join(sorted(table))}")
    return table[name]


def measured_fast_coding(path: Path | None = None) -> dict:
    """What the saved fast-coding matrix holds: rows by (n_ctx, mode), and whether they are medians.

    Returns {"status": "missing"|"unreadable"|"no_rows"|"single_sample"|"median", "rows": {(ctx, mode): row}}.
    """
    try:
        data = json.loads(Path(path or FAST_CODING_JSON).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"status": "missing", "rows": {}}
    except (OSError, ValueError):
        return {"status": "unreadable", "rows": {}}
    rows = {(r["n_ctx"], r["mode"]): r for r in data if isinstance(r, dict) and "n_ctx" in r and "mode" in r} \
        if isinstance(data, list) else {}
    if not rows:
        return {"status": "no_rows", "rows": {}}
    median = all(int(r.get("n_runs", 1)) >= MIN_RUNS_FOR_MEDIAN for r in rows.values())
    return {"status": "median" if median else "single_sample", "rows": rows}


def _row_text(r: dict) -> str:
    return (f"server {r.get('server_tok_s')} tok/s, client {r.get('client_tok_s')} tok/s, "
            f"VRAM {r.get('peak_vram_mib')} MiB, shared-GPU {r.get('shared_gpu_mib', r.get('shared_gpu_growth_mib'))} MiB, "
            f"RAM {r.get('peak_ram_mb', r.get('peak_ram_mib'))} MiB, pagefile {r.get('pagefile_delta_mib')} MiB")


def describe_measured(measured: dict) -> list[str]:
    """Plain lines for the CLI: only numbers present in the saved JSON, labelled by sample count."""
    rows, status = measured["rows"], measured["status"]
    if status in ("missing", "unreadable", "no_rows"):
        return [f"no saved fast-coding measurement ({status}); no tok/s is claimed"]
    label = "median of n_runs" if status == "median" else "ONE sample per row, not a median"
    lines = [f"saved fast-coding measurement ({label}): {FAST_CODING_JSON.name}"]
    for (ctx, mode), r in sorted(rows.items()):
        lines.append(f"  {ctx // 1024}K {mode}: {_row_text(r)}")
    swarm = {ctx: r for (ctx, mode), r in rows.items() if mode == "swarm4" and isinstance(r.get("client_tok_s"), (int, float))}
    if swarm:
        best = max(swarm, key=lambda ctx: swarm[ctx]["client_tok_s"])
        lines.append(f"best saved swarm4 client aggregate: {best // 1024}K at {swarm[best]['client_tok_s']} tok/s "
                     f"(pass --ctx {best} to serve that context)")
    lines.append("run-to-run variance on this host is about +/-20%; single_stream and swarm_aggregate are different numbers")
    return lines


def profile_notes(profile: Profile) -> list[str]:
    out = [f"profile {profile.name}: {profile.description}"]
    if profile.vram_cap_mib:
        out.append(f"VRAM budget {profile.vram_cap_mib} MiB; free host RAM >= {profile.min_free_ram_gib:g} GiB required, "
                   f">= {profile.recommended_free_ram_gib:g} GiB recommended")
    out.append("verified on this host: " + ("yes" if profile.verified else "no (no saved run of this exact configuration)"))
    out.extend(profile.notes)
    return out


__all__ = ["MODES", "PROFILES", "Profile", "describe_measured", "get", "measured_fast_coding", "profile_notes"]
