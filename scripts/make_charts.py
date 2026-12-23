"""Regenerate the README/docs charts from recorded measurements. Re-runnable, no network.

    python scripts/make_charts.py            # writes docs/assets/*.png

Every number is read from a JSON file in the repo; a value that is missing is
left out of the chart (no bar) and said so on the figure. Nothing is estimated.
Sources: benchmarks/results/*.json, plus ASTRA_BUILD_LEDGER.json for the CPU
kernel and host-KV-tier numbers, which exist only there (the ledger cites the
results files it summarises).

polystrata_fast_coding.json may be rewritten by a later benchmark run; the
loader accepts both a bare list of rows and {"rows": [...]}, so re-running this
script after that picks up the new numbers.
"""
from __future__ import annotations

import json
import re
import statistics
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
LEDGER = ROOT / "ASTRA_BUILD_LEDGER.json"
OUT = ROOT / "docs" / "assets"
CTX_1M = 1_048_576

BG, PANEL, FG, MUTED, GRID = "#0c0e11", "#12151a", "#e8e6df", "#a8aeb8", "#262b34"
BLUE, AMBER, GREEN, RED = "#6ea8fe", "#f0b24a", "#5fd3a2", "#ff7b72"
DPI = 200


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": FG, "axes.titlecolor": FG, "grid.color": GRID, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def finish(fig, name: str, sources: list[str], note: str = "") -> Path:
    caption = "\n".join(textwrap.wrap("Source: " + "; ".join(sources), 150)) + (f"\n{note}" if note else "")
    fig.text(0.01, 0.01, caption, ha="left", va="bottom", fontsize=7.5, color=MUTED)
    fig.subplots_adjust(bottom=0.12 + 0.035 * (caption.count("\n") + 1))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def bar_labels(ax, bars, fmt: str = "{:.2f}") -> None:
    for bar in bars:
        ax.annotate(fmt.format(bar.get_height()), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", fontsize=9, color=FG)


def no_data(ax, x: float, label: str) -> None:
    ax.text(x, 0.02, label, ha="center", va="bottom", fontsize=8, color=MUTED, transform=ax.get_xaxis_transform())


# --- (i) roofline -----------------------------------------------------------

def _gbs(lines: list[str], tag: str) -> float | None:
    for line in lines:
        if tag in line:
            match = re.search(r"([\d.]+) GB/s", line.split("|")[-2] if line.count("|") >= 2 else line)
            if match:
                return float(match.group(1))
    return None


def chart_roofline() -> Path:
    cuda_path, ref_path, byte_path = RESULTS / "cuda_kernel_v3_latest.json", RESULTS / "w2_ternary_vq_bench.json", RESULTS / "m14_byte_audit.json"
    cuda, ref, audit = load(cuda_path), load(ref_path), load(byte_path)
    lines = ((cuda or {}).get("runs", {}).get("v3_u4_fused_batched", {}) or {}).get("stdout_lines", [])
    gpu = [("CUDA v3\n4-bit GEMV", _gbs(lines, "v3-u4-4bit DRAM")), ("CUDA v3\n2-bit GEMV", _gbs(lines, "v3-u4-2bit DRAM"))]
    bus = ((ref or {}).get("cuda_sm86") or {}).get("peak_gbs_reference")
    ram_bw = next((c.get("tier_bw_gbps") for c in (audit or {}).get("active_per_token", []) if c.get("tier") == "ram"), None) if isinstance(audit, dict) else None
    measured = ((load(LEDGER) or {}).get("milestones", {}).get("M17_cpu_expert_kernel") or {}).get("measured_gbs", {})
    cpu = [("ggml IQ2_XXS\n8 threads", measured.get("ggml_iq2_xxs_ram_cold_8t")),
           ("Apex AVX2\n8 threads", measured.get("apex_avx2_ram_cold_8t") or measured.get("mipmoe_avx2_ram_cold_8t")),
           ("Apex AVX2\n12 threads", measured.get("apex_avx2_ram_cold_12t") or measured.get("mipmoe_avx2_ram_cold_12t"))]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.4), gridspec_kw={"width_ratios": [2, 3]})
    for ax, items, peak, peak_label, color, title in (
        (left, gpu, bus, "GDDR6 read peak", BLUE, "GPU: VRAM-resident expert GEMV, RTX 3050 6 GB"),
        (right, cpu, ram_bw, "host RAM tier", AMBER, "CPU: RAM-cold expert GEMV, i5-12450HX"),
    ):
        present = [(label, v) for label, v in items if v is not None]
        bars = ax.bar([p[0] for p in present], [p[1] for p in present], color=color, width=0.55)
        bar_labels(ax, bars)
        for i, (_, value) in enumerate(present):
            if peak:
                ax.annotate(f"{100 * value / peak:.1f}%\nof peak", (i, value / 2), ha="center", va="center", color=BG, fontsize=9, fontweight="bold")
        for i, (label, value) in enumerate(items):
            if value is None:
                no_data(ax, i, f"{label.splitlines()[0]}:\nnot in JSON")
        if peak:
            ax.axhline(peak, color=RED, ls="--", lw=1.4)
            ax.text(0.99, peak, f"{peak_label} {peak:g} GB/s", ha="right", va="bottom", transform=ax.get_yaxis_transform(), color=RED, fontsize=9)
            ax.set_ylim(0, peak * 1.18)
        ax.set_ylabel("bandwidth (GB/s)")
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    srcs = [rel(cuda_path), rel(ref_path) + " (cuda_sm86.peak_gbs_reference)", rel(byte_path) + " (RAM tier_bw_gbps)", "ASTRA_BUILD_LEDGER.json (M17_cpu_expert_kernel.measured_gbs)"]
    return finish(fig, "roofline.png", srcs, "Kernel microbenchmarks, not end-to-end decode. Run-to-run variance is about +/-20%; each bar is one recorded run.")


# --- (ii) host KV tier: spill ---------------------------------------------------

def chart_spill() -> Path:
    profile = ((load(LEDGER) or {}).get("milestones", {}).get("M15c_host_kv_tier") or {}).get("measured_1m_profile", {})
    off, on = profile.get("kv_tier_off") or {}, profile.get("kv_tier_on") or {}
    metrics = [("Windows shared-GPU\nspill", "shared_gpu_mib"), ("dedicated VRAM\nin use", "vram_dedicated_mib")]
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    width = 0.34
    for offset, (label, data, color) in zip((-width / 2, width / 2), (("MIPMOE_KV_TIER off", off, RED), ("MIPMOE_KV_TIER on", on, GREEN)), strict=True):
        xs, vals = [], []
        for i, (_, key) in enumerate(metrics):
            if data.get(key) is not None:
                xs.append(i + offset)
                vals.append(data[key])
        bars = ax.bar(xs, vals, width=width, color=color, label=label)
        bar_labels(ax, bars, "{:,.0f} MiB")
    ax.set_xticks(range(len(metrics)), [m[0] for m in metrics])
    ax.set_ylabel("MiB at 1M context, 128 generated tokens")
    ax.set_title("Host KV tier at 1M context: shared-GPU spill and VRAM", loc="left", fontsize=11)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, labelcolor=FG)
    if off.get("shared_gpu_mib") and on.get("shared_gpu_mib"):
        ax.text(0.66, 0.7, f"spill {off['shared_gpu_mib'] / 1024:.2f} to {on['shared_gpu_mib'] / 1024:.2f} GiB ({off['shared_gpu_mib']:,.0f} to {on['shared_gpu_mib']:,.0f} MiB)",
                transform=ax.transAxes, ha="center", color=MUTED, fontsize=9)
    return finish(fig, "spill.png", ["ASTRA_BUILD_LEDGER.json (M15c_host_kv_tier.measured_1m_profile; cites benchmarks/results/measure_1m_kvtier_*.json)"],
                  "Same profiler harness for both runs. The ledger's 13.9 to 5.7 is MiB divided by 1000, i.e. 13.57 to 5.57 GiB.")


# --- (iii) five-backend shootout ----------------------------------------------------

BACKENDS = ("llama", "mantissa", "pithos", "polystrata", "strata")


def shootout_points(data: dict) -> dict[str, dict]:
    """Per backend at 1M context: single-stream and swarm-aggregate server tok/s, with how each was reduced."""
    out: dict[str, dict] = {name: {} for name in BACKENDS}
    for row in data.get("rows", []):
        if row.get("backend") == "llama" and row.get("n_ctx") == CTX_1M and row.get("supported") and row.get("server_tok_s"):
            out["llama"]["single"] = (row["server_tok_s"], "1 run")
    for row in data.get("mantissa_1m", []):
        if row.get("server_tok_s"):
            out["mantissa"]["single"] = (row["server_tok_s"], "1 run")
    for row in data.get("mantissa_swarm", []):
        if row.get("aggregate_tok_s"):
            out["mantissa"]["swarm"] = (row["aggregate_tok_s"], f"{row.get('n', '?')} streams, 1 run")
    configs = [c for key in ("polystrata_tuning", "polystrata_optimum") for c in data.get(key, [])]
    singles = [c["single_stream_tok_s"] for c in configs if c.get("single_stream_tok_s")]
    swarms = [c["aggregate_tok_s"] for c in configs if c.get("aggregate_tok_s")]
    if singles:
        out["polystrata"]["single"] = (statistics.median(singles), f"median of {len(singles)} configs")
    if swarms:
        out["polystrata"]["swarm"] = (statistics.median(swarms), f"median of {len(swarms)} configs, max {max(swarms):.2f}")
    return out


def chart_backends() -> Path:
    path = RESULTS / "backend_shootout.json"
    points = shootout_points(load(path) or {})
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    width = 0.36
    for key, offset, color, hatch, label in (("single", -width / 2, BLUE, "", "single stream (server tok/s)"),
                                             ("swarm", width / 2, AMBER, "//", "swarm aggregate (server tok/s)")):
        xs = [i + offset for i, name in enumerate(BACKENDS) if key in points[name]]
        vals = [points[name][key][0] for name in BACKENDS if key in points[name]]
        bars = ax.bar(xs, vals, width=width, color=color, hatch=hatch, edgecolor=BG, label=label)
        bar_labels(ax, bars)
    for i, name in enumerate(BACKENDS):
        if not points[name]:
            no_data(ax, i, "no row in\nbackend_shootout.json")
        else:
            notes = [f"{k}: {points[name][k][1]}" for k in ("single", "swarm") if k in points[name]]
            ax.text(i, -0.1, "\n".join(notes), transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=MUTED)
    ax.set_xticks(range(len(BACKENDS)), ["llama.cpp" if n == "llama" else n.capitalize() if n != "polystrata" else "PolyStrata" for n in BACKENDS])
    ax.set_ylabel("tok/s, 1M context, Qwen4-35B-A3B IQ2_XXS")
    ax.set_title("Backend shootout: single stream and swarm aggregate are separate series", loc="left", fontsize=11)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, labelcolor=FG, loc="upper left")
    return finish(fig, "backends.png", [rel(path)], "A missing bar means that backend has no such measurement in the JSON. Different engines use different thinking and batch settings; read the JSON before comparing.")


# --- (iv) PolyStrata fast-coding ---------------------------------------------------

def chart_polystrata() -> Path:
    path = RESULTS / "polystrata_fast_coding.json"
    data = load(path)
    rows = data.get("rows", []) if isinstance(data, dict) else (data or [])
    contexts = sorted({r["n_ctx"] for r in rows if "n_ctx" in r})
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    width = 0.36
    for mode, offset, color, hatch, label in (("single", -width / 2, BLUE, "", "single stream"), ("swarm4", width / 2, AMBER, "//", "swarm, 4 streams")):
        xs, vals = [], []
        for i, ctx in enumerate(contexts):
            hit = next((r for r in rows if r.get("n_ctx") == ctx and r.get("mode") == mode and r.get("server_tok_s") is not None), None)
            if hit:
                xs.append(i + offset)
                vals.append(hit["server_tok_s"])
        bars = ax.bar(xs, vals, width=width, color=color, hatch=hatch, edgecolor=BG, label=label)
        bar_labels(ax, bars, "{:.1f}")
    ax.set_xticks(range(len(contexts)), [f"{c // 1024}K" for c in contexts])
    ax.set_xlabel("context window (tokens)")
    ax.set_ylabel("server tok/s (aggregate for swarm)")
    ax.set_title("PolyStrata fast-coding profile: single vs 4-stream swarm", loc="left", fontsize=11)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, labelcolor=FG)
    runs = sorted({r.get("n_runs") for r in rows if r.get("n_runs")})
    basis = f"median of {runs[0]} runs per row" if len(runs) == 1 else "one recorded sample per row (rerun file has medians of 3)" if not runs else "median of n runs per row"
    return finish(fig, "polystrata_fast_coding.png", [rel(path)], f"{basis}. Run-to-run variance is about +/-20%. Rows with recorded errors are kept; see the JSON.")


def main() -> int:
    style()
    for builder in (chart_roofline, chart_spill, chart_backends, chart_polystrata):
        print("wrote", rel(builder()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
