"""Generate a dependency-free HTML/SVG Pareto summary from measured JSON files.

No matplotlib, no network access. Source files:
  benchmarks/results/roofline_latest.json
  benchmarks/results/trace_replay_latest.json
  eval_outputs/eval_report.json
  benchmarks/results/moe_cache_sweep_latest.json  (optional, live llama-server only)
"""
from __future__ import annotations

import datetime
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
OUT = RESULTS / "pareto_report.html"


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def esc(value) -> str:
    return html.escape(str(value))


def svg_bars(title: str, labels: list[str], values: list[float], unit: str) -> str:
    width, height = 720, 300
    left, top, bottom = 60, 30, 60
    plot_w, plot_h = width - left - 30, height - top - bottom
    peak = max(values) if values else 1.0
    peak = peak if peak > 0 else 1.0
    count = max(1, len(values))
    slot = plot_w / count
    bar_w = slot * 0.62
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}" '
        'style="width:100%;max-width:720px;background:#0e1118;border:1px solid #252b38;border-radius:10px">',
        f'<text x="{left}" y="20" fill="#e7ecf5" font-size="13">{esc(title)}</text>',
    ]
    for tick in range(5):
        y = top + plot_h * tick / 4
        value = peak * (1 - tick / 4)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" '
            'stroke="#252b38" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" fill="#8b97ad" font-size="11" '
            f'text-anchor="end">{value:.1f}</text>'
        )
    for index, (label, value) in enumerate(zip(labels, values)):
        bar_h = plot_h * (value / peak)
        x = left + index * slot + (slot - bar_w) / 2
        y = top + plot_h - bar_h
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
            'rx="4" fill="#5ee6a8"/>'
        )
        parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" fill="#e7ecf5" '
            f'font-size="11" text-anchor="middle">{value:.2f}</text>'
        )
        parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{top + plot_h + 18:.1f}" fill="#8b97ad" '
            f'font-size="10" text-anchor="middle">{esc(label)}</text>'
        )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 10}" fill="#8b97ad" '
        f'font-size="11" text-anchor="middle">{esc(unit)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    roofline = load(RESULTS / "roofline_latest.json") or {}
    trace = load(RESULTS / "trace_replay_latest.json") or {}
    evaluation = load(ROOT / "eval_outputs" / "eval_report.json") or {}
    sweep = load(RESULTS / "moe_cache_sweep_latest.json")
    engram = load(RESULTS / "engram_fix_latest.json")
    cpu_int = load(RESULTS / "cpu_vpmaddubsw_latest.json")
    async_kv = load(RESULTS / "async_kv_recall_latest.json")
    dynamic = load(RESULTS / "dynamic_lod_pareto_latest.json")
    cuda = load(RESULTS / "cuda_sm86_latest.json")
    speed = load(RESULTS / "speed_push_latest.json")
    prefix = load(RESULTS / "persistent_prefix_latest.json")

    ceilings = roofline.get("decode_ceiling_tok_s_cpu_ram", {})
    labels = ["2-bit", "MipMoE dyn", "4-bit", "FP8"]
    values = [
        float(ceilings.get("2bit_lod0", 0)),
        float(ceilings.get("mipmoe_dynamic", 0)),
        float(ceilings.get("4bit_uniform", 0)),
        float(ceilings.get("fp8_parity", 0)),
    ]
    ceiling_chart = svg_bars(
        "Batch-1 CPU-RAM decode ceiling (theoretical, 3B active params)",
        labels, values, "tok/s — ceiling, NOT measured model throughput",
    )

    results = trace.get("results", [])
    hit_labels = [f"{r['policy'][:4]}/{r['capacity_slots_per_layer']}" for r in results]
    hit_values = [float(r["hit_rate_pct"]) for r in results]
    hit_chart = svg_bars(
        "Synthetic Zipf trace: VRAM expert-cache hit rate",
        hit_labels, hit_values, "% hit rate (simulation, not llama-server)",
    )

    hardware = roofline.get("hardware", {})
    auto = roofline.get("auto_tuned", {})
    app_rows = "\n".join(
        f"<tr><td>{esc(r.get('task'))}</td><td>{'PASS' if r.get('passed') else 'FAIL'}</td>"
        f"<td>{esc(r.get('attempts'))}</td><td>{len(r.get('checks', []))}</td></tr>"
        for r in evaluation.get("results", [])
    )
    trace_rows = "\n".join(
        f"<tr><td>{esc(r.get('scenario','baseline'))}</td>"
        f"<td>{esc(r['policy'])}</td><td>{r['capacity_slots_per_layer']}</td>"
        f"<td>{r['hit_rate_pct']:.2f}</td><td>{r['avg_effective_bits_per_param']:.3f}</td>"
        f"<td>{r['active_bytes_saved_vs_uniform_4bit_pct']:.2f}</td>"
        f"<td>{r['pcie_bytes_avoided_gb']:.2f}</td></tr>"
        for r in results
    )
    sweep_block = (
        "<p>Live sweep data is not present.</p>"
        if not sweep
        else f"<pre>{esc(json.dumps(sweep, indent=2)[:6000])}</pre>"
    )

    def table(headers: list[str], rows: list[list[object]]) -> str:
        head = "".join(f"<th>{esc(h)}</th>" for h in headers)
        body = "".join(
            "<tr>" + "".join(f"<td>{esc(cell)}</td>" for cell in row) + "</tr>"
            for row in rows
        )
        return f"<table><tr>{head}</tr>{body}</table>"

    engram_rows = [
        [r["config"], r["prompt_eval_tok_s"], r["decode_tok_s"],
         r["moe_cache_hit_pct"], r["shared_gpu_growth_mb"], r["min_ram_gb"]]
        for r in (engram or {}).get("results", [])
    ]
    engram_block = table(
        ["Config", "Prefill tok/s", "Decode tok/s", "Cache hit %",
         "Shared GPU growth MiB", "Min RAM GB"], engram_rows,
    ) if engram_rows else "<p>engram_fix_latest.json absent</p>"

    cpu_rows = [
        [r["working_set"], r["bits"], r["scalar_gbps"], r["vpmaddubsw_gbps"],
         r["speedup"], r["pct_of_this_stream"]]
        for r in (cpu_int or {}).get("bench", [])
    ]
    cpu_block = table(
        ["Working set", "Bits", "Scalar GB/s", "VPMADDUBSW GB/s", "Speedup",
         "% of this run's STREAM"], cpu_rows,
    ) if cpu_rows else "<p>cpu_vpmaddubsw_latest.json absent</p>"

    async_rows = [
        [r["effective_context_tokens"], r["sync"]["stall_ms_per_step"],
         r["async"]["stall_ms_per_step"], r["sync"]["compute_utilization_pct"],
         r["async"]["compute_utilization_pct"], r["sync"]["p99_ms"],
         r["async"]["p99_ms"], r["stall_reduction_pct"]]
        for r in (async_kv or {}).get("results", [])
    ]
    async_block = table(
        ["Effective ctx", "Sync stall ms", "Async stall ms", "Sync util %",
         "Async util %", "Sync p99 ms", "Async p99 ms", "Stall reduction %"],
        async_rows,
    ) if async_rows else "<p>async_kv_recall_latest.json absent</p>"

    dynamic_rows = [
        [r["lod1_refinement_ratio"], r["effective_bits_per_param"],
         r["bytes_moved_per_token_gb"], r["latency_ms_per_token"],
         r["cosine_similarity_vs_full_precision"]]
        for r in (dynamic or {}).get("results", [])
    ]
    dynamic_block = table(
        ["LOD-1 ratio", "Effective bits", "GB/token", "ms/token",
         "Cosine vs FP"], dynamic_rows,
    ) if dynamic_rows else "<p>dynamic_lod_pareto_latest.json absent</p>"

    cuda_status = (cuda or {}).get("status", "unknown")
    speed_rows = [
        [r["name"], r["prompt_eval_tok_s"], r["decode_tok_s"], r["moe_cache_hit_pct"]]
        for r in (speed or {}).get("results", [])
    ]
    speed_block = table(
        ["Config", "Prefill tok/s", "Decode tok/s", "Cache hit %"], speed_rows,
    ) if speed_rows else "<p>speed_push_latest.json absent</p>"
    prefix_block = (
        "<pre>" + esc(json.dumps(prefix, indent=2)) + "</pre>"
        if prefix else "<p>persistent_prefix_latest.json absent</p>"
    )

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>MipMoE Pareto report</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin:0; padding:24px; background:#0b0d12; color:#e7ecf5;
 font:14px/1.6 ui-sans-serif,system-ui,"Segoe UI",sans-serif; }}
h1 {{ font-size:22px; }} h2 {{ font-size:15px; margin-top:32px; color:#8b97ad; text-transform:uppercase; letter-spacing:.08em; }}
table {{ border-collapse:collapse; width:100%; max-width:900px; }}
th,td {{ border:1px solid #252b38; padding:7px 10px; text-align:left; font-size:13px; }}
th {{ background:#151922; }} code {{ color:#5ee6a8; }}
.note {{ border-left:3px solid #ffb454; padding:8px 14px; background:#1d1710; color:#ffd9a0; }}
</style></head><body>
<h1>MipMoE — measured Pareto summary</h1>
<p>Generated {esc(datetime.datetime.now().isoformat(timespec='seconds'))} from local JSON files.
Every number below comes from a command run on this host; nothing is copied from a paper.</p>
<p class="note">The &gt;1000 tok/s in the eval report is the deterministic mock fixture, not model speed.
Live llama-server b13002 was measured; CUDA status: {esc(cuda_status)}. Dynamic-LOD tok/s figures are
from a simulated 8-expert NumPy routing sweep, not end-to-end model decode.</p>

<h2>Host &amp; roofline</h2>
<table><tr><th>Item</th><th>Value</th></tr>
<tr><td>GPU</td><td>{esc(hardware.get('gpu','unknown'))}</td></tr>
<tr><td>VRAM total / safe budget</td><td>{esc(hardware.get('vram_total_mb',0))} MB / {esc(auto.get('safe_vram_budget_mb',0))} MB</td></tr>
<tr><td>Auto-tuned MoE cache / CPU share</td><td>{esc(auto.get('moe_cache_mib',0))} MiB / {esc(auto.get('cpu_share',0))}</td></tr>
<tr><td>RAM copy (NumPy, 256 MB)</td><td>{esc(roofline.get('ram_copy_gbps_numpy',0))} GB/s</td></tr>
<tr><td>RAM copy (C++ OpenMP STREAM)</td><td>{esc(roofline.get('ram_copy_gbps_cpp_openmp',0))} GB/s</td></tr>
<tr><td>Storage sequential read</td><td>{esc(roofline.get('disk_seq_read_gbps',0))} GB/s</td></tr>
</table>
{ceiling_chart}

<h2>Cache-policy trace replay (synthetic)</h2>
{hit_chart}
<table><tr><th>Scenario</th><th>Policy</th><th>Slots</th><th>Hit %</th><th>Effective bits</th>
<th>Bytes saved %</th><th>PCIe avoided GB</th></tr>{trace_rows}</table>

<h2>Interactive app verification — backend_mode: {esc(evaluation.get('backend_mode','unknown'))}</h2>
<table><tr><th>App</th><th>Result</th><th>Attempts</th><th>Assertions</th></tr>{app_rows}</table>

<h2>Live llama-server MoE-cache sweep</h2>
{sweep_block}

<h2>SSD-engram / MTP live fix (llama-server b13002)</h2>
{engram_block}
<p>{esc((engram or {}).get('verdict',''))}</p>

<h2>CPU VPMADDUBSW bit-plane kernel</h2>
{cpu_block}
<p>Prior uncontended STREAM roofline: {esc((cpu_int or {}).get('stream_gbps_prior_uncontended',''))} GB/s.
The in-run STREAM value was {esc((cpu_int or {}).get('stream_gbps_this_run',''))} GB/s because the
engram variants were still running in the background.</p>

<h2>Async overlapped sparse-KV recall</h2>
{async_block}

<h2>Dynamic LOD refinement Pareto (simulated routing, NumPy reference)</h2>
{dynamic_block}

<h2>Live speed push (llama-server b13002)</h2>
{speed_block}
<p>Best measured decode: {esc((speed or {}).get('best_decode_tok_s',''))} tok/s. 100 tok/s not reached.</p>

<h2>Persistent prefix checkpoint (1M strategy)</h2>
{prefix_block}

<h2>Pending live GPU / weights</h2>
<ul>
<li><code>llama_moe_cache:</code> hit/miss summary at <code>-lv 4</code> and dedicated vs Shared GPU Memory</li>
<li>Real sustained decode tok/s, KL divergence, HumanEval / BFCL parity</li>
<li>CUDA bit-plane kernel compilation, Nsight zero-bubble timeline, % of 144 GB/s GDDR6 roofline</li>
</ul>
</body></html>
"""
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUT.write_text(doc, encoding="utf-8")
    print(f"Saved {OUT}")
    print(f"Sources: roofline={bool(roofline)} trace={bool(trace)} "
          f"eval={bool(evaluation)} sweep={bool(sweep)}")


if __name__ == "__main__":
    main()
