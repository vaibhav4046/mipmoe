"""P0: exact per-tensor byte, tier and latency roofline audit.

usage: p0_byte_audit.py [model_gguf]

Supersedes the M14 audit with the concurrent-tier roofline equation, the measured
launch/sync term and the ranked bottleneck list. Writes
benchmarks/results/p0_byte_audit.json and prints a Markdown table.

Every weight byte comes from the actual GGUF tensor list, KV/recurrent/indexer from
the measured 1M load log, and the launch/sync term from the measured split timing.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

MIB = 1024*1024
ROOT = Path(__file__).resolve().parent.parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
OUT = ROOT / "benchmarks/results/p0_byte_audit.json"

# measured bandwidths, bytes/s
BW = {
    "vram": 163.5e9,
    "ram":  31.57e9,
    "pcie": 12.9e9,
    "nvme": 292e6,   # observed peak read, diagnose_bottleneck_latest.json
}

# measured 1M allocations, MiB (self-built -lv 4 load log)
KV_ATTN_MIB     = 5760.00
KV_IDX_MIB      = 1440.00
KV_RECR_MIB     =   63.09

# the 10 full-attention (QSA) layers, 0-based; the other 30 are Gated DeltaNet
QSA_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}

N_EXPERT     = 256
N_EXPERT_USED = 8


def inventory_lines(model: str) -> list[tuple[str, int]]:
    res = subprocess.run([sys.executable, str(ROOT / "scripts/gguf_tensor_inventory.py"), model],
                         capture_output=True, text=True, check=True)
    out = []
    for line in res.stdout.splitlines():
        p = line.split()
        if len(p) == 4:
            out.append((p[0], int(p[1])))
    return out


def layer_of(name: str) -> int | None:
    if not name.startswith("blk."):
        return None
    return int(name.split(".")[1])


def main() -> int:
    tensors = inventory_lines(MODEL)

    cat = {
        "lm_head": 0,
        "dense_deltanet": 0,
        "dense_qsa": 0,
        "shared_experts": 0,
        "routed_experts": 0,
        "router": 0,
        "input_embd": 0,
        "ple_table": 0,
        "other_dense": 0,
    }
    for name, nbytes in tensors:
        if name == "output.weight":
            cat["lm_head"] += nbytes
        elif name == "token_embd.weight":
            cat["input_embd"] += nbytes
        elif "per_layer_token_embd" in name:
            cat["ple_table"] += nbytes
        elif "shexp" in name:
            cat["shared_experts"] += nbytes
        elif "_exps.weight" in name:
            cat["routed_experts"] += nbytes
        elif "ffn_gate_inp" in name:
            cat["router"] += nbytes
        else:
            il = layer_of(name)
            if il is not None and il in QSA_LAYERS:
                cat["dense_qsa"] += nbytes
            elif il is not None:
                cat["dense_deltanet"] += nbytes
            else:
                cat["other_dense"] += nbytes

    # active bytes per token, exact from the inventory where possible
    active = {
        "lm_head":         cat["lm_head"],
        "dense_deltanet":  cat["dense_deltanet"],
        "dense_qsa":       cat["dense_qsa"],
        "shared_experts":  cat["shared_experts"],
        "routed_experts":  cat["routed_experts"]*N_EXPERT_USED//N_EXPERT,
        "router":          cat["router"],
        "input_embd":      2048*3,          # one iq4_nl row
        "ple_table":       16*128*9//16,    # 16 rows of 128 at ~4.5 bpw
        "other_dense":     cat["other_dense"],
        "kv_sparse_attn":  2048*576*10,     # selected rows, all QSA layers
        "kv_indexer_scan": KV_IDX_MIB*MIB,  # full indexer cache at 1M used
        "kv_recurrent":    int(KV_RECR_MIB*MIB),
    }

    tier = {
        "lm_head": "vram", "dense_deltanet": "vram", "dense_qsa": "vram",
        "shared_experts": "ram", "routed_experts": "ram", "router": "vram",
        "input_embd": "vram", "ple_table": "nvme",
        "other_dense": "vram",
        "kv_sparse_attn": "ram", "kv_indexer_scan": "vram", "kv_recurrent": "ram",
    }

    rows = []
    t_total = 0.0
    for k, b in active.items():
        t = b/BW[tier[k]]
        t_total += t
        rows.append({
            "category": k,
            "bytes_per_token": b,
            "mib_per_token": round(b/MIB, 3),
            "tier": tier[k],
            "tier_bw_gbps": round(BW[tier[k]]/1e9, 2),
            "tier_isolated_ceiling_tok_s": round(1.0/t, 1) if t > 0 else None,
        })
    ceiling = 1.0/t_total
    # accepted tokens per step needed for 100 tok/s: A = 100 * t_total
    a_needed = 100.0*t_total

    # concurrent tiers: the roofline equation takes the max of the tier times, not their sum
    tier_bytes: dict[str, int] = {}
    for k, b in active.items():
        tier_bytes[tier[k]] = tier_bytes.get(tier[k], 0) + b
    # weight bytes crossing PCIe in the current design: active experts + shared experts,
    # an upper bound, the exact bank hit rate is not traced yet
    b_pcie_weights = active["routed_experts"] + active["shared_experts"]
    tier_time = {t: tier_bytes[t]/BW[t] for t in tier_bytes}
    tier_time["pcie_weights_upper"] = b_pcie_weights/BW["pcie"]
    # measured overhead: 40 slot-map copies each with a backend sync (50-65 ms per graph
    # at 1M, see copy attribution) plus 414 splits x ~14 us measured launch floor
    t_overhead = 50e-3 + 414*14e-6
    t_concurrent = max(tier_time.values()) + t_overhead
    # after P3: no expert weight crosses PCIe
    t_concurrent_zero_pcie = max(tier_time["vram"], tier_time["ram"]) + t_overhead

    ranked = sorted(rows, key=lambda r: -(r["bytes_per_token"]/BW[r["tier"]]))
    bottlenecks = [
        {"rank": i + 1, "category": r["category"], "ms_per_token": round(r["bytes_per_token"]/BW[r["tier"]]*1e3, 2), "tier": r["tier"]}
        for i, r in enumerate(ranked[:3])
    ]
    bottlenecks.append({"rank": 4, "category": "pcie_weights_upper", "ms_per_token": round(tier_time["pcie_weights_upper"]*1e3, 2), "tier": "pcie"})
    bottlenecks.append({"rank": 5, "category": "launch_and_sync", "ms_per_token": round(t_overhead*1e3, 2), "tier": "overhead"})


    md = ["| category | MiB/token | tier | tier BW GB/s | tier-isolated ceiling tok/s |",
          "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['category']} | {r['mib_per_token']:.3f} | {r['tier']} | {r['tier_bw_gbps']} | {r['tier_isolated_ceiling_tok_s']} |")
    md.append(f"| **aggregate (A=1)** | **{sum(active.values())/MIB:.3f}** | | | **{ceiling:.2f}** |")

    doc = {
        "milestone": "M14",
        "model": MODEL,
        "source_inventory": "scripts/gguf_tensor_inventory.py (all tensors of both shards)",
        "measured_1m_allocations_mib": {"kv_attn": KV_ATTN_MIB, "kv_indexer": KV_IDX_MIB, "kv_recurrent": round(KV_RECR_MIB, 2)},
        "bandwidths_bytes_s": BW,
        "total_weight_bytes_mib": round(sum(cat.values())/MIB, 3),
        "category_totals_mib": {k: round(v/MIB, 3) for k, v in cat.items()},
        "active_per_token": rows,
        "active_total_mib": round(sum(active.values())/MIB, 3),
        "aggregate_ceiling_tok_s_A1": round(ceiling, 2),
        "accepted_tokens_per_step_needed_for_100_tps": round(a_needed, 3),
        "tier_bytes_mib": {t: round(b/MIB, 3) for t, b in tier_bytes.items()},
        "tier_ms_per_token": {t: round(v*1e3, 2) for t, v in tier_time.items()},
        "pcie_weight_bytes_upper_mib": round(b_pcie_weights/MIB, 3),
        "launch_and_sync_ms": round(t_overhead*1e3, 2),
        "concurrent_ceiling_tok_s_A1": round(1.0/t_concurrent, 2),
        "concurrent_ceiling_tok_s_A1_zero_pcie_weights": round(1.0/t_concurrent_zero_pcie, 2),
        "accepted_tokens_needed_for_100_tps_concurrent": round(100.0*t_concurrent, 3),
        "accepted_tokens_needed_for_100_tps_zero_pcie": round(100.0*t_concurrent_zero_pcie, 3),
        "top_bottlenecks": bottlenecks,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n".join(md))
    print(f"\naggregate tier floor: {t_total*1e3:.1f} ms/token at A=1 -> {ceiling:.2f} tok/s; 100 tok/s needs A >= {a_needed:.2f} or a smaller byte count")
    print(f"concurrent tiers: vram={tier_time['vram']*1e3:.1f} ms ram={tier_time['ram']*1e3:.1f} ms pcie_weights<={tier_time['pcie_weights_upper']*1e3:.1f} ms overhead={t_overhead*1e3:.1f} ms")
    print(f"concurrent ceiling A=1: {1.0/t_concurrent:.2f} tok/s (A needed for 100: {100.0*t_concurrent:.2f}); zero-PCIe-weights: {1.0/t_concurrent_zero_pcie:.2f} tok/s (A needed: {100.0*t_concurrent_zero_pcie:.2f})")
    print("top bottlenecks (ms/token):")
    for b in bottlenecks:
        print(f"  #{b['rank']} {b['category']:20s} {b['ms_per_token']:8.2f} ms ({b['tier']})")
    print(f"artifact: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
