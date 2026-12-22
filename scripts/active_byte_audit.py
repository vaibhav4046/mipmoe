"""Active-bytes-per-token audit of the model.

usage: active_byte_audit.py <inventory.txt> [n_expert_used n_expert]

inventory.txt: one "name nbytes" line per tensor (scripts/gguf_tensor_inventory.py).
Prints the per-category byte table, the active bytes per token, and the
VRAM/RAM/NVMe split of the active bytes under the placement policy.
"""
from __future__ import annotations

import sys

MIB = 1024*1024
GIB = 1024*MIB

path = sys.argv[1]
n_used = int(sys.argv[2]) if len(sys.argv) > 2 else 8
n_expert = int(sys.argv[3]) if len(sys.argv) > 3 else 256

groups = {
    "lm_head": 0,          # output.weight
    "token_embd": 0,       # input embedding, one row read per token
    "ple_table": 0,        # per_layer_token_embd, a few rows read per token
    "shared_experts": 0,
    "routed_experts": 0,
    "router": 0,
    "dense_attn": 0,       # attention / DeltaNet / output projections and norms
    "other": 0,
}

# VRAM/RAM split of the categories under the placement policy of the runtime:
# dense tensors in VRAM (up to the budget), experts and PLE in host/NVMe.
for line in open(path, encoding="utf-8"):
    parts = line.split()
    if len(parts) != 2:
        continue
    name, nbytes = parts[0], int(parts[1])
    if name == "output.weight":
        groups["lm_head"] += nbytes
    elif name == "token_embd.weight":
        groups["token_embd"] += nbytes
    elif "per_layer_token_embd" in name:
        groups["ple_table"] += nbytes
    elif "shexp" in name:
        groups["shared_experts"] += nbytes
    elif "_exps.weight" in name:
        groups["routed_experts"] += nbytes
    elif "ffn_gate_inp" in name:
        groups["router"] += nbytes
    elif any(k in name for k in ("attn_", "ssm_", "hc_", "indexer", "ple_conv", "_norm", "output_hc")):
        groups["dense_attn"] += nbytes
    else:
        groups["other"] += nbytes

# active bytes per token: every dense weight once, routed experts by the selected share
active = {
    "lm_head": groups["lm_head"],
    "token_embd": 2048*3,                                   # one iq4_nl row
    "ple_table": 16*128 if "per_layer_token_embd" else 0,   # 16 rows of 128 values at ~4.5 bpw
    "shared_experts": groups["shared_experts"],
    "routed_experts": groups["routed_experts"]*n_used//n_expert,
    "router": groups["router"],
    "dense_attn": groups["dense_attn"],
    "other": groups["other"],
}

print(f"{'category':16s} {'total MiB':>12s} {'active MiB':>12s}")
tot = act = 0
for k, v in groups.items():
    print(f"{k:16s} {v/MIB:12.1f} {active[k]/MIB:12.1f}")
    tot += v
    act += active[k]
print(f"{'TOTAL':16s} {tot/MIB:12.1f} {act/MIB:12.1f}")
print(f"active bytes per token: {act/GIB:.4f} GiB")

# the tier that each active byte is read from
vram_budget = 6144*MIB
vram_dense = min(vram_budget, active["dense_attn"] + active["other"] + active["router"] + active["lm_head"] + active["token_embd"])
vram = vram_dense
host = active["shared_experts"] + active["routed_experts"]
nvme = active["ple_table"]
print(f"active VRAM: {vram/MIB:.1f} MiB, active host: {host/MIB:.1f} MiB, active NVMe: {nvme/MIB:.1f} MiB")
print(f"dense total in VRAM would need {(active['dense_attn']+active['other']+active['router']+active['lm_head']+active['token_embd'])/MIB:.1f} MiB of {vram_budget/MIB:.0f}")

# KV reads per token at full 1M context
kv_attn = 2048*576*10
idx_cache = 1440*MIB
print(f"KV sparse attention reads: {kv_attn/MIB:.1f} MiB/token")
print(f"indexer scan at 1M used (1440 MiB cache): {idx_cache/MIB:.1f} MiB/token")
print(f"KV + indexer at 1M: {(kv_attn+idx_cache)/MIB:.1f} MiB/token")
