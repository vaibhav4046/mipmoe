#!/usr/bin/env python3
"""Selectively re-quantize heavy dense 2D tensors in a Qwen4-35B-A3B GGUF.

Leaves routed experts (ffn_*_exps), token_embd, per_layer_token_embd (PLE engram),
and 1D/F32/F16/BF16 small tensors untouched so llama-quantize copies them verbatim.
"""
from __future__ import annotations

import argparse
import glob
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf


# Conservative DenseCompact profile: keep sensitive output/down/ssm_out at Q3_K,
# move large Q4_K/Q6_K/Q8_0 gate/proj/hc tensors to Q2_K (all natively supported in llama.cpp + Colibri).
DENSE_RULES_BALANCED = [
    ("output.weight", "Q3_K"),
    ("attn_qkv_gate.weight", "Q2_K"),
    ("ssm_out.weight", "Q3_K"),
    ("ssm_beta_alpha.weight", "Q4_K"),
    ("attn_output.weight", "Q3_K"),
    ("attn_q.weight", "Q2_K"),
    ("attn_k.weight", "Q3_K"),
    ("attn_v.weight", "Q3_K"),
    ("ffn_down_shexp.weight", "Q3_K"),
    ("ffn_gate_shexp.weight", "Q2_K"),
    ("ffn_up_shexp.weight", "Q2_K"),
    ("hc_attn_up.weight", "Q2_K"),
    ("hc_ffn_up.weight", "Q2_K"),
    ("hc_attn_down_inject.weight", "Q2_K"),
    ("hc_ffn_down_inject.weight", "Q2_K"),
    ("nextn.eh_proj.weight", "Q3_K"),
    ("nextn.hc_head_down.weight", "Q2_K"),
    ("nextn.hc_head_up.weight", "Q2_K"),
]

DENSE_RULES_AGGRESSIVE = [
    ("output.weight", "Q2_K"),
    ("attn_qkv_gate.weight", "Q2_K"),
    ("ssm_out.weight", "Q2_K"),
    ("ssm_beta_alpha.weight", "Q4_K"),
    ("attn_output.weight", "Q2_K"),
    ("attn_q.weight", "Q2_K"),
    ("attn_k.weight", "Q2_K"),
    ("attn_v.weight", "Q2_K"),
    ("ffn_down_shexp.weight", "Q2_K"),
    ("ffn_gate_shexp.weight", "Q2_K"),
    ("ffn_up_shexp.weight", "Q2_K"),
    ("hc_attn_up.weight", "Q2_K"),
    ("hc_ffn_up.weight", "Q2_K"),
    ("hc_attn_down_inject.weight", "Q2_K"),
    ("hc_ffn_down_inject.weight", "Q2_K"),
    ("nextn.eh_proj.weight", "Q2_K"),
    ("nextn.hc_head_down.weight", "Q2_K"),
    ("nextn.hc_head_up.weight", "Q2_K"),
]


def choose_target_type(name: str, orig_type: str, rules: list[tuple[str, str]]) -> str:
    if "exps.weight" in name or "per_layer_token_embd" in name or "token_embd" in name:
        return orig_type
    if orig_type in ("F32", "F16", "BF16"):
        return orig_type
    for pat, target in rules:
        if pat in name:
            return target
    return orig_type


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="First shard of input GGUF")
    ap.add_argument("--output", required=True, help="First shard of output GGUF")
    ap.add_argument("--profile", choices=["balanced", "aggressive"], default="balanced")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--imatrix", default=None, help="importance matrix (.dat) for the requantization")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--quantize-bin",
        default=r"D:\project\mipmoe\tools\llama\llama-quantize.exe",
    )
    args = ap.parse_args()

    in_path = Path(args.input)
    if "-00001-of-" in in_path.name:
        prefix = in_path.name.split("-00001-of-")[0]
        shards = sorted(in_path.parent.glob(f"{prefix}-*-of-*.gguf"))
    else:
        shards = [in_path]

    rules = DENSE_RULES_BALANCED if args.profile == "balanced" else DENSE_RULES_AGGRESSIVE
    overrides: list[str] = []
    changed = 0
    for sp in shards:
        r = gguf.GGUFReader(str(sp), "r")
        for t in r.tensors:
            orig = t.tensor_type.name
            tgt = choose_target_type(t.name, orig, rules)
            overrides.append(f"{t.name}={tgt}")
            if tgt != orig:
                changed += 1

    print(f"Scanned {len(shards)} shards, {len(overrides)} tensors, {changed} dense overrides ({args.profile}).")

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write("\n".join(overrides) + "\n")
        tt_file = tf.name

    try:
        cmd = [
            args.quantize_bin,
            "--allow-requantize",
            "--keep-split",
            "--output-tensor-type",
            "Q3_K" if args.profile == "balanced" else "Q2_K",
            "--token-embedding-type",
            "IQ4_NL",
            "--tensor-type-file",
            tt_file,
        ]
        if args.dry_run:
            cmd.append("--dry-run")
        if args.imatrix:
            cmd.extend(["--imatrix", args.imatrix])
        cmd.extend([str(in_path), str(args.output), "Q4_K", str(args.threads)])
        print("Running:", " ".join(cmd))
        res = subprocess.run(cmd, check=False)
        return res.returncode
    finally:
        Path(tt_file).unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
