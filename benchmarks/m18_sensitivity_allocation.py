#!/usr/bin/env python3
"""M18 step 1: sensitivity-guided dense mixed-precision allocation.

Reads the llama-imatrix importance matrix (GGUF) and the model tensor inventory,
scores every dense tensor and proposes a mixed-precision allocation. The model
is NOT rewritten.

Per-column importance v_j = in_sum2_j / counts_j, the exact value llama.cpp's
quantizer consumes (common/imatrix-loader.cpp, tools/quantize/quantize.cpp):
in_sum2 is the sum of squared input activations of column j, counts the number
of tokens seen. Tensor summaries: mean(v), rms(v) = sqrt(mean(v^2)) and
score = sqrt(mean * rms). Protection score = score / bytes (importance per byte).

Allocation policy:
  - keep the current type for routers (ffn_gate_inp), every *_norm, DeltaNet
    gates (ssm_*), layers 0 and 39, and every tensor the imatrix does not cover;
  - for the other dense tensors, demote to Q3_K only when the protection score
    is in the lowest quartile (of that population) and Q3_K is below the current
    bits-per-weight;
  - never propose Q2_K for a tensor whose protection score is above the median
    (the Q3_K floor means Q2_K is never proposed at all).

usage: python benchmarks/m18_sensitivity_allocation.py [--model GGUF] [--imatrix DAT] [--out JSON]
"""
from __future__ import annotations
import os

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import gguf
import numpy as np

MIB = 1024 * 1024
ROOT = Path(__file__).resolve().parent.parent
MODEL_DEFAULT = ROOT / "tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
IMATRIX_DEFAULT = Path(os.environ.get("MIPMOE_WORK_DIR", ".mipmoe_work")) / "qwen4_imatrix.dat"
OUT_DEFAULT = ROOT / "benchmarks/results/m18_sensitivity_allocation.json"

DEMOTE_TARGET = "Q3_K"
Q2K = "Q2_K"
# types llama-quantize copies verbatim: never propose a quant type for them
VERBATIM_TYPES = {"F32", "F16", "BF16", "F64"}

QTYPES = {q.name: q for q in gguf.GGMLQuantizationType}


def is_dense(name: str) -> bool:
    return not ("_exps.weight" in name or "per_layer_token_embd" in name or "token_embd" in name)


def category(name: str) -> str:
    if name == "output.weight":
        return "lm_head"
    if "ffn_gate_inp" in name:
        return "router"
    if "norm" in name:
        return "norm"
    if "ssm_" in name:
        return "ssm"
    if "shexp" in name:
        return "shared_expert"
    if "ple_" in name:
        return "ple"
    if "hc_" in name:
        return "hc"
    if name.startswith("nextn.") or name.startswith("blk.40."):
        return "mtp_nextn"
    if "attn_" in name or "indexer." in name:
        return "attn"
    return "other"


def layer_of(name: str) -> int | None:
    if not name.startswith("blk."):
        return None
    try:
        return int(name.split(".")[1])
    except (IndexError, ValueError):
        return None


def protect_reasons(name: str) -> list[str]:
    reasons = []
    if "ffn_gate_inp" in name:
        reasons.append("router(ffn_gate_inp)")
    if "norm" in name:
        reasons.append("norm")
    if "ssm_" in name:
        reasons.append("deltanet(ssm_*)")
    if layer_of(name) in (0, 39):
        reasons.append(f"edge_layer(blk.{layer_of(name)})")
    return reasons


def type_bpw(qt) -> float:
    block, size = gguf.GGML_QUANT_SIZES[qt]
    return size * 8.0 / block


def model_shards(first: Path) -> list[Path]:
    if "-00001-of-" in first.name:
        prefix = first.name.split("-00001-of-")[0]
        return sorted(first.parent.glob(f"{prefix}-*-of-*.gguf"))
    return [first]


def read_inventory(first_shard: Path) -> dict[str, int]:
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts/gguf_tensor_inventory.py"), str(first_shard)],
        capture_output=True, text=True, check=True,
    )
    inv: dict[str, int] = {}
    for line in res.stdout.splitlines():
        p = line.split()
        if len(p) == 4:
            inv[p[0]] = int(p[1])
    return inv


def read_model_types(shards: list[Path]) -> dict[str, tuple]:
    info: dict[str, tuple] = {}
    for sp in shards:
        r = gguf.GGUFReader(str(sp), "r")
        for t in r.tensors:
            info[t.name] = (t.tensor_type, tuple(int(d) for d in t.shape))
    return info


def read_imatrix(path: Path):
    r = gguf.GGUFReader(str(path), "r")
    sums: dict[str, object] = {}
    counts: dict[str, object] = {}
    for t in r.tensors:
        if t.name.endswith(".in_sum2"):
            sums[t.name[: -len(".in_sum2")]] = t
        elif t.name.endswith(".counts"):
            counts[t.name[: -len(".counts")]] = t
    meta = {}
    for key in ("imatrix.datasets", "imatrix.chunk_count", "imatrix.chunk_size", "imatrix.stats_schema"):
        if key in r.fields:
            meta[key] = r.fields[key].contents()
    return sums, counts, meta


def column_importance(sum2: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray | None, str]:
    s2 = np.asarray(sum2, dtype=np.float64).ravel()
    c = np.asarray(counts, dtype=np.float64).ravel()
    if s2.size == 0 or c.size == 0:
        return None, "empty"
    if s2.size % c.size != 0:
        return None, "shape_mismatch"
    if not np.all(np.isfinite(s2)) or not np.all(np.isfinite(c)):
        return None, "nonfinite"
    if float(c.sum()) <= 0.0:
        return None, "zero_counts"
    ne0 = s2.size // c.size
    v = np.empty_like(s2)
    for j in range(c.size):
        block = s2[j * ne0:(j + 1) * ne0]
        if c[j] > 0:
            v[j * ne0:(j + 1) * ne0] = block / c[j]
        else:
            # same fallback as llama.cpp's quantizer
            v[j * ne0:(j + 1) * ne0] = 1.0
    return v, "ok"


def mib(nbytes: int) -> float:
    return nbytes / MIB


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL_DEFAULT), help="first shard of the model GGUF")
    ap.add_argument("--imatrix", default=str(IMATRIX_DEFAULT), help="llama-imatrix .dat (GGUF)")
    ap.add_argument("--out", default=str(OUT_DEFAULT), help="output JSON")
    args = ap.parse_args()

    model_first = Path(args.model)
    imatrix_path = Path(args.imatrix)
    out_path = Path(args.out)

    inv = read_inventory(model_first)
    tinfo = read_model_types(model_shards(model_first))
    sums, counts, imeta = read_imatrix(imatrix_path)

    records: list[dict] = []
    for name in sorted(inv):
        if not is_dense(name):
            continue
        nbytes = inv[name]
        qt, shape = tinfo[name]
        n_elements = 1
        for d in shape:
            n_elements *= d
        reasons = protect_reasons(name)
        rec = {
            "name": name,
            "category": category(name),
            "type": qt.name,
            "bytes": nbytes,
            "n_elements": n_elements,
            "shape": list(shape),
            "imatrix": "missing",
            "importance_mean": None,
            "importance_rms": None,
            "score": None,
            "protection_score": None,
            "protected": bool(reasons),
            "protect_reasons": reasons,
            "quartile": None,
            "rank": None,
            "percentile": None,
            "proposed_type": qt.name,
            "proposed_bytes": nbytes,
            "saved_bytes": 0,
        }
        if name in sums and name in counts:
            v, status = column_importance(sums[name].data, counts[name].data)
            rec["imatrix"] = status
            if v is not None:
                mean = float(v.mean())
                rms = float(math.sqrt(float(np.mean(v * v))))
                score = math.sqrt(mean * rms) if mean > 0.0 and rms > 0.0 else 0.0
                rec["importance_mean"] = mean
                rec["importance_rms"] = rms
                rec["score"] = score
                rec["protection_score"] = score / nbytes
        records.append(rec)

    # rank the scoreable, non-protected population (the tensors the policy can touch)
    pop = [r for r in records if r["protection_score"] is not None and not r["protected"]]
    pop.sort(key=lambda r: r["protection_score"], reverse=True)
    n_pop = len(pop)
    for rank, r in enumerate(pop, 1):
        r["rank"] = rank
        r["percentile"] = (n_pop - rank + 1) / n_pop

    vals = np.array([r["protection_score"] for r in pop], dtype=np.float64)
    q25 = float(np.quantile(vals, 0.25))
    med = float(np.quantile(vals, 0.50))
    q75 = float(np.quantile(vals, 0.75))

    for r in pop:
        p = r["protection_score"]
        r["quartile"] = "q1_lowest" if p <= q25 else "q2" if p <= med else "q3" if p <= q75 else "q4_highest"

    # allocation
    for r in records:
        cur = r["type"]
        target = cur
        note = None
        if r["protected"]:
            note = "protected"
        elif r["protection_score"] is None:
            note = "no imatrix data"
        elif cur in VERBATIM_TYPES:
            note = "verbatim type"
        elif r["quartile"] == "q1_lowest":
            tgt = QTYPES[DEMOTE_TARGET]
            if type_bpw(tgt) < type_bpw(QTYPES[cur]) and r["shape"][0] % gguf.GGML_QUANT_SIZES[tgt][0] == 0:
                target = DEMOTE_TARGET
                note = "lowest quartile"
            else:
                note = "target not smaller or row not block-aligned"
        else:
            note = "not lowest quartile"
        r["allocation_note"] = note
        r["proposed_type"] = target
        if target == cur:
            r["proposed_bytes"] = r["bytes"]
        else:
            block, size = gguf.GGML_QUANT_SIZES[QTYPES[target]]
            r["proposed_bytes"] = r["n_elements"] // block * size
        r["saved_bytes"] = r["bytes"] - r["proposed_bytes"]

    # Q2_K guard: never Q2_K above the median
    q2k_above_median = [
        r["name"] for r in records
        if r["proposed_type"] == Q2K and r["protection_score"] is not None and r["protection_score"] > med
    ]

    before = sum(r["bytes"] for r in records)
    after = sum(r["proposed_bytes"] for r in records)
    scoreable = [r for r in records if r["protection_score"] is not None]
    missing = [r for r in records if r["imatrix"] != "ok"]
    protected = [r for r in records if r["protected"]]
    demoted = [r for r in records if r["proposed_type"] != r["type"]]

    def tot(rs, key="bytes"):
        return sum(r[key] for r in rs)

    doc = {
        "milestone": "M18",
        "step": "sensitivity-guided dense mixed-precision allocation (measurement only)",
        "model": str(model_first),
        "imatrix": {
            "path": str(imatrix_path),
            "file_bytes": imatrix_path.stat().st_size,
            "tensor_entries": len(sums),
            **{k.split(".")[-1]: v for k, v in imeta.items()},
        },
        "inventory_source": "scripts/gguf_tensor_inventory.py (all shards)",
        "method": {
            "column_importance": "v_j = in_sum2_j / counts_j per input column (the value llama.cpp quantize consumes)",
            "tensor_mean": "mean(v_j)",
            "tensor_rms": "sqrt(mean(v_j^2))",
            "score": "sqrt(mean * rms)",
            "protection_score": "score / bytes (importance per byte)",
            "quartile_population": "dense tensors with imatrix data and no policy protection (n=%d)" % n_pop,
            "demote_rule": "lowest quartile -> Q3_K if Q3_K is below the current bpw and the row is 256-aligned",
            "protected_rule": "ffn_gate_inp, *_norm, ssm_*, blk.0.*, blk.39.*, missing imatrix, verbatim types",
        },
        "thresholds": {
            "q25_protection_score": q25,
            "median_protection_score": med,
            "q75_protection_score": q75,
            "population": n_pop,
        },
        "q2k_guard": {
            "rule": "never propose Q2_K above the median protection score",
            "q2k_proposed": sum(1 for r in records if r["proposed_type"] == Q2K),
            "violations": q2k_above_median,
        },
        "totals": {
            "dense_tensors": len(records),
            "dense_bytes_before": before,
            "dense_mib_before": round(mib(before), 3),
            "dense_bytes_after": after,
            "dense_mib_after": round(mib(after), 3),
            "cut_bytes": before - after,
            "cut_mib": round(mib(before - after), 3),
            "cut_pct": round((before - after) / before * 100.0, 3),
            "scoreable_tensors": len(scoreable),
            "scoreable_mib": round(mib(tot(scoreable)), 3),
            "missing_imatrix_tensors": len(missing),
            "missing_imatrix_mib": round(mib(tot(missing)), 3),
            "protected_tensors": len(protected),
            "protected_mib": round(mib(tot(protected)), 3),
            "demoted_tensors": len(demoted),
            "demoted_mib_before": round(mib(tot(demoted)), 3),
            "demoted_mib_after": round(mib(tot(demoted, "proposed_bytes")), 3),
        },
        "by_category": {},
        "top10_protected": [],
        "top10_compressible": [],
        "notes": [
            "output.weight (lm_head) has no imatrix entry: llama-imatrix did not process the output tensor. It stays at its current type and dominates the uncompressable bytes.",
            "blk.40.* (MTP/nextn head) has no imatrix entry either: the imatrix covers blk.0..blk.39 only. Those tensors stay at their current type.",
            "norms and small 1D tensors are not MUL_MAT inputs, so llama-imatrix never collected them. They are protected by policy.",
            "Q2_K is never proposed: the lowest-quartile floor is Q3_K, so the Q2_K-above-median guard has zero violations by construction.",
            "The imatrix file on disk is 2686417504 bytes. The 389 MB figure in the M18 brief does not match this file; all numbers here come from the file on disk.",
            "Cross-tensor importance is not normalized: absolute activation scale differs per tensor. The quartiles are rank-based, so the allocation is unaffected by a common scale factor.",
        ],
        "tensors": records,
    }

    # category rollup
    cats: dict[str, dict] = {}
    for r in records:
        c = cats.setdefault(r["category"], {"tensors": 0, "bytes_before": 0, "bytes_after": 0})
        c["tensors"] += 1
        c["bytes_before"] += r["bytes"]
        c["bytes_after"] += r["proposed_bytes"]
    for c in cats.values():
        c["mib_before"] = round(mib(c["bytes_before"]), 3)
        c["mib_after"] = round(mib(c["bytes_after"]), 3)
        c["cut_pct"] = round((c["bytes_before"] - c["bytes_after"]) / c["bytes_before"] * 100.0, 3) if c["bytes_before"] else 0.0
        del c["bytes_before"], c["bytes_after"]
    doc["by_category"] = dict(sorted(cats.items()))

    ranked = sorted(scoreable, key=lambda r: r["protection_score"], reverse=True)
    compressible = sorted(pop, key=lambda r: r["protection_score"])

    def brief(r):
        return {
            "name": r["name"],
            "type": r["type"],
            "mib": round(mib(r["bytes"]), 3),
            "score": r["score"],
            "protection_score": r["protection_score"],
            "protected": r["protected"],
            "proposed_type": r["proposed_type"],
            "saved_mib": round(mib(r["saved_bytes"]), 3),
        }

    doc["top10_protected"] = [brief(r) for r in ranked[:10]]
    doc["top10_compressible"] = [brief(r) for r in compressible[:10]]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    # ---- printout ----
    t = doc["totals"]
    print("== M18 sensitivity-guided dense allocation ==")
    print(f"imatrix : {imatrix_path} ({imatrix_path.stat().st_size} bytes, {len(sums)} tensor entries, "
          f"chunk {imeta.get('imatrix.chunk_size')} x {imeta.get('imatrix.chunk_count')})")
    print(f"model   : {model_first}")
    print(f"dense   : {t['dense_tensors']} tensors, {t['dense_mib_before']:.3f} MiB")
    print(f"scoreable {t['scoreable_tensors']} tensors ({t['scoreable_mib']:.3f} MiB); "
          f"missing imatrix {t['missing_imatrix_tensors']} ({t['missing_imatrix_mib']:.3f} MiB); "
          f"protected {t['protected_tensors']} ({t['protected_mib']:.3f} MiB)")
    print(f"population q25={q25:.6g} median={med:.6g} q75={q75:.6g} (protection = score/byte)")
    print(f"demoted : {t['demoted_tensors']} tensors, {t['demoted_mib_before']:.3f} -> {t['demoted_mib_after']:.3f} MiB")
    print()
    print("| rank | tensor | type | MiB | score | protection | proposed |")
    print("|---|---|---|---|---|---|---|")
    for i, r in enumerate(ranked[:10], 1):
        print(f"| {i} | {r['name']} | {r['type']} | {mib(r['bytes']):.3f} | {r['score']:.6g} | "
              f"{r['protection_score']:.6g} | {r['proposed_type']} |")
    print()
    print("| rank | tensor (most compressible, non-protected) | type | MiB | score | protection | proposed | saved MiB |")
    print("|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(compressible[:10], 1):
        print(f"| {i} | {r['name']} | {r['type']} | {mib(r['bytes']):.3f} | {r['score']:.6g} | "
              f"{r['protection_score']:.6g} | {r['proposed_type']} | {mib(r['saved_bytes']):.3f} |")
    print()
    print(f"dense total : {t['dense_mib_before']:.3f} MiB -> {t['dense_mib_after']:.3f} MiB "
          f"({t['cut_mib']:.3f} MiB, -{t['cut_pct']:.3f}%)")
    print(f"Q2_K guard  : {doc['q2k_guard']['q2k_proposed']} Q2_K proposals, {len(q2k_above_median)} violations")
    print("by category :")
    for c, v in doc["by_category"].items():
        print(f"  {c:14s} {v['tensors']:4d} tensors {v['mib_before']:10.3f} -> {v['mib_after']:10.3f} MiB (-{v['cut_pct']:.2f}%)")
    print(f"artifact: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
