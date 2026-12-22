#!/usr/bin/env python3
"""Collect real per-layer REAP expert saliency S_{l,j} across all 40 trunk layers.

Uses Colibri's qwen38.exe Q38_ACT_DUMP on balanced calibration + held-out
validation prompts (enterprise/coding + general prose) to capture true
hidden-state inputs x_l at all 40 trunk layers (l=0..39). Evaluates real
dequantized Qwen4-35B-A3B-UD-IQ2_XXS expert weights (IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS)
via ggml-base.dll and measures layer-wise cosine & gate-mass retention curves
for M in {128, 104, 96}.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gguf_inspect import Reader  # noqa: E402

DEFAULT_GGUF = ROOT / "tools" / "models" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
DEFAULT_SNAP = ROOT / "tools" / "models" / "qwen4-colibri"
DEFAULT_QWEN38 = ROOT / "tools" / "colibri" / "release" / "cuda" / "qwen38.exe"
DEFAULT_LLAMA_DIR = ROOT / "tools" / "llama"
DEFAULT_OUT = ROOT / "benchmarks" / "results" / "reap_40layer_saliency.json"

# Balanced 50/50 Code+Technical vs General Prose calibration & validation prompts
CALIB_ENTERPRISE_CODING = [
    "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
    "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    intervals.sort()\n    out = []\n    for s, e in intervals:\n        if not out or s > out[-1][1]:\n            out.append((s, e))\n        else:\n            out[-1] = (out[-1][0], max(out[-1][1], e))\n    return out",
    "def is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    if n in (2, 3):\n        return True\n    if n % 2 == 0 or n % 3 == 0:\n        return False\n    i = 5\n    while i * i <= n:\n        if n % i == 0 or n % (i + 2) == 0:\n            return False\n        i += 6\n    return True",
    "import heapq\ndef dijkstra(adj: dict[int, list[tuple[int, int]]], src: int) -> dict[int, int]:\n    dist = {src: 0}\n    pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, 10**18):\n            continue\n        for v, w in adj.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, 10**18):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist",
    "SELECT vendor_gstin, hsn_code, SUM(taxable_amt) AS base_val, SUM(igst_amt) AS igst FROM erp_purchase_register WHERE fy = '2026-27' AND itc_eligible = 1 GROUP BY vendor_gstin, hsn_code HAVING SUM(igst_amt) > 50000 ORDER BY igst DESC;",
    "Reconcile GSTR-2B JSON invoice INV-2026-8841 from supplier GSTIN 27AABCU9603R1ZM taxable value INR 148500.00 CGST 9% 13365.00 SGST 9% 13365.00 against Tally voucher PUR/26-27/4412.",
    "Implement a lock-free SPSC ring buffer in C++20 using std::atomic<size_t> with acquire-release memory ordering, cache-line padding to prevent false sharing, and power-of-two capacity masking.",
    "__global__ void fused_gate_up_gemv(const uint4* __restrict__ Wg, const uint4* __restrict__ Wu, const half* __restrict__ x, float* __restrict__ out, int K) {\n    int tid = threadIdx.x;\n    float acc_g = 0.0f, acc_u = 0.0f;\n    for (int i = tid; i < K; i += blockDim.x) { /* warp-reduce dot */ }\n}",
    "Write a Rust parser for binary TLV telemetry frames with zero-copy slice borrowing, explicit length bounds checks, and graceful EOF error propagation without panicking.",
    "Explain how virtual memory page tables, TLB shootdowns, and copy-on-write fork semantics interact in Linux when an inference server mmaps a multi-gigabyte model file.",
]

VAL_ENTERPRISE_CODING = [
    "Reconcile GSTR-2B entry GSTIN 22AAACG4112B1Z9 invoice INV-9910 taxable INR 210000 IGST 18% 37800 against Tally ledger PUR/26-27/5109; identify missing e-Invoice IRN.",
    "SELECT ledger_name, voucher_no, amount, tds_section FROM tally_daybook WHERE voucher_type = 'Payment' AND amount >= 30000 AND tds_deducted = 0 ORDER BY voucher_date DESC;",
    "Write a Python function using numpy to compute exact per-token cosine similarity between two [N, D] activation matrices without NaN on zero rows.",
    "Explain how Windows WDDM shared GPU memory spillover happens when CUDA allocations exceed dedicated VRAM on a 6 GB laptop GPU and how to avoid pagefile thrashing.",
]

CALIB_GENERAL_PROSE = [
    "Explain how neutron stars form during core-collapse supernovae: when a massive star exhausts nuclear fusion in its iron core, electron degeneracy pressure fails above the Chandrasekhar limit, triggering rapid gravitational collapse, inverse beta decay, and a rebound shock.",
    "Write a vivid paragraph set in a rain-soaked 1920s jazz club in New Orleans where an aging trumpeter steps onto a dim stage and discovers a half-forgotten melody that quiets the room.",
    "Compare the structural engineering of Gothic cathedrals in northern France—pointed arches, ribbed vaults, and flying buttresses—with the classical symmetry and hemispherical domes of Renaissance basilicas in Florence.",
    "Explain the biochemical steps of the Calvin cycle in C3 plants, detailing carbon fixation by RuBisCO, reduction of 3-PGA to G3P using ATP and NADPH, regeneration of RuBP, and why photorespiration reduces efficiency under heat.",
    "Summarize the causes and long-term diplomatic consequences of the Peace of Westphalia in 1648, focusing on how territorial sovereignty reshaped European statecraft after the Thirty Years' War.",
    "Describe a traditional Neapolitan pizza dough fermentation schedule using 65% hydration, finely milled type 00 flour, minimal yeast, and a 48-hour cold retard to develop gluten extensibility and complex aroma.",
    "Analyze the recurring motif of sleeplessness and guilt across Shakespeare's Macbeth, particularly how Act II Scene 2 links bloodstained hands with fractured conscience and the illusion of royal security.",
    "Explain how echolocation operates in odontocetes such as bottlenose dolphins, covering click generation in the phonic lips, beam focusing through the lipid melon, and acoustic reception via the lower jaw.",
    "Trace the evolution of chess opening theory from nineteenth-century Romantic gambits centered on rapid king-side attacks to twentieth-century hypermodern defenses that control the center from the flanks.",
    "Describe the geological uplift of the Himalayas through the ongoing continental collision of the Indian and Eurasian tectonic plates, including crustal thickening, thrust faulting, and monsoon erosion.",
    "Explain how CRISPR-Cas9 ribonucleoprotein complexes locate target DNA sequences via PAM motif scanning, R-loop formation, and dual-endonuclease cleavage by the HNH and RuvC domains.",
    "Compare Stoic ethics in Marcus Aurelius's Meditations—duty, rational agency, and acceptance of fate—with Epicurean philosophy's pursuit of ataraxia through modest friendship and freedom from fear.",
    "Explain why Venus developed a runaway greenhouse atmosphere dominated by dense carbon dioxide and sulfuric acid clouds, whereas Mars lost its magnetic dynamo and much of its primordial atmosphere to solar wind.",
    "Describe how ocean thermohaline circulation transports thermal energy from tropical surface waters toward the North Atlantic, where cooling and brine rejection drive deep-water formation.",
]

VAL_GENERAL_PROSE = [
    "Discuss the differences between Impressionist brushwork in Claude Monet's water lilies and Post-Impressionist color theory in Georges Seurat.",
    "Explain how oceanic thermohaline circulation redistributes heat from equatorial waters toward the North Atlantic.",
    "Describe how polyphonic counterpoint evolved from medieval organum to Johann Sebastian Bach's Well-Tempered Clavier.",
    "Explain why Venus experiences a runaway greenhouse effect while Mars lost most of its primordial atmosphere.",
]


class GgmlDequant:
    """Fast C dequantizer backed by llama.cpp's ggml-base.dll."""

    def __init__(self, llama_dir: Path) -> None:
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(llama_dir))
        self.lib = ctypes.CDLL(str(llama_dir / "ggml-base.dll"))
        self.lib.ggml_get_type_traits.restype = ctypes.POINTER(ctypes.c_uint64)
        self._traits: dict[int, tuple[int, int, Any]] = {}

    def _get(self, tid: int):
        if tid not in self._traits:
            self.lib.ggml_quantize_init(tid)
            p = self.lib.ggml_get_type_traits(tid)
            blck_size = int(p[1])
            type_size = int(p[3])
            to_float = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(p[5])
            self._traits[tid] = (blck_size, type_size, to_float)
        return self._traits[tid]

    def byte_size(self, tid: int, n_elems: int) -> int:
        blck, tsz, _ = self._get(tid)
        return (n_elems // blck) * tsz

    def dequant(self, raw: bytes, tid: int, shape: tuple[int, ...]) -> np.ndarray:
        n = 1
        for d in shape:
            n *= int(d)
        if tid == 0:
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        blck, tsz, to_float = self._get(tid)
        expected = (n // blck) * tsz
        if len(raw) != expected:
            raise ValueError(f"type {tid}: expected {expected} bytes for {shape}, got {len(raw)}")
        src = np.frombuffer(raw, dtype=np.uint8)
        dst = np.empty(n, dtype=np.float32)
        to_float(src.ctypes.data, dst.ctypes.data, n)
        return dst.reshape(shape)


def collect_dump(
    qwen38_exe: Path,
    snap_dir: Path,
    prompts: list[str],
    dump_dir: Path,
    max_t: int = 512,
    batch_prompts: int = 4,
) -> None:
    """Run qwen38.exe with Q38_ACT_DUMP in small low-RSS batches to capture real x_l & routes."""
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["SNAP"] = str(snap_dir)
    env["Q38_ACT_DUMP"] = str(dump_dir)
    env["N_NEW"] = "1"
    env["Q38_MTP"] = "0"
    env["Q38_MAXT"] = str(max_t)
    env["COLI_CUDA"] = "0"

    t0 = time.perf_counter()
    for b0 in range(0, len(prompts), batch_prompts):
        chunk = prompts[b0 : b0 + batch_prompts]
        prompt_file = dump_dir / "_prompts.txt"
        prompt_file.write_text("\n\n".join(chunk) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [str(qwen38_exe), "8", "4", str(prompt_file)],
            env=env,
            cwd=str(qwen38_exe.parent),
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"qwen38.exe failed ({proc.returncode}) at batch {b0}:\n"
                f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
            )
    dt = time.perf_counter() - t0
    print(f"[dump] {dump_dir.name}: {len(prompts)} prompts captured in {dt:.1f}s", flush=True)


def read_dump_layer(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse Q38DMP1 binary -> (idx [N, K], gates [N, K], x [N, H])."""
    raw = path.read_bytes()
    if len(raw) < 16 or raw[:8] != b"Q38DMP1\x00":
        raise ValueError(f"Invalid Q38DMP1 header in {path}")
    H, K = struct.unpack("<ii", raw[8:16])
    rec_bytes = K * 4 + K * 4 + H * 4
    payload = raw[16:]
    n = len(payload) // rec_bytes
    if len(payload) % rec_bytes != 0:
        raise ValueError(f"Truncated record in {path}: rem={len(payload) % rec_bytes}")
    rec_dt = np.dtype([("idx", "<i4", (K,)), ("gates", "<f4", (K,)), ("x", "<f4", (H,))])
    arr = np.frombuffer(payload, dtype=rec_dt, count=n)
    return arr["idx"].copy(), arr["gates"].copy(), arr["x"].copy()


def route_topk(x: np.ndarray, wr: np.ndarray, k: int = 8, keep_idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Exact Qwen4 softmax + top-k + norm_topk_prob routing."""
    if keep_idx is not None:
        logits = x @ wr[keep_idx].T
    else:
        logits = x @ wr.T
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)
    top_local = np.argpartition(-probs, k - 1, axis=-1)[:, :k]
    vals = np.take_along_axis(probs, top_local, axis=-1)
    order = np.argsort(-vals, axis=-1)
    top_local = np.take_along_axis(top_local, order, axis=-1)
    vals = np.take_along_axis(vals, order, axis=-1)
    gates = (vals / (vals.sum(axis=-1, keepdims=True) + 1e-12)).astype(np.float32)
    idx = keep_idx[top_local] if keep_idx is not None else top_local
    return idx.astype(np.int32), gates


def eval_moe_and_saliency(
    x: np.ndarray,
    idx: np.ndarray,
    gates: np.ndarray,
    wg: np.ndarray,
    wu: np.ndarray,
    wd: np.ndarray,
    collect_saliency: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray] | None]:
    """Compute routed SwiGLU MoE output; optionally accumulate REAP saliency."""
    n, H = x.shape
    n_exp = wg.shape[0]
    y = np.zeros((n, H), dtype=np.float32)
    reap_sum = np.zeros(n_exp, dtype=np.float64) if collect_saliency else None
    gate_mass = np.zeros(n_exp, dtype=np.float64) if collect_saliency else None
    counts = np.zeros(n_exp, dtype=np.int64) if collect_saliency else None

    for e in np.unique(idx):
        pos, slot = np.where(idx == e)
        we = gates[pos, slot]
        xe = x[pos]
        g = xe @ wg[e].T
        u = xe @ wu[e].T
        h = (g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))) * u
        eo = h @ wd[e].T
        y[pos] += eo * we[:, None]
        if collect_saliency:
            norms = np.linalg.norm(eo, axis=-1)
            reap_sum[e] += float(np.sum(we * norms))
            gate_mass[e] += float(np.sum(we))
            counts[e] += len(pos)

    if not collect_saliency:
        return y, None
    reap_mean = np.where(counts > 0, reap_sum / np.maximum(counts, 1), 0.0)
    return y, {
        "reap_sum": reap_sum / max(n, 1),
        "reap_mean": reap_mean,
        "gate_mass": gate_mass / max(n, 1),
        "counts": counts,
    }


def cosine_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    c = np.sum(a * b, axis=-1) / (na * nb + 1e-12)
    return {
        "median_cosine": round(float(np.median(c)), 6),
        "mean_cosine": round(float(np.mean(c)), 6),
        "p10_cosine": round(float(np.percentile(c, 10)), 6),
        "min_cosine": round(float(np.min(c)), 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--snap", type=Path, default=DEFAULT_SNAP)
    ap.add_argument("--qwen38", type=Path, default=DEFAULT_QWEN38)
    ap.add_argument("--llama-dir", type=Path, default=DEFAULT_LLAMA_DIR)
    ap.add_argument("--m-values", default="128,104,96")
    ap.add_argument("--dump-root", type=Path, default=ROOT / "benchmarks" / "results" / "_reap_dump_tmp")
    ap.add_argument("--reuse-dumps", action="store_true", help="Reuse existing calib/val dumps if present")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    m_values = [int(x) for x in args.m_values.split(",")]
    calib_dir = args.dump_root / "calib"
    val_ent_dir = args.dump_root / "val_ent"
    val_gen_dir = args.dump_root / "val_gen"

    t_start = time.perf_counter()
    if not (args.reuse_dumps and (calib_dir / "layer-000.bin").exists()):
        collect_dump(args.qwen38, args.snap, CALIB_ENTERPRISE_CODING + CALIB_GENERAL_PROSE, calib_dir)
    if not (args.reuse_dumps and (val_ent_dir / "layer-000.bin").exists()):
        collect_dump(args.qwen38, args.snap, VAL_ENTERPRISE_CODING, val_ent_dir)
    if not (args.reuse_dumps and (val_gen_dir / "layer-000.bin").exists()):
        collect_dump(args.qwen38, args.snap, VAL_GENERAL_PROSE, val_gen_dir)

    r = Reader(args.gguf)
    meta, tensors = r.read()
    by_name = {t["name"]: t for t in tensors}
    n_layers = 40
    n_exp = int(meta.get("qwen4exp.expert_count", 256))
    full_attn_interval = int(meta.get("qwen4exp.full_attention_interval", 4))
    dq = GgmlDequant(args.llama_dir)

    # Note: Qwen4 GGUF dims are [ne0, ne1, ne2] = [in_dim, out_dim, n_exp]
    def load_3d(name: str, f_handle) -> np.ndarray:
        t = by_name[name]
        ne0, ne1, ne2 = [int(d) for d in t["dims"]]
        nb = dq.byte_size(t["type"], ne0 * ne1 * ne2)
        f_handle.seek(r.data_offset + t["offset"])
        raw = f_handle.read(nb)
        return dq.dequant(raw, t["type"], (ne2, ne1, ne0))

    def load_2d(name: str, f_handle) -> np.ndarray:
        t = by_name[name]
        ne0, ne1 = [int(d) for d in t["dims"]]
        nb = dq.byte_size(t["type"], ne0 * ne1)
        f_handle.seek(r.data_offset + t["offset"])
        raw = f_handle.read(nb)
        return dq.dequant(raw, t["type"], (ne1, ne0))

    def load_1d(name: str, f_handle) -> np.ndarray:
        t = by_name[name]
        ne0 = int(t["dims"][0])
        nb = dq.byte_size(t["type"], ne0)
        f_handle.seek(r.data_offset + t["offset"])
        raw = f_handle.read(nb)
        return dq.dequant(raw, t["type"], (ne0,))

    layer_reports: list[dict[str, Any]] = []
    n_cal_tok = 0
    n_val_tok = 0

    with args.gguf.open("rb") as f:
        for l in range(n_layers):
            tl0 = time.perf_counter()
            idx_c, gates_c, x_c = read_dump_layer(calib_dir / f"layer-{l:03d}.bin")
            idx_ve, gates_ve, x_ve = read_dump_layer(val_ent_dir / f"layer-{l:03d}.bin")
            idx_vg, gates_vg, x_vg = read_dump_layer(val_gen_dir / f"layer-{l:03d}.bin")
            n_cal_tok = len(x_c)
            n_val_tok = len(x_ve) + len(x_vg)
            x_v = np.concatenate([x_ve, x_vg], axis=0)
            idx_v = np.concatenate([idx_ve, idx_vg], axis=0)
            gates_v = np.concatenate([gates_ve, gates_vg], axis=0)

            wr = load_2d(f"blk.{l}.ffn_gate_inp.weight", f)
            wg = load_3d(f"blk.{l}.ffn_gate_exps.weight", f)
            wu = load_3d(f"blk.{l}.ffn_up_exps.weight", f)
            wd = load_3d(f"blk.{l}.ffn_down_exps.weight", f)

            # Shared expert for total-MoE cosine check
            sh_g = load_2d(f"blk.{l}.ffn_gate_shexp.weight", f)
            sh_u = load_2d(f"blk.{l}.ffn_up_shexp.weight", f)
            sh_d = load_2d(f"blk.{l}.ffn_down_shexp.weight", f)
            sh_gate = load_1d(f"blk.{l}.ffn_gate_inp_shexp.weight", f)
            sg = x_v @ sh_g.T
            su = x_v @ sh_u.T
            sh_h = (sg / (1.0 + np.exp(-np.clip(sg, -40.0, 40.0)))) * su
            sh_sig = 1.0 / (1.0 + np.exp(-np.clip(x_v @ sh_gate, -40.0, 40.0)))
            y_sh_v = (sh_h @ sh_d.T) * sh_sig[:, None]

            _, sal = eval_moe_and_saliency(x_c, idx_c, gates_c, wg, wu, wd, collect_saliency=True)
            y_ref_v, _ = eval_moe_and_saliency(x_v, idx_v, gates_v, wg, wu, wd, collect_saliency=False)
            y_tot_ref_v = y_ref_v + y_sh_v

            # Primary REAP saliency: router-weighted activation norm S_{l,j}
            scores = sal["reap_sum"]
            rank_order = np.argsort(-scores, kind="stable").tolist()

            # Held-out gate-mass distribution per expert
            val_mass = np.bincount(idx_v.ravel(), weights=gates_v.ravel(), minlength=n_exp) / max(len(x_v), 1)
            val_mass_tot = float(val_mass.sum())

            m_curves: dict[str, Any] = {}
            n_ent = len(x_ve)
            for M in m_values:
                keep = np.array(rank_order[:M], dtype=np.int32)
                idx_m, gates_m = route_topk(x_v, wr, 8, keep)
                y_m, _ = eval_moe_and_saliency(x_v, idx_m, gates_m, wg, wu, wd, collect_saliency=False)

                routed_all = cosine_stats(y_ref_v, y_m)
                routed_ent = cosine_stats(y_ref_v[:n_ent], y_m[:n_ent])
                routed_gen = cosine_stats(y_ref_v[n_ent:], y_m[n_ent:])
                tot_all = cosine_stats(y_tot_ref_v, y_m + y_sh_v)
                gm_ret = float(val_mass[keep].sum() / (val_mass_tot + 1e-12))

                m_curves[str(M)] = {
                    "keep_m": M,
                    "median_cosine": routed_all["median_cosine"],
                    "mean_cosine": routed_all["mean_cosine"],
                    "p10_cosine": routed_all["p10_cosine"],
                    "min_cosine": routed_all["min_cosine"],
                    "cosine_enterprise": routed_ent["median_cosine"],
                    "cosine_general": routed_gen["median_cosine"],
                    "total_moe_median_cosine": tot_all["median_cosine"],
                    "total_moe_mean_cosine": tot_all["mean_cosine"],
                    "gate_mass_retention": round(gm_ret, 6),
                }

            ltype = "QSA" if ((l + 1) % full_attn_interval == 0) else "GDN"
            layer_reports.append({
                "layer": l,
                "type": ltype,
                "active_experts_calib": int((sal["counts"] > 0).sum()),
                "saliency_scores": [round(float(v), 6) for v in scores],
                "reap_mean_scores": [round(float(v), 6) for v in sal["reap_mean"]],
                "gate_mass_calib": [round(float(v), 6) for v in sal["gate_mass"]],
                "rank_order": rank_order,
                "m_curves": m_curves,
            })
            c128 = m_curves["128"]["median_cosine"]
            c104 = m_curves["104"]["median_cosine"]
            c96 = m_curves["96"]["median_cosine"]
            t104 = m_curves["104"]["total_moe_median_cosine"]
            t96 = m_curves["96"]["total_moe_median_cosine"]
            print(
                f"L{l:02d} ({ltype}) dt={time.perf_counter()-tl0:.2f}s | "
                f"routed cos M128={c128:.4f} M104={c104:.4f} M96={c96:.4f} | "
                f"tot cos M104={t104:.4f} M96={t96:.4f} | "
                f"gmass96={m_curves['96']['gate_mass_retention']:.4f}",
                flush=True,
            )

    summary = {}
    collapse_layers = {}
    for M in m_values:
        ms = str(M)
        meds = [(r_["layer"], r_["m_curves"][ms]["median_cosine"]) for r_ in layer_reports]
        tots = [(r_["layer"], r_["m_curves"][ms]["total_moe_median_cosine"]) for r_ in layer_reports]
        gms = [r_["m_curves"][ms]["gate_mass_retention"] for r_ in layer_reports]
        worst_l, worst_c = min(meds, key=lambda t: t[1])
        worst_tl, worst_tc = min(tots, key=lambda t: t[1])
        below_095 = [l for l, c in meds if c < 0.95]
        mid_late_below_095 = [l for l, c in meds if l >= 10 and c < 0.95]
        summary[ms] = {
            "min_layer_median_cosine": round(worst_c, 6),
            "worst_layer": worst_l,
            "mean_layer_median_cosine": round(float(np.mean([c for _, c in meds])), 6),
            "min_layer_total_moe_cosine": round(worst_tc, 6),
            "worst_total_moe_layer": worst_tl,
            "mean_gate_mass_retention": round(float(np.mean(gms)), 6),
            "min_gate_mass_retention": round(float(min(gms)), 6),
            "layers_below_095": below_095,
            "mid_late_layers_below_095": mid_late_below_095,
            "pass_095_all": len(below_095) == 0,
            "pass_095_mid_late": len(mid_late_below_095) == 0,
        }
        if mid_late_below_095:
            collapse_layers[ms] = mid_late_below_095

    out_doc = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "real Qwen4-35B-A3B-UD-IQ2_XXS GGUF + Colibri qwen38 Q38_ACT_DUMP hidden states",
        "model": str(args.gguf),
        "n_trunk_layers": n_layers,
        "n_experts": n_exp,
        "saliency_formula": "S_{l,j} = (1/N_cal) * sum_{t: j in top8(t)} g_{l,j}(x_t) * ||E_{l,j}(x_t)||_2",
        "calibration_prompts": len(CALIB_ENTERPRISE_CODING) + len(CALIB_GENERAL_PROSE),
        "validation_prompts": len(VAL_ENTERPRISE_CODING) + len(VAL_GENERAL_PROSE),
        "calibration_tokens": n_cal_tok,
        "validation_tokens": n_val_tok,
        "m_values": m_values,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "summary": summary,
        "replan_collapse_triggered": bool(collapse_layers),
        "collapse_mid_late_layers": collapse_layers,
        "layers": layer_reports,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out} in {out_doc['elapsed_sec']}s")
    print("SUMMARY:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
