#!/usr/bin/env python3
"""
Experiment M12: Domain-Conditioned Expert Pruning (DCEP) on real Qwen4-35B-A3B weights.

Measures expert sparsity / routing concentration for a narrow Indian-enterprise
domain (GST/Tally/ERP/SQL) vs. general prompts, and held-out SwiGLU cosine under:
  - Domain Masked Top-8 Reroute (primary)
  - Domain Zero-Drop ablation
  - Random-M control
  - Cross-domain control (enterprise mask on general prompts)

Uses REAL experts_layer0.npz + real GGUF router/embeddings. No synthetic weights.
CPU torch is sufficient (streams one expert at a time, <100 MiB VRAM equivalent).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from gguf import GGUFReader
    from gguf.quants import dequantize as gguf_dequantize
except ImportError:
    GGUFReader, gguf_dequantize = None, None

ROOT = Path(__file__).resolve().parents[1]

ENTERPRISE_PROMPTS = [
    "Reconcile GSTR-2B JSON invoice INV-2026-8841 from supplier GSTIN 27AABCU9603R1ZM taxable value INR 148500.00 CGST 9% 13365.00 SGST 9% 13365.00 against Tally voucher PUR/26-27/4412.",
    "SELECT vendor_gstin, hsn_code, SUM(taxable_amt) AS base_val, SUM(igst_amt) AS igst FROM erp_purchase_register WHERE fy = '2026-27' AND itc_eligible = 1 GROUP BY vendor_gstin, hsn_code HAVING SUM(igst_amt) > 50000;",
    "Audit rule check: HSN 84713010 laptops carry 18% GST. Vendor billed 12% IGST on PO-7731. Flag discrepancy code ITC_RATE_MISMATCH and hold payment voucher in SAP/Tally.",
    "Generate Tally XML import payload for Credit Note CN/0921 reversing INR 24000 taxable base and INR 4320 IGST under Section 34 of CGST Act for defective consignment.",
    "Validate e-Way Bill part-B transporter ID 29AAACB1234F1Z5 for inter-state dispatch Raipur to Mumbai value INR 492000. Verify IRN hash and QR code signature compliance.",
    "Compute TDS deduction under Section 194J at 10% on professional IT consulting invoice INR 320000 excluding 18% GST; ensure TDS is calculated on base amount only, not GST component.",
    "Reconcile bank statement NEFT UTR HDFC26341900211 INR 175230.00 against open AR ledger invoices AR-1044 and AR-1049 with 2% TDS receivable adjustment.",
    "Flag duplicate vendor billing: Invoice #4021 dated 2026-11-14 and Invoice #4021-A dated 2026-11-15 share identical GSTIN, HSN 998314, and exact net payable INR 88500.00.",
    "Draft automated ERP reconciliation SQL joining gstr2b_staging and tally_vouchers on normalized invoice_no, tolerance +/- INR 1.00 for rounding differences.",
    "Verify RCM reverse charge mechanism applicability for GTA freight invoice INR 45000 at 5% without ITC under Notification 13/2017 Central Tax Rate.",
    "Audit DPDP Act 2023 compliance: mask customer Aadhaar, PAN, and personal phone fields before exporting support ticket CSV to internal analytics warehouse.",
    "Calculate quarterly working capital aging buckets (0-30, 31-60, 61-90, >90 days) for MSME Section 43B(h) 45-day payment compliance report.",
    "Reconcile GSTR-2B entry GSTIN 22AAACG4112B1Z9 invoice INV-9910 taxable INR 210000 IGST 18% 37800 against Tally ledger PUR/26-27/5109; identify missing e-Invoice IRN.",
    "SELECT ledger_name, voucher_no, amount, tds_section FROM tally_daybook WHERE voucher_type = 'Payment' AND amount >= 30000 AND tds_deducted = 0 ORDER BY voucher_date DESC;",
    "Check Section 43B(h) disallowance risk for Udyam-registered micro enterprise vendor invoice dated 2026-10-01 unpaid as of 2026-12-10; compute overdue days and interest.",
    "Parse OCR line items from scanned Indian B2B tax invoice: Item Steel Rods HSN 7214 Qty 12 MT Rate 58000 Taxable 696000 CGST 9% 62640 SGST 9% 62640 Grand Total 821280.",
    "Generate deterministic JSON exception report for GSTR-3B vs GSTR-1 outward liability mismatch exceeding INR 5000 across Maharashtra and Chhattisgarh branches.",
]

GENERAL_PROMPTS = [
    "Explain how neutron stars form during core-collapse supernovae and why electron degeneracy pressure fails above the Chandrasekhar limit.",
    "Write a lyrical short story set in a rain-soaked 1920s jazz club in New Orleans where an old trumpeter discovers a forgotten melody.",
    "Compare the architectural philosophy of Gothic cathedrals in northern France with Renaissance basilicas in Florence.",
    "Explain the biochemical steps of the Calvin cycle in C3 plants and how photorespiration reduces efficiency under high temperatures.",
    "Summarize the causes and diplomatic aftermath of the Treaty of Westphalia in 1648 on European state sovereignty.",
    "Describe a traditional Neapolitan pizza dough fermentation schedule using 65% hydration, type 00 flour, and 48-hour cold proofing.",
    "Analyze the recurring motif of sleep and guilt across Shakespeare's Macbeth, focusing on Act II Scene 2.",
    "Explain how echolocation works in odontocetes such as bottlenose dolphins, including the role of the melon and acoustic fat.",
    "Outline the history of chess opening theory from the Romantic era's King's Gambit to hypermodern defenses like the Nimzo-Indian.",
    "Describe the geological formation of the Himalayas through the continental collision of the Indian and Eurasian tectonic plates.",
    "Discuss the differences between Impressionist brushwork in Claude Monet's water lilies and Post-Impressionist color theory in Georges Seurat.",
    "Explain how oceanic thermohaline circulation redistributes heat from equatorial waters toward the North Atlantic.",
    "Explain how CRISPR-Cas9 ribonucleoprotein complexes locate target DNA sequences via PAM recognition and guide RNA hybridization.",
    "Write a vivid paragraph describing a lone hiker reaching a misty alpine ridge in Patagonia at dawn.",
    "Compare Stoic ethics in Marcus Aurelius's Meditations with Epicurean notions of ataraxia and modest pleasure.",
    "Describe how polyphonic counterpoint evolved from medieval organum to Johann Sebastian Bach's Well-Tempered Clavier.",
    "Explain why Venus experiences a runaway greenhouse effect while Mars lost most of its primordial atmosphere.",
]


def load_prompts(path: Optional[str], fallback: List[str]) -> List[str]:
    if not path:
        return fallback
    lines = [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lines:
        raise ValueError(f"empty prompt file {path}")
    return lines


def load_experts(npz_path: Path):
    """Memory-map contiguous [expert, ...] .npy files (zero RAM, fast per-expert reads).

    Falls back to the compressed npz only if the repacked files are absent.
    Returns a dict with experts-first arrays.
    """
    base = npz_path.with_suffix("")
    npy = {k: base.parent / f"{base.name}_{k}.npy" for k in ("gate", "up", "down")}
    if not all(p.exists() for p in npy.values()):
        raise SystemExit("missing contiguous .npy experts; run scripts/convert_experts_npy.py first")
    wg = np.load(npy["gate"], mmap_mode="r")
    wu = np.load(npy["up"], mmap_mode="r")
    wd = np.load(npy["down"], mmap_mode="r")
    for n, a in (("gate", wg), ("up", wu), ("down", wd)):
        if a.ndim != 3:
            raise ValueError(f"invalid expert tensor {n}: {a.shape}")
    return wg, wu, wd


def _get_tensor(reader, names):
    by = {t.name: t for t in reader.tensors}
    for n in names:
        if n in by:
            return by[n]
    raise KeyError(f"none of {names} found; sample blk.0 keys: {[k for k in by if 'blk.0.' in k][:8]}")


def _deq(t, rows=None):
    raw = t.data
    if rows is not None and raw.ndim == 2:
        raw = raw[rows]
    return np.asarray(gguf_dequantize(raw, t.tensor_type), dtype=np.float32)


class Tokenizer:
    def __init__(self, reader):
        f = reader.fields.get("tokenizer.ggml.tokens")
        if f is None:
            raise KeyError("no tokenizer.ggml.tokens")
        self.vocab = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
        self.t2i = {t: i for i, t in enumerate(self.vocab)}
        self.sp = "Ġ" if "Ġthe" in self.t2i else ("▁" if "▁the" in self.t2i else " ")
        self.mx = min(max((len(t) for t in self.vocab if len(t) <= 32), default=1), 24)

    def encode(self, text):
        s = text.replace(" ", self.sp)
        out, i, n = [], 0, len(s)
        while i < n:
            hit = None
            for L in range(min(self.mx, n - i), 0, -1):
                tid = self.t2i.get(s[i:i+L])
                if tid is not None:
                    hit = (tid, L)
                    break
            if hit:
                out.append(hit[0]); i += hit[1]
            else:
                for bv in s[i].encode("utf-8"):
                    k = f"<0x{bv:02X}>"
                    if k in self.t2i:
                        out.append(self.t2i[k])
                i += 1
        return out


def load_real_router_acts(gguf_path: Path, layer: int, sets: Dict[str, List[str]]):
    if GGUFReader is None:
        raise RuntimeError("pip install gguf")
    r = GGUFReader(str(gguf_path), mode="r")
    rt = _get_tensor(r, [f"blk.{layer}.ffn_gate_inp.weight"])
    wr = _deq(rt)
    # qwen4exp has hyper-connection norms (hc_*_norm, 8192 = 4 streams x 2048),
    # not a single 2048 pre-router norm. Router top-k selection is invariant to
    # a positive uniform scale, so plain RMSNorm (unit weights) is used and
    # documented rather than guessing a stream average.
    try:
        nt = _get_tensor(r, [f"blk.{layer}.ffn_norm.weight", f"blk.{layer}.attn_norm.weight"]).reshape(-1)
    except KeyError:
        nt = None
    et = _get_tensor(r, ["token_embd.weight"])
    tok = Tokenizer(r)
    enc = {k: [t for p in v for t in tok.encode(p)] for k, v in sets.items()}
    ids = np.array(sorted({i for v in enc.values() for i in v}), dtype=np.int64)
    er = _deq(et, ids)
    if er.shape[0] != len(ids):
        er = er[ids]
    d = er.shape[1]
    if wr.shape[1] != d and wr.shape[0] == d:
        wr = wr.T.copy()
    if nt is not None and nt.shape[0] != d:
        nt = None
    if nt is None:
        nt = np.ones(d, dtype=np.float32)
    lmap = {int(t): j for j, t in enumerate(ids)}

    def rms(x):
        return (x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6)) * nt[None, :]

    acts = {k: rms(er[[lmap[i] for i in v]]).astype(np.float32) for k, v in enc.items()}
    return wr.astype(np.float32), acts


def route(x, wr, k=8, mask=None):
    logits = x @ wr.T
    if mask is not None:
        logits = logits[:, mask]
        idx_local = torch.topk(torch.from_numpy(logits), k, dim=-1).indices.numpy()
        vals = np.take_along_axis(logits, idx_local, axis=-1)
        idx = np.where(mask)[0][idx_local]
    else:
        idx = np.argsort(-logits, axis=-1)[:, :k]
        vals = np.take_along_axis(logits, idx, axis=-1)
    e = np.exp(vals - vals.max(axis=-1, keepdims=True))
    w = e / e.sum(axis=-1, keepdims=True)
    return idx, w.astype(np.float32)


def sparsity(idx, w, n):
    cnt = np.bincount(idx.ravel(), minlength=n).astype(float)
    mass = np.bincount(idx.ravel(), weights=w.ravel(), minlength=n)
    p = mass / (mass.sum() + 1e-12)
    nz = p[p > 0]
    ent = float(-(nz*np.log2(nz)).sum()/math.log2(n))
    sp = np.sort(p)[::-1]
    cum = np.cumsum(sp)
    return {
        "dead_experts": int((cnt == 0).sum()),
        "active_experts": int((cnt > 0).sum()),
        "normalized_mass_entropy": round(ent, 5),
        "experts_for_90pct_mass": int(np.searchsorted(cum, .9)+1),
        "experts_for_95pct_mass": int(np.searchsorted(cum, .95)+1),
        "top128_mass_share": round(float(cum[min(127, n-1)]), 5),
        "rank_order": np.argsort(mass)[::-1].tolist(),
    }


def swiglu(x, idx, w, wg, wu, wd, zero_drop=None):
    n, _ = x.shape
    W = w.copy()
    if zero_drop is not None:
        keep = zero_drop[idx]
        W = W*keep
        den = W.sum(axis=-1, keepdims=True)
        W = np.where(den > 1e-8, W/np.maximum(den,1e-8), 0).astype(np.float32)
    y = np.zeros((n, x.shape[1]), dtype=np.float32)
    for e in np.unique(idx):
        pos, slot = np.where(idx == e)
        we = W[pos, slot]
        good = we > 0
        pos, we = pos[good], we[good]
        if not len(pos):
            continue
        xe = x[pos]
        # contiguous layout [expert, hidden, ffn] -> one sequential slice read
        g = xe @ wg[e]; u = xe @ wu[e]
        h = (g/(1+np.exp(-g)))*u
        y[pos] += (h @ wd[e]) * we[:, None]
    return y


def cos(a, b):
    c = (a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)+1e-8)
    return {"median": round(float(np.median(c)),5), "p10": round(float(np.percentile(c,10)),5),
            "pass_0985": bool(np.median(c) >= .985)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts-npz", type=Path, default=ROOT/"benchmarks/results/experts_layer0.npz")
    ap.add_argument("--gguf", type=Path, default=ROOT/"tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--domain-file"); ap.add_argument("--general-file")
    ap.add_argument("--keep-budgets", default="256,192,160,128,96,64,48,32")
    ap.add_argument("--out-json", type=Path, default=ROOT/"benchmarks/results/exp_domain_pruning_real_qwen4.json")
    ap.add_argument("--update-ledger", action="store_true")
    a = ap.parse_args()
    t0 = time.perf_counter()
    wg, wu, wd = load_experts(a.experts_npz)
    n = wg.shape[0]  # contiguous [expert, hidden, ffn] layout
    budgets = [int(x) for x in a.keep_budgets.split(",") if int(x) <= n]
    ent = load_prompts(a.domain_file, ENTERPRISE_PROMPTS)
    gen = load_prompts(a.general_file, GENERAL_PROMPTS)
    se, sg = max(1,int(.7*len(ent))), max(1,int(.7*len(gen)))
    sets = {"ent_calib": ent[:se], "ent_test": ent[se:], "gen_calib": gen[:sg], "gen_test": gen[sg:]}
    wr, acts = load_real_router_acts(a.gguf, a.layer, sets)

    ic, wc = route(acts["ent_calib"], wr, a.top_k)
    gc, gwc = route(acts["gen_calib"], wr, a.top_k)
    es, gs = sparsity(ic, wc, n), sparsity(gc, gwc, n)
    jac = len(set(es["rank_order"][:64]) & set(gs["rank_order"][:64]))/64
    print(f"Enterprise: active={es['active_experts']} entropy={es['normalized_mass_entropy']} "
          f"95%_experts={es['experts_for_95pct_mass']} top128={es['top128_mass_share']}")
    print(f"General:    active={gs['active_experts']} entropy={gs['normalized_mass_entropy']} "
          f"95%_experts={gs['experts_for_95pct_mass']} top128={gs['top128_mass_share']}")
    print(f"top64 Jaccard={jac:.4f}")

    it, wt = route(acts["ent_test"], wr, a.top_k)
    gt, gwt = route(acts["gen_test"], wr, a.top_k)
    yref_e = swiglu(acts["ent_test"], it, wt, wg, wu, wd)
    yref_g = swiglu(acts["gen_test"], gt, gwt, wg, wu, wd)
    rng = np.random.default_rng(42)
    rows = []
    best = None
    print(f"{'M':>4} {'DomReroute':>10} {'DomDrop':>10} {'RandCtrl':>10} {'GenXDom':>10} {'Gate':>5}")
    for m in budgets:
        dm = np.zeros(n, bool); dm[es["rank_order"][:m]] = True
        rm = np.zeros(n, bool); rm[rng.choice(n, m, replace=False)] = True
        ie, we = route(acts["ent_test"], wr, a.top_k, dm)
        ce = cos(yref_e, swiglu(acts["ent_test"], ie, we, wg, wu, wd))
        cd = cos(yref_e, swiglu(acts["ent_test"], it, wt, wg, wu, wd, dm))
        ir, wrand = route(acts["ent_test"], wr, a.top_k, rm)
        cr = cos(yref_e, swiglu(acts["ent_test"], ir, wrand, wg, wu, wd))
        ig, wg2 = route(acts["gen_test"], wr, a.top_k, dm)
        cg = cos(yref_g, swiglu(acts["gen_test"], ig, wg2, wg, wu, wd))
        if ce["pass_0985"] and m < n:
            best = m
        print(f"{m:>4} {ce['median']:>10.5f} {cd['median']:>10.5f} {cr['median']:>10.5f} {cg['median']:>10.5f} {'PASS' if ce['pass_0985'] else 'FAIL':>5}")
        rows.append({"keep_m": m, "domain_masked_reroute": ce, "domain_zero_drop": cd,
                     "random_control": cr, "general_cross_domain": cg})

    m128 = next((r for r in rows if r["keep_m"] == 128), None)
    if m128 and m128["domain_masked_reroute"]["median"] >= .985 and m128["domain_masked_reroute"]["p10"] >= .970:
        verdict = "GO_ZERO_SHOT_DOMAIN_PRUNING"
    elif best and best <= 192:
        verdict = f"PARTIAL_GO_MIN_M_{best}"
    else:
        verdict = "NO_GO_LAYER0_NEEDS_DEEP_LAYER_OR_HEALING"
    out = {"experiment": "M12_DCEP", "layer": a.layer, "n_experts": n, "verdict": verdict,
           "best_passing_m": best, "top64_jaccard": round(jac,5),
           "enterprise_sparsity": {k:v for k,v in es.items() if k!="rank_order"},
           "general_sparsity": {k:v for k,v in gs.items() if k!="rank_order"},
           "sweep": rows, "elapsed_sec": round(time.perf_counter()-t0,2),
           "source": "real Qwen4 GGUF router/embeddings + real experts_layer0.npz"}
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"VERDICT {verdict} -> {a.out_json}")
    if a.update_ledger:
        p = ROOT/"ASTRA_BUILD_LEDGER.json"
        d = json.loads(p.read_text()) if p.exists() else {}
        d["M12_domain_expert_pruning"] = {"status": verdict, "artifact": str(a.out_json),
            "best_passing_m": best, "top64_jaccard": round(jac,5)}
        p.write_text(json.dumps(d, indent=2))
        print("ledger updated")

if __name__ == "__main__":
    main()
