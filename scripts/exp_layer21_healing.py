"""Bounded layer-21 healing on REAP128: router LoRA r=8 + per-expert scales.

Reference = full 256-expert top-8 MoE output on held-out tokens.
Pruned   = REAP128 mask, rerouted top-8, with per-expert output scales.
Healed   = same, plus a rank-8 LoRA on the router and optimized scales.

All expert weights and the router are REAL (local GGUF). Hidden states are
token embeddings through RMSNorm (documented proxy; no activation capture is
available offline). Expert outputs are cached once, so optimization is cheap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import exp_domain_expert_pruning as X  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "layer21_healing.json"
GGUF = ROOT / "tools" / "models" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
SAL = ROOT / "benchmarks" / "results" / "reap_40layer_saliency.json"
LAYER = 21
K = 8
N_CAL = 32
N_TEST = 16
STEPS = 150
LR = 5e-3
RANK = 8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, default=128)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    base = ROOT / "benchmarks" / "results" / "experts_layer21"
    npy = {k: Path(str(base) + f"_{k}.npy") for k in ("gate", "up", "down")}
    if not all(p.exists() for p in npy.values()):
        raise SystemExit("run scripts/convert_experts_npy.py on layer 21 first")
    wg = np.load(npy["gate"], mmap_mode="r")
    wu = np.load(npy["up"], mmap_mode="r")
    wd = np.load(npy["down"], mmap_mode="r")
    n_exp = wg.shape[0]

    rank = json.loads(SAL.read_text(encoding="utf-8"))
    l21 = next(x for x in rank["layers"] if x["layer"] == LAYER)
    keep_ids = np.array(l21["rank_order"][: a.keep], dtype=np.int64)
    mask = np.zeros(n_exp, dtype=bool)
    mask[keep_ids] = True

    # Real router + real token embeddings -> RMSNorm proxy hidden states.
    ent = X.ENTERPRISE_PROMPTS
    gen = X.GENERAL_PROMPTS
    wr_np, acts = X.load_real_router_acts(GGUF, LAYER, {"ent": ent, "gen": gen})
    x_all = np.vstack([acts["ent"], acts["gen"]]).astype(np.float32)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(x_all))
    x_cal = torch.from_numpy(x_all[order[:N_CAL]])
    x_test = torch.from_numpy(x_all[order[N_CAL:N_CAL + N_TEST]])
    # load_real_router_acts returns [experts, hidden]; the forward is x @ W.
    W = torch.from_numpy(np.ascontiguousarray(wr_np.T))   # [hidden, experts]

    def expert_outputs(x: torch.Tensor) -> torch.Tensor:
        """[T, experts, hidden] cached real MoE expert outputs."""
        T = x.shape[0]
        out = torch.empty((T, n_exp, x.shape[1]), dtype=torch.float32)
        for e in range(n_exp):
            gw = torch.from_numpy(np.array(wg[e], dtype=np.float32))
            uw = torch.from_numpy(np.array(wu[e], dtype=np.float32))
            dw = torch.from_numpy(np.array(wd[e], dtype=np.float32))
            g = x @ gw
            u = x @ uw
            out[:, e] = ((g / (1 + torch.exp(-g))) * u) @ dw
        return out

    print("caching expert outputs...", flush=True)
    H_cal = expert_outputs(x_cal)
    H_test = expert_outputs(x_test)

    mask_t = torch.from_numpy(mask)

    def moe(x, H, Wt, scales=None, lora=None, use_mask=True):
        logits = x @ Wt
        if lora is not None:
            A, B = lora
            logits = logits + (x @ A) @ B
        if use_mask:
            logits = logits.masked_fill(~mask_t.unsqueeze(0), float("-inf"))
        vals, idx = torch.topk(logits, k=K, dim=-1)
        w = F.softmax(vals, dim=-1)
        if scales is not None:
            w = w * scales[idx]
        rows = torch.gather(H, 1, idx.unsqueeze(-1).expand(-1, -1, H.shape[-1]))
        return (rows * w.unsqueeze(-1)).sum(dim=1)

    with torch.no_grad():
        y_ref = moe(x_test, H_test, W, use_mask=False)   # full top-8 reference
        y_pruned = moe(x_test, H_test, W)                # masked, no healing

        def cos(a, b):
            c = F.cosine_similarity(a, b, dim=-1).numpy()
            return {"median": round(float(np.median(c)), 5), "min": round(float(np.min(c)), 5),
                    "p10": round(float(np.percentile(c, 10)), 5)}

        before = cos(y_ref, y_pruned)
        print("before:", before, flush=True)

        # --- heal: router LoRA r=8 + per-expert scales on CALIBRATION ---
        A = torch.zeros((W.shape[0], RANK), requires_grad=True)
        B = torch.zeros((RANK, W.shape[1]), requires_grad=True)
        scales = torch.ones(n_exp, requires_grad=True)
        opt = torch.optim.Adam([A, B, scales], lr=LR)
        target = moe(x_cal, H_cal, W, use_mask=False)
        losses = []
        with torch.enable_grad():
            for step in range(STEPS):
                opt.zero_grad()
                y = moe(x_cal, H_cal, W, scales=scales, lora=(A, B))
                loss = F.mse_loss(y, target)
                loss.backward()
                opt.step()
                losses.append(float(loss))
        print(f"loss {losses[0]:.5f} -> {losses[-1]:.5f}", flush=True)

        y_healed = moe(x_test, H_test, W, scales=scales.detach(), lora=(A.detach(), B.detach()))
        after = cos(y_ref, y_healed)
        print("after: ", after, flush=True)

    report = {
        "layer": LAYER, "keep_m": a.keep, "n_experts": n_exp, "top_k": K,
        "calibration_tokens": N_CAL, "heldout_tokens": N_TEST, "steps": STEPS,
        "rank": RANK, "lr": LR,
        "before": before, "after": after,
        "gate": 0.985,
        "lifted_past_gate": bool(after["median"] >= 0.985),
        "loss_start": round(losses[0], 6), "loss_end": round(losses[-1], 6),
        "source": "REAL layer-21 experts/router from local GGUF; RMSNorm(embedding) hidden-state proxy",
        "note": "min-layer cosine here is token-level output cosine on held-out prompts",
    }
    Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("before", "after", "lifted_past_gate")}, indent=2))
    print("Saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
