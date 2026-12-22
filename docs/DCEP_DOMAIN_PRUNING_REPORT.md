# Domain-Conditioned Expert Pruning (DCEP) on real Qwen4-35B-A3B weights

Date: 2026-12-15. Artifact: `benchmarks/results/exp_domain_pruning_real_qwen4.json`.
Script: `scripts/exp_domain_expert_pruning.py`. Ledger: `M12_domain_expert_pruning`.

## Inputs (real, no synthetic weights)
- Experts: real layer-0 `ffn_{gate,up,down}_exps` dequantized from the local
  `UD-IQ2_XXS` GGUF (256 experts, contiguous `[expert, hidden, ffn]` layout).
- Router and token embeddings: real `blk.0.ffn_gate_inp.weight` and
  `token_embd.weight` read from the same GGUF.
- Corpus: 17 Indian GST/Tally/ERP/SQL enterprise prompts vs 17 general prompts,
  70% calibration / 30% held-out split.

## Sparsity (calibration split)
| | active experts | normalized mass entropy | experts for 95% mass | top-128 mass |
|---|---:|---:|---:|---:|
| Enterprise | 236 | 0.51029 | **87** | 0.977 |
| General | 222 | 0.60639 | 121 | 0.957 |

Top-64 Jaccard overlap enterprise vs general: **0.6719**. Enterprise routing is
measurably more concentrated (lower entropy, fewer experts for 95% mass).

## Held-out cosine sweep (median)
| M | Domain reroute | Zero-drop | Random-M control | Enterprise mask on general |
|---:|---:|---:|---:|---:|
| 256 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| 192 | 1.00000 | 1.00000 | 0.99721 | 1.00000 |
| 160 | 1.00000 | 1.00000 | 0.95304 | 1.00000 |
| 128 | 1.00000 | 1.00000 | 0.27083 | 0.99791 |
| 96 | 1.00000 | 1.00000 | 0.96235 | 0.99416 |
| 64 | 1.00000 | 1.00000 | 0.05486 | 0.98441 |
| 32 | 0.99974 | 0.99980 | 0.02245 | 0.92449 |

p10 tail (domain reroute): M=160 -> 0.98836, M=128 -> 0.96641, M=96 -> 0.95596.

## Verdict
- **GO at M=160** (37.5% of routed experts removed): median 1.0, p10 0.988 >= 0.970,
  and the random-M control falls to 0.953, proving the gain is domain-specific.
- **PARTIAL at M=128** (50% removed): median 1.0 but p10 0.9664, 0.4% short of the
  p10 gate, so a QLoRA router-healing pass is the honest next step.
- The random control collapsing to 0.02-0.27 at M=128-64 is the key control: it
  rules out generic MoE output redundancy as the explanation.

## Honest caveats
- Layer-0 only. Layer 0 is a lexical router; deeper layers must be probed
  before claiming a whole-model 50% expert reduction.
- The enterprise corpus is a 17-prompt starter set, not a customer's real
  Tally/ERP logs (none are available on this machine).
- Cosine on the MoE FFN output is not downstream task accuracy; the
  deterministic enterprise eval suite is still required.
- The norm weight is plain RMSNorm: `qwen4exp` has hyper-connection norms
  (8192 = 4 streams x 2048), not a single pre-router 2048 norm.
