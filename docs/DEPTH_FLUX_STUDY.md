# Depth-Flux study: early exit and layer redundancy

Status: Wave 2 measurement. This note summarizes the mechanisms we can cite
for the Depth-Flux prototype, then records what was measured on the local
Qwen4-35B-A3B weights.

Everything below was checked against the arXiv abstract pages or the arXiv
API on 2026-12-21. Full paper texts were not fetched, so mechanism details
beyond the abstracts are marked unverified.

## LayerSkip (arXiv:2404.16710, ACL 2024)

LayerSkip trains for early exit instead of bolting an exit head onto a
finished model:

- Training applies layer dropout with a low rate on early layers and a
  higher rate on later layers, plus an early-exit loss in which every
  transformer layer shares the same exit.
- At inference the same model can exit at an earlier layer without any
  auxiliary module, because the shared exit was trained to be usable at
  every depth.
- Self-speculative decoding exits early to draft and verifies with the
  remaining layers, sharing compute and activations and using less memory
  than a separate draft model.
- The abstract reports up to 2.16x speedup on CNN/DM summarization, 1.82x
  on coding, and 2.0x on TOPv2 semantic parsing.

Unverified: exact dropout schedule values, the per-layer exit accuracy
curves, and the verification acceptance rates are only described at a high
level in the abstract.

## PoLar (arXiv:2606.06574, ICML 2026; extends arXiv:2507.07996)

PoLar treats pretrained layers as modules that can be composed per input:

- A "program-of-layers" is a sequence over the pretrained layers that may
  skip layers, repeat (loop) layers, or both; it is assembled training-free
  for each input.
- The authors report that for most inputs a substantially shorter program
  reaches the same or better accuracy, and that programs with fewer layers
  can correct predictions the standard forward pass gets wrong.
- A lightweight PoLar prediction network learns to emit these programs,
  rather than searching per input at inference time.
- Experiments are on mathematical reasoning benchmarks, with gains that
  persist out of distribution.

This matters here because it says the fixed-depth forward pass is only one
valid latent computation: skipping and looping are both admissible, so a
redundancy map should not assume that "skip" is the only compressible
operation.

Unverified: the program search space, the predictor architecture, and the
per-benchmark layer savings are in the full text, which was not fetched.

## Routing-aware early exit for MoE

For a mixture-of-experts model the depth decision interacts with routing,
and the fetched abstracts point in a few directions:

- Duo-LLM (arXiv:2410.10846) studies adaptive compute in MoE-style models
  and finds trained routers act differently from oracles and often make
  suboptimal depth choices; activating a large module in a single layer can
  beat using large modules at every layer.
- TrimMoE (arXiv:2608.00573) couples layer skipping and confidence-based
  early exit with substitute execution and expert placement for MoE
  serving; the abstract claims up to 62.8% lower latency while keeping
  quality loss within a 2% budget on a multi-server testbed.
- "The Diminishing Returns of Early-Exit Decoding in Modern LLMs"
  (arXiv:2603.23701) finds early-exit headroom shrinking in newer models
  and reports that dense transformers generally offer more early-exit
  potential than MoE and state-space models. This is a caution for our MoE:
  depth redundancy may be lower than dense-model studies suggest.
- "Sparse Layers are Critical to Scaling Looped Language Models"
  (arXiv:2605.09165) ties looping to routing: in looped MoE models
  different experts fire on each pass through shared layers, and loop
  boundaries are natural exit points.
- M2R2 (arXiv:2502.02040) uses residual "velocity", not just distance
  traveled, to decide when a token has converged; it reports MoE decode
  gains from integrating that with ahead-of-time expert loading.

Taken together: a routing-aware exit policy should read the router state
(which experts are selected, how peaked the distribution is) as a signal,
not just the hidden-state similarity of the residual stream. Our audit
measures only the residual-stream signal, so it is a lower bound on what a
routing-aware policy could exploit.

Unverified: exact router features, threshold calibration methods, and the
per-model speedups in these papers are beyond their abstracts.

## Block Influence (arXiv:2403.03853)

ShortGPT defines Block Influence (BI) to score how much a layer changes its
input, and prunes layers with low BI. In our audit:

```
BI(L) = 1 - mean_over_tokens cos(x_L, x_{L+1})
```

where `x_L` is the residual stream entering layer L. The residual output of
block L is the input of block L+1, so BI(L) and the consecutive-layer
cosine are two labels for the same measured pair.

## What was measured here

`benchmarks/layer_redundancy_audit.py` taps every layer input of the local
Qwen4-35B-A3B IQ2_XXS GGUF through the llama.cpp fork's
`llama_set_embeddings_layer_inp` / `llama_get_embeddings_layer_inp` API
(captured by `benchmarks/layer_capture.cpp`), for coding, chat, and
retrieval prompts. The per-layer BI and cosine values, and the ranked list
of the most compressible middle layers, are in
`benchmarks/results/w2_layer_redundancy.json`.

Caveats:

- Only prefill activations are measured (one decode per prompt, no sampling
  loop).
- The last layer has no BI entry: the post-stack residual is not exposed by
  the layer-input API.
- The audit measures residual-stream redundancy only. It does not measure
  router entropy or expert selection, which the MoE early-exit literature
  above says carries additional signal.

## Result (2026-12-21): audit complete, prototype not built

`benchmarks/results/w2_layer_redundancy.json` now holds the full audit: 40
layers, 12 prompts (4 coding, 4 chat, 4 retrieval, 21-59 tokens each),
captured on the local GGUF through `benchmarks/layer_capture.cpp` (the earlier
run failed because the helper ran against the stock release DLLs in
`tools/llama`; the fork build in `tools/llama_src/build/bin` exports the
layer-input API). Mean block influence (BI) per layer, 1-38 (layer 0 is 0.87,
which is the embedding-to-first-block step and is not a redundancy signal):

- 8 layers have mean BI < 0.02 (19, 27, 30-32, 34-35, 38), 13 have < 0.03,
  22 have < 0.05. The longest contiguous run below 0.03 is 3 layers (30-32).
- The low-BI layers are interleaved with high-BI ones (22: 0.14, 25: 0.17,
  26: 0.11, 33: 0.13, 36: 0.08). BI summed over layers 28-38 is 0.449, over
  30-38 it is 0.335, against 2.204 for the whole stack.
- The three prompt classes have near-identical profiles (pairwise correlation
  0.94-0.99). There is no coding-specific shallow exit.
- BI at the cheapest layers is stable across prompts: layer 27 runs 0.011-0.017
  and layer 19 runs 0.010-0.018 over the 12 prompts.

Decision: the Depth-Flux early-exit self-speculative prototype was not built.

1. An early exit at layer L skips every later layer, and the tail holds
   several high-influence layers (33, 36). The redundancy that exists is
   scattered, which fits layer skipping, a different lever with no quality
   number yet (the roofline notes record that a ~21% byte cut already failed
   PPL for requantisation; a skipped-layer cut of similar size is untested).
2. BI is residual-stream cosine. It does not give the draft acceptance rate,
   which decides self-speculation. Measuring it needs a head applied to
   intermediate states. This GGUF stores `output_hc_down.weight`,
   `output_hc_up.weight` and `output_hc_norm.weight` next to `output.weight`,
   a hyper-connection style output stage, so a plain final-norm plus lm_head
   logit lens on the 2048-wide taps would not be a valid measurement.
3. PolyStrata already ships a trained MTP draft block (engine log: MTP window
   8). An untrained exit drafter has to beat that, and on this host naive
   n-gram speculation was slower and MTP at raw 1M ran out of memory on the
   draft KV (CLAUDE.md closed levers).
4. The MoE studies cited above report less early-exit headroom for MoE than
   for dense models; nothing measured here contradicts that.

What would change the decision: an acceptance-rate measurement with engine
support for the output head, or a checkpoint trained for early exit
(LayerSkip style). The artifact carries the verdict under `verdict` and the
derived statistics under `analysis`.

Caveats: prefill activations only; the first prompt token is included in each
per-prompt mean; 12 short prompts, no long-context prompts.
