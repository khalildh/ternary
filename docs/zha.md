# ZHA on the integer hybrid: step 1, how sparse are the global heads?

ZHA (Lufkin et al. 2026, "Subquadratic Attention with a Hierarchical Tree-Structured Indexer", arXiv 2610.42112)
keeps the whole KV cache but lets each query attend only to a top-p set of key chunks found by descending a tree of
chunk summaries. Each summary is a softmax-weighted mean of the chunk's keys at a learned reference query, plus a
bias, so that q·k̂ + b̂ is a tangent to the chunk's log attention mass. Only the reference queries are trained, by a
KL loss against a frozen model's chunk masses. Its premise is measured on Qwen3.6-35B-A3B: the top-p set of a
query's keys grows **sublinearly** (a power law) with the context, so a tree can find it in sublinear time. The paper
reports dense-level evaluations at 1–6 % of keys attended.

Before building a router for the integer hybrid, this step measures that premise on our model, and what attending
only to the **oracle** top-p chunks costs. The oracle is the selection a perfect ZHA router at one level would make.
No router is trained; the selection uses the true attention.

`scripts/research/zha_oracle.py` (Python: it runs on the reference forward of `scripts/research/ctx256k.py` /
`localwindow.py`, Trainer.forward's integers, the one the tern model is checked against).

## Setup

- Checkpoint: `next6-l8/step_03973` (the end of next6's 8k long-context stage; Hugging Face
  `loveofdoing/tern-int-hybrid-114m-mix`), its own layout (`window.npy`: 60 local heads with W 512 and 1 sink, 36
  global heads: 8 0 1 1 4 3 3 1 0 7 6 2 per layer) and its own YaRN tables (8192 over 1024).
- Data: the first 8193 tokens of 4 held-out Gutenberg books (`next-small/valid_gutenberg.bin`, documents of
  > 8192 tokens, seed 0). Loss in nats per token, the two-level head. 4 windows: paired comparisons between
  modes are tight (the same tokens), absolute losses are not.
- Dense statistics: every global head, every 16th query row at positions ≥ 2C, the exact probabilities
  a_j = e_j / Ss before Q15 rounding.
- Oracle(C, p): each global head attends to key 0, its own incomplete chunk of C keys, and the fewest complete
  earlier chunks whose true mass (normalized among the complete chunks, key 0 left out) reaches p. The softmax over
  that set uses the same integer ops as dense attention (iexp, Q15, rshr(p·v̂, 11)), which is what ZHA's final
  attention over the selected leaves computes. Local heads are unchanged. At p = 1 the output equals dense bit for
  bit (checked at the start of every run).

```sh
uv run python scripts/research/zha_oracle.py runs/next6-l8/step_03973 8192 n=4 C=64 ps=0.8,0.9,0.95,0.99
uv run python scripts/research/zha_oracle.py runs/next6-l8/step_03973 8192 n=4 C=16 ps=0.3,0.5,0.8
uv run python scripts/research/zha_oracle.py runs/next6-l8/step_03973 8192 n=4 C=64 ps=0.3,0.5,u0,u0:0.5
```

(About 50 s per 8K forward on 4 CPU cores, 1.6 GB.)

## 1. The top-p set grows linearly, not as a power law

The median number of keys holding a fraction p of a global-head query's attention, by query position (36 heads):

| positions | p 0.5 | p 0.8 | p 0.9 | p 0.95 | p 0.99 | mass on key 0 | mass on own 64-chunk |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0–512 (mean 327) | 6 | 31 | 63 | 103 | 177 | 0.076 | 0.295 |
| 512–1024 | 11 | 69 | 148 | 247 | 462 | 0.052 | 0.218 |
| 1024–2048 | 16 | 114 | 257 | 437 | 865 | 0.053 | 0.236 |
| 2048–4096 | 34 | 268 | 586 | 964 | 1809 | 0.035 | 0.215 |
| 4096–8192 (mean 6151) | 77 | 575 | 1234 | 2005 | 3656 | 0.013 | 0.204 |

Log-log slope of the set size against position (256 to 8192): **0.85 at p 0.5, 0.98–0.99 at p 0.8–0.99**. The set is a
fixed fraction of the context: ~20 % of the keys for 90 % of the mass, ~60 % for 99 %. On Qwen3.6 the paper finds
power laws well below 1. The paper also notes that the power law depends on the positional encoding: Nemotron-3.5
(NoPE) does not show it either.

By layer (positions 4096–8192, p 0.9):

| layer | global heads | key p 0.9 (fraction of keys) | slope | chunks (C 64) for p 0.9 |
|---|---:|---:|---:|---:|
| 0 | 8 | 0.88 | 1.00 | 0.90 |
| 2, 3, 7 | 3 | 0.41–0.51 | ~1.0 | 0.65–0.79 |
| 4, 5, 6 | 10 | 0.16–0.27 | 0.97–1.39 | 0.53–0.57 |
| 9 | 7 | 0.08 | 1.21 | 0.42 |
| 10 | 6 | 0.07 | 0.93 | 0.39 |
| 11 | 2 | 0.04 | 0.61 | 0.31 |

- **Layer 0's 8 global heads attend almost uniformly**: 90 % of the mass needs 88 % of the keys. That fits the known
  collapse of layer 0's attention (its input gain decayed to ~0.02 in earlier runs).
- Only the last layers are sparse at the key level (4–8 % of keys), and only layer 11 grows sublinearly. Even there
  the mass is spread across chunks: 31–42 % of the 64-key chunks are needed for 90 %. A chunk-level selection gives
  up a factor of ~3–5 against the key-level set.

## 2. Oracle top-p chunks: what attending to less costs

Loss change against dense (dense: 3.9366 overall, 4.0308 at 4096–8192), and the fraction of keys the global heads
attend at query positions 4096–8192 (it counts key 0, the own chunk, and layer 0's heads):

| C | p | keys attended (4096–8192) | Δ loss, all | Δ loss, 4096–8192 |
|---:|---:|---:|---:|---:|
| 64 | 0.99 | 0.859 | +0.001 | +0.002 |
| 64 | 0.95 | 0.688 | −0.002 | −0.004 |
| 64 | 0.9 | 0.575 | +0.000 | −0.002 |
| 64 | 0.8 | 0.433 | +0.005 | +0.001 |
| 16 | 0.8 | 0.362 | +0.010 | +0.006 |
| 16 | 0.5 | 0.168 | +0.068 | +0.071 |
| 64 | 0.5 | 0.207 | +0.035 | +0.036 |
| 64 | 0.3 | 0.115 | +0.072 | +0.081 |
| 16 | 0.3 | 0.090 | +0.155 | +0.173 |

Layer 0's global heads made exactly uniform, (2^15 + n/2) // n on every visible key. That is a running mean of v̂:
O(1) per decoded token, O(T) for a prefill, no scores.

| mode | Δ loss, all | Δ loss, 4096–8192 |
|---|---:|---:|
| u0: layer 0 uniform, the rest dense | +0.019 | +0.016 |
| u0 + oracle C 64 p 0.5 on the other 28 global heads (12.3 % of their keys) | +0.050 | +0.051 |

At the same key budget, 64-key chunks beat 16-key ones (C 64 p 0.3: +0.072 at 11.5 %; C 16 p 0.5: +0.068 at
16.8 %). The query's own chunk carries ~20 % of the mass, and a larger own chunk keeps more of it for free.

The model tolerates the oracle cut down to p ≈ 0.8: about 40 % of the global keys, at most +0.01 nats. Below that the
loss rises fast: +0.07 nats at 17 % of keys, +0.16 at 9 %. A trained router only does worse than the oracle. The
paper's regime (1–6 % of keys at no loss) is not available on this model at 8K.

## Verdict

**Not worth building a ZHA router for this model now.** Its two preconditions do not hold:

1. **No sublinear growth.** The top-p set is a constant fraction of the context (slope ≈ 1 from 256 to 8192
   positions). A tree router would still make attention cheaper, but by a constant factor: an O(T²) prefill stays
   O(T²).
2. **No deep sparsity to exploit.** Even with a perfect router, the cut that costs ≤ 0.01 nats keeps ~40 % of the
   global keys, at most ~2.5× less global-attention work. A trained router (the paper's tangent approximation, R
   reference queries) can only do worse than the oracle. The paper's 1–6 % operating point costs us +0.07–0.16 nats
   with the oracle.

Against that gain stand the router's costs: the tree's summaries, which can be larger than our 4-bit K cache
(R 16 × DH 96 per C keys), a trained component, and the exactness that `attn=fast` keeps (it would be a lossy mode).
The decode path is already at the float16 reference's per-token speed to 256K (docs/long_context.md).

What came out of it:

- **Layer 0's global heads are near-uniform averages** (8 of the 36 global heads). An exact running mean in their
  place costs +0.02 nats with no fine-tune. It would remove 22 % of the global heads' quadratic work, but layer 0 is
  better fixed in training (its attention collapse, docs/integer_hybrid.md).
- **The late layers (9–11, 15 global heads) are sparse at the key level** (4–8 % of keys for 90 % of the mass, layer
  11 sublinear). Routing only there was not measured. Per-key selection inside those heads (top-k keys, not chunks)
  would be the case to measure next if long-context speed becomes the bottleneck.
- **Re-measure on later checkpoints.** The premise is a property of the trained model. The paper links it to the
  positional encoding (partial RoPE in Qwen; NoPE in Nemotron does not show it). Our global heads use full RoPE with
  YaRN; `rope_glob=` (partial / none) runs would be the ones to check. The same command runs on any checkpoint.

Not measured: contexts past 8192 (the model's trained length); per-head p; a trained router.
