# Attention residuals: a small-scale check

Should the integer hybrid replace its residual connections with attention residuals? Nestor (Chu, Pai, Ma, "Nested
Sparsity for Scalable Pretraining and Continual Learning", arXiv 2610.31818) builds column-routed attention and
nested experts on top of Kimi's attention residual (Kimi Team, arXiv 2603.15031). The paper's ablation (Fig. 9)
attributes far more of its result to the residual than to the nesting: removing the attention residual costs
0.073-0.086 nats at every scale from 100M to 1B (1.5-2x the compute), while Nestor's gain over its MoE baseline,
which also has the residual, is 0.016-0.035 nats (Table 4). The nesting rests on MoE, which does not pay at our scale
([growth_experiments.md](growth_experiments.md) §4); the residual does not.

This was measured on a float proxy before writing the integer version. The proxy keeps the hybrid's ternary keys
and values (straight-through) and its triadic FFNs. It runs in PyTorch on CPU (`attnres/lm.py`; results in
`attnres/results/`).

## The operator

    AttnRes(z_1..z_N) = sum_i softmax_i(<q, z_i> / (sqrt(D) rms(z_i))) g_i z_i / rms(z_i)

The query q is learned and starts at 0, so the mixture starts uniform. The gains g are learned and start at 1.
Each use has its own (q, g): D + N parameters. Nestor's version (Appendix B eq. 12) is Kimi's with the sources
normalized to unit RMS in the mixture as well as in the logits.

- `plain`: the hybrid as it is: x = x + attn(norm(x)), then x = x + ffn(norm(x)).
- `full`: Kimi's Full AttnRes. Every sublayer reads h = norm(AttnRes(e, o_1, ..., o_{k-1})), a mixture of the
  embedding and every earlier sublayer output. The head reads AttnRes over all of them. There is no residual
  stream.
- `block` (M = 2 layers per block): Nestor's form (eq. 13-17, one column). Within a block, sublayer outputs sum into
  a partial b. Every sublayer reads norm(AttnRes(e, b_1, ..., b_{n-1}, b)), leaving b out while it is 0. The head
  reads AttnRes(e, b_1, ..., b_n).

## Setup

- d128, 6 layers, 4 heads, triadic FFN F = 24, vocabulary 8192 (a byte-level BPE trained on the data).
- About 1.92M parameters. The residual adds 1.7k (0.09%).
- Data: 64M tokens of FineWeb-Edu (`sample/10BT`, the first row groups of shard 000); the last 1M tokens are held
  out.
- Batch 16 × 256 tokens, 3000 steps (12.3M tokens).
- AdamW, lr 2e-3, betas (0.9, 0.95), weight decay 0.1 on the matrices only, warmup 100 steps, cosine to 0.1×,
  gradient clipping 1.0.
- Held-out loss on 128 fixed windows.
- The data order depends on the seed only, so every mode sees the same batches.

## Results

Held-out loss (nats per token):

| step | plain s0 | plain s1 | block s0 | block s1 | full s0 | full s1 |
|---:|---:|---:|---:|---:|---:|---:|
| 250 | 6.223 | 6.222 | 5.976 | 5.994 | 6.062 | 6.066 |
| 1000 | 5.426 | 5.424 | 5.259 | 5.238 | 5.250 | 5.234 |
| 1250 | 5.306 | 5.320 | 5.159 | | 5.157 | 5.139 |
| 2000 | 5.091 | 5.093 | 4.977 | | 4.948 | |
| 3000 | **4.960** | **4.957** | **4.850** | | **4.815** | |

The seed-1 runs of `block` and `full` were stopped by the container's time limit at steps 1000 and 1250.

- **Both attention residuals beat the plain residual at equal tokens.** At the end of training, `block` is ahead by
  0.110 nats and `full` by 0.145. The two plain seeds differ by 0.004 at the end and by at most 0.014 at any eval.
  The seed-1 runs that were stopped track seed 0 to within 0.02 where both have a value.
- **The gap is about the size of Nestor's** (0.073-0.086 nats). It narrows over training, from 0.19-0.25 at step
  1000 to 0.11-0.15 at step 3000. Part of the gain is faster early learning. These runs don't show whether a
  constant gap remains at the token budgets of the real model (next6: hundreds of millions of tokens).
- **Cost.** On this CPU (two jobs sharing four cores), a `block` run took 1.24× and a `full` run 1.57× the time of a
  `plain` run. Even so, both reach plain's final loss sooner in wall-clock time. `block` gets to 4.96 at about step
  2100, around 2000 s, against plain's 2371 s. These are CPU timings, not the integer trainer's GPU profile.
- **What the mixtures learned (seed 0).** The queries moved off zero (|q| 0.6-2.0), but the source gains stay at
  0.6-1.3. In `block`, the embedding's gain ends above 1 in 8 of the 12 sublayers (0.84-1.24). The head's gains rise
  with depth: 0.78 for the embedding, 1.23 for the last block.

## Next: integer block AttnRes

Recommendation: build `block`. `full` gains another 0.035 nats here but keeps every sublayer output for the
backward pass and needs up to 2L + 1 sources per read. `block` needs 1 + L/M + 1.

The integer version maps onto ops the spec already has (`tern/intref_hybrid.py`):

- Each source row (Q16 int32) is normalized once, and the result is shared by every read of it. The normalization
  is weight-free, as Nestor's `DepthKeyCache` notes. `intref_train.inorm` gives an int8 unit-RMS row and its Q24
  unit.
- Logits: `<q, u_i>` with q stored as a gain (int32 Q16), scaled by isq(D).
- `intref.isoftmax` turns Q16 logits into Q15 weights over N ≤ 8 sources.
- The mix is sum_i w_i g_i u_i, rounded to Q16 and fed to the existing `inorm` with the sublayer's gain.
- The backward pass is the softmax backward (as attention's), the weighted sum's backward, and `inorm_bwd` per
  source with unit gain.
- q and g are gains for the update rule, with no weight decay.

Unlike `grow/`, this does not retrofit exactly onto a trained checkpoint. A normalized mixture cannot reproduce the
plain residual sum, so it is a change for a new pretraining run (or a branch that relearns). A d192-d384 run of the
integer trainer, plain against `block`, is the check before that.
