# Looped layers with InfiLoop: a small-scale check

Could the integer hybrid (runs/mix-d768-l12-v3-*) become a looped model? We tried InfiLoop (Li et al.,
"Scaling to Tens of Thousands of Test-Time Iterations with Loop-Native Attention Residuals", arXiv 2610.11570).
InfiLoop changes only what passes between iterations of a shared block. Carry-last (h_t = z_t) is replaced
by a running attention over all block outputs:

    N_t = b N_{t-1} + e_t z_t,   D_t = b D_{t-1} + e_t,   h_t = N_t / D_t,   e_t = exp(clip(q . rms(z_t), -8, 8))

with a learned pseudo-query q (d numbers) and decay b. Equivalently h_t = h_{t-1} + γ_t (z_t − h_{t-1}),
γ_t = e_t / (b D_{t-1} + e_t). Memory is O(d) per token, whatever the loop count.

This was measured on small models, before spending a d768 fine-tune: ternary (BitNet STE) weights,
d = 128, byte tokens, PyTorch on CPU (`loops/`; results in `loops/results/`). They are float-latent proxies, not the
integer trainer.

## 1. Language modeling (`loops/lm.py`)

12M bytes of the offline corpus (`bytelevel/local_corpus.py`); held-out nats per byte. Looped models are
1 + 2×R + 1 layers: a prelude, a 2-layer core run R times, a coda.

| model | params | loss at the trained R | looping more at test time |
|---|---:|---:|---|
| plain, 8 layers (same compute as R = 3) | 1.74M | **1.190** | — |
| infiloop, R = 3 (seeds 0 / 1) | 0.89M | 1.252 / 1.249 | worse past R = 3 (3.49 at R = 32) |
| carry-last, R = 3 (seeds 0 / 1) | 0.89M | 1.265 / 1.252 | worse past R = 3 (3.33 at R = 32) |
| plain, 4 layers (same parameters) | 0.89M | 1.276 | — |
| infiloop, R drawn from 1..6 | 0.89M | 1.258 | flat to R = 8 (1.259), R = 1 is 1.260 |
| carry-last, R drawn from 1..6 | 0.89M | 1.277 (R = 3) | 1.319 at R = 8, 1.827 at R = 32 |

- InfiLoop beats carry-last at the trained R, by 0.003 and 0.013 in two seeds. The gap is larger when R varies
  in training: 0.03–0.10 nats on matched batches.
- At equal compute, distinct layers beat looping (1.190 vs 1.25). Looping buys only about 0.02–0.03 nats over the
  same parameters.
- Trained with varied R, InfiLoop makes extra iterations harmless but not useful. γ is 0.73 for the first
  output and about 0.03 for every later one, so the connection learns to ignore later iterations. This is
  the paper's "freeze once solved", except that here it freezes after one pass.

## 2. Multi-hop lookup and a retrofit (`loops/hops.py`)

Shuffled assignments `3K;kB;bX;...`, with every name queried (`?X`). Answering a query at depth k takes k chained
lookups. 16 names; training chains have up to 4 links, and evaluation uses a chain of 8 among distractor chains.
Without a curriculum, no model (8 layers ternary or float, single or multi query, 3000–4000 steps) learned even
1-hop lookup: accuracy stayed at the guess level of about 0.37 at every depth. With a curriculum (chain length
1 → 4 over 60 % of 4000 steps), the ternary 8-layer model learned single lookups but not chains. Float weights
had not learned it by step 1500, when that run was stopped.

The retrofit loops the trained plain model's middle layers with InfiLoop. It excludes h_0 from the
aggregate (N_0 = D_0 = 0, so γ_1 = 1), which makes R = 1 the plain model exactly. It then fine-tunes 1500
steps with R from 1..4. The control fine-tunes the same steps at R = 1. Accuracy by hop depth:

| | R | 1 hop | 2 hops | 3–8 hops |
|---|---|---:|---:|---:|
| plain 8 layers (the base) | 1 | 1.00 | 0.39 | 0.38–0.40 |
| base, layers 3–4 looped, no training | 3 | 1.00 | 0.32 | 0.33–0.34 |
| control, R = 1 fine-tune | 1 / 8 | 1.00 / 0.95 | 0.39 / 0.31 | 0.37–0.40 / 0.32–0.34 |
| retrofit, layers 3–4 looped | 1 / 2 / 8 | 1.00 | 0.39 | 0.37–0.40 |
| retrofit, layers 2–5 looped | 1 / 2 / 8 | 1.00 | 0.38–0.39 | 0.36–0.40 |

- The retrofit is exact at R = 1. Loop training makes extra passes safe: untrained, R = 8 costs 5 % of 1-hop
  accuracy, and after the fine-tune it costs none.
- No R unlocks a second hop. The loop damps passes 2+ (γ = 1, then 0.08–0.17; b ≈ 0.61) instead of re-applying the
  lookup.

## Verdict

At this scale, looping adds no capability. That holds for loss at equal parameters or equal compute, and for
multi-step lookup, whether the model is looped from scratch or retrofitted. InfiLoop is the better connection
when looping (stable at any R, ahead of carry-last). Its learned gate switches extra iterations off; it does not
use them. A d768 retrofit (exact at R = 1, then distillation with `teacher=`) is feasible but not supported by
these results. The paper's gains are on puzzles, with models looped from the start and trained with deep
supervision. That setup would be the next test: a from-scratch looped model with a loss on every iteration.
These are ~1M-parameter models on CPU, so this does not settle the d768 case.
