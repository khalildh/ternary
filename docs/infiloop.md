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

## 3. Masked diffusion (`loops/diffmath.py`, `loops/diffhops.py`)

In masked diffusion the loop is the denoising itself: the same network runs every step, with a loss at every noise
level (the deep supervision of the paper's recipe). InfiLoop needs a continuous state between iterations, so here a
per-position latent is carried across denoising steps (a learned self-conditioning) and enters the next step as
emb(tokens) + W rms(h), W zero-initialized: plain (nothing carried), carry (the last step's final hidden state) or
infiloop (N_t / D_t over all steps, N_0 = D_0 = 0). Bidirectional, ternary weights, d = 128, 4 layers.

**Addition with written-out carries** (10 digits, least significant first; the carries and the sum are masked).
Training unrolls 4 denoising steps (random reveal order, ground truth revealed), 4000 steps; sampling unmasks the
most confident positions. Exact accuracy on 2000 problems against K, the number of denoising steps:

| K | 1 | 2 | 4 | 8 | 13 | 26 |
|---|---:|---:|---:|---:|---:|---:|
| plain | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| carry | 1.000 | 1.000 | 1.000 | 0.989 | 0.014 | 0.000 |
| infiloop (seed 0 / 1) | 0.974 / 0.998 | 0.999 / 0.998 | 0.999 / 0.998 | 0.993 / 0.996 | 0.540 / 0.901 | 0.019 / 0.000 |

- The task is too easy for the question: one bidirectional pass computes the whole carry chain (carry lookahead),
  at every chain length, so iteration has nothing to add.
- The paper's failure shows plainly once sampling runs past the trained number of steps: the carried latent drifts
  and carry-last collapses (1.4 % at K = 13, 0 at 26). InfiLoop delays the collapse (54 / 90 % at 13) but not past
  K = 26. Its gate shuts after the first step inside the trained range (γ ≈ 0.02) and opens out of it (γ rising to
  0.18–0.46), letting the drifting latent in: the protection holds only where it was trained.

**Variable substitution** (`3K;kB;bX;...|X_K_B_`: every name's value, depths 1–8, the answers masked and committed
as written-out working). Trained on-policy (the sampler unrolled for 1–8 steps, its own predictions committed),
with a curriculum of chain lengths. No variant learned even a single lookup within the CPU budget: about 41 % at
every depth after 500–1000 steps (guessing from the digits present), and a depth-1-only diagnostic stayed at 0.26
after 800 steps (`loops/results/diffhops_*`). The causal version (section 2) learned 1-hop lookup in ~500 steps with
1024 supervised answers per step (here 384). Untested here: whether a carried latent helps diffusion on deep chains; the next step
is the same scripts on a GPU (PyTorch MPS on the Mac) with larger batches.

## Verdict

At this scale, looping adds no capability. That holds for loss at equal parameters or equal compute, and for
multi-step lookup, whether the model is looped from scratch or retrofitted. InfiLoop is the better connection
when looping (stable at any R, ahead of carry-last). Its learned gate switches extra iterations off; it does not
use them. A d768 retrofit (exact at R = 1, then distillation with `teacher=`) is feasible but not supported by
these results. In masked diffusion a latent carried between denoising steps reproduces the paper's overthinking
collapse past the trained step count; InfiLoop delays it but does not prevent it. The paper's gains are on puzzles, with models looped from the start and trained with deep
supervision. That setup would be the next test: a from-scratch looped model with a loss on every iteration.
These are ~1M-parameter models on CPU, so this does not settle the d768 case.
