# Learnable knobs of the integer softmax

**Status: small / synthetic.** Two experiments. First, the integer hybrid itself, scaled down (2 layers, width 64,
4 heads) and trained by its own trainer on TinyStories text, 3 seeds. Second, an earlier one-layer float-weight proxy
on associative recall, 5 to 10 seeds. Where the two disagree, the hybrid's result is the one that counts: the proxy
could set its score scale freely, and the hybrid can't.

The claim checked: the integer softmax's fixed parts (the 1/√d score scale, the four cubic coefficients of `iexp`,
the exact-zero gap of about 11.1 nats that comes from the Q15 output) "can be replaced by learned parameters", trained
soft or straight-through and then run exactly. The literature cited for it: learned temperature, SSMax's s·log n
(Nakanishi 2025), learned polynomial scales.

## In the integer hybrid (scaled down)

`scripts/research_isoftmax_knobs/hybrid.py`. The model and trainer are `tern/intref_hybrid.py`'s `Trainer`, the
spec of `examples/hybrid_int_train.tern`: ternary per-head keys and values, the integer attention forward and
backward, the triadic FFN, integer masters, the "srm" rule. The spec is not changed. The knobs ride on each layer's
attention cfg (`Trainer.lcfg`), and `probs` / `attn_bwd` are wrapped to apply them. With no knob the wrapper gives
the spec trainer's losses bit for bit. The learned gains are per layer and per head, in Q16, stepped by the RMSNorm
gains' rule; their integer gradient Σ dS·S equals Σ dq·q per head (up to a constant), as it must.

The task is next-token loss on TinyStories: its validation file, a 512-token BPE trained on 90% of it (8.3M tokens),
the last 10% held out (0.9M). The shape is V 512, D 64, 2 layers, 4 heads, F 8, ternary KV, B 8, T 64; 4000 steps
(2M tokens), the trainer's default lr. Held-out loss (nats per token) is over the same windows for every run, at
T = 64, 128, 256; "far" is positions 64..255 alone, past the training window. 3 seeds, paired.

| variant | loss @64 | @128 | @256 | far @256 | Δ@64 per seed | Δ@256 per seed |
|---|---|---|---|---|---|---|
| base (the hybrid as it is) | 2.845 | 2.900 | 3.085 | 3.184 | | |
| temp: learned per-head score gain | **2.833** | **2.880** | **3.046** | **3.133** | −0.020, −0.017, +0.003 | **−0.060, −0.034, −0.022** |
| ssmax: learned gain × log n / log 64 | 2.833 | 2.877 | 3.079 | 3.180 | −0.027, −0.009, −0.001 | −0.047, +0.002, +0.029 |
| logn: × log n / log 64, nothing learned | 2.849 | 2.922 | 3.145 | 3.258 | −0.013, +0.017, +0.009 | −0.002, +0.129, +0.054 |
| cut=3: keys > 3 nats below the max dropped, renormalized | 2.862 | 2.919 | 3.122 | 3.223 | +0.008, +0.023, +0.022 | +0.096, −0.004, +0.018 |
| cut=6 | 2.849 | 2.896 | 3.066 | 3.157 | −0.014, +0.011, +0.017 | −0.056, −0.002, +0.002 |

The length rule at evaluation alone (scores × max(1, log n / log 64), the proxy's winner) made "far" worse for every
trained variant: base 3.184 → 3.201, temp 3.133 → 3.155, cut=6 3.157 → 3.179.

What this shows (3 seeds at toy scale: read it as a direction, not a size):

- **A learned per-head temperature helps, and the gains say why.** It is better on every seed past the window
  (−0.039 on average at T = 256), and slightly better inside it (−0.011, 2 of 3 seeds). On all three seeds the second
  layer's 4 heads pushed their gain down to between 0.06 and 0.58, so they want much softer attention than the fixed
  1/√d scale allows. The first layer's heads stayed between 0.82 and 1.57. The weights alone couldn't get there:
  the keys are ternary per head, and the integer masters move in bounded steps. The proxy, whose float W_k could
  shrink freely, said the opposite ("redundant"), and that conclusion does not carry over.
- **SSMax's log n doesn't help here.** With a learned gain it matches `temp` inside the window but loses its
  advantage beyond it (mixed signs at 256). Without the gain it is worse past the window on every seed. The length
  rule at evaluation hurts too. So the proxy's one positive result reversed in the real architecture. This model wants
  *softer* heads, and log n makes long rows *sharper*. RoPE past its training window is also part of what changes
  at 256.
- **A real cutoff doesn't help.** Dropping keys 3 nats below the max costs loss at every length (+0.018 at 64).
  At 6 nats it is within noise. So there is still no case for a learned zero threshold.
- Not tested in the hybrid: the cubic's coefficients (the proxy showed they stop being an exp and buy almost
  nothing). Also not tested: associative recall. The hybrid didn't learn it in 6000 CPU steps (13 to 16% accuracy),
  so it couldn't separate the variants.

Next: the per-head score gain in the tern trainer (one Q16 gain per head next to `isq`, the gains' rule), measured
at the real scale on the Mac, several seeds, on modelbench. The far-position number needs RoPE extrapolation (YaRN,
`yarn=`) held fixed across variants.

## The float proxy (first experiment)

### Setup

`scripts/research_isoftmax_knobs/run.py`. A sequence of n (key, value) pairs (4096 keys, no repeats; 64 values), then
a query key; predict its value. The model is one attention layer of width 12: learned key and value embeddings,
W_q, W_k, W_v, a readout. The forward is the integer softmax of `tern/intref.py` (iexp's range reduction and Horner
cubic, the rounded division) on Q16 scores; the backward is straight-through (the float softmax Jacobian at the
integer p; for `poly`, the derivative of the range-reduced cubic). The hand-written gradients match finite
differences (1e-7 relative; 1% for `poly`, whose range reduction has floor() kinks). Adam, 3000 steps of 64
sequences at n = 32, then accuracy on 2000 new sequences at n = 32, 256, 2048. Seeds pair the runs (same init, same
batches, same test sequences), so differences are per seed.

| variant | what is learned or changed | n = 32 | n = 256 | n = 2048 | paired Δ at 2048 (seeds > 0) |
|---|---|---|---|---|---|
| fixed | nothing: scores × 1/√d (the hybrid's `isq`) | 0.9905 | 0.9413 | 0.7130 | (10 seeds) |
| temp | a scalar temperature τ (learned 1.51 to 1.61) | 0.9906 | 0.9359 | 0.7123 | −0.003 ± 0.011 (2/5) |
| ssmax | s·log n / log 32, s learned | 0.9902 | 0.9452 | 0.7612 | **+0.048 ± 0.012 (10/10)** |
| fixedlog | log n / log 32, nothing learned (the control) | 0.9905 | 0.9486 | 0.7763 | **+0.062 ± 0.011 (5/5)** |
| poly | the four Q30 cubic coefficients | 0.9904 | 0.9399 | 0.7185 | +0.005 ± 0.007 (9/10) |
| bits=8 / 11 / 20 / 24 | output precision: the exact-zero gap ≈ (F+1) ln 2 = 6.2 / 8.3 / 14.6 / 17.3 nats | 0.9905 | 0.939 | 0.714 | −0.000 (all within 0.006) |
| bitsauto | F = 15 + ⌈log2(n/32)⌉ at inference (the decoders' `pbits=auto`) | 0.9905 | 0.9396 | 0.7146 | −0.000 |
| float | trained on the float softmax, run on the integer one | 0.9905 | 0.9396 | 0.7148 | +0.000 ± 0.000 |

(Variants with 5 seeds are compared with seeds 0 to 4 of `fixed`; the table's `fixed` row is over 10 seeds.)

### What it showed

- **A learned temperature buys nothing** (reversed in the hybrid, above). Learning τ helps neither at the training length nor beyond it. The model
  already sets its score scale through W_q and W_k, so τ is redundant; it converged to 1.5 to 1.6 and the
  weights compensated.
- **The SSMax gain is the length rule, not the learning** (in the hybrid neither helps, above). At the training length SSMax is the same model as `temp`:
  log n / log n_train = 1, and it learned the same τ seed for seed. All of its +0.048 at n = 2048 comes from
  multiplying the scores by log n at test time, and doing that to the plain fixed model, with no parameter, gains
  slightly more (+0.062). For the integer path this is a per-length integer multiplier on the scores
  (a table of log n / log n_train in Q16), free at inference, no retraining. It is the one knob worth taking further
  (below).
- **Learned cubic coefficients: a small, consistent effect, but they stop being an exponential.** +0.005 at n = 2048
  (9 of 10 seeds), nothing at 32 or 256. The learned cubic decays to 0.468 per octave instead of 0.5, about 9% steeper
  than e^r, and it jumps at each octave boundary (its ratio to e^r falls from 0.98 at r = 0 to 0.918 at r = −ln 2).
  So it is a slight sharpening with a sawtooth in it, not a better exp. That sharpening is in the same direction as
  the log n rule, which does far more without breaking the function.
- **The zero threshold has nothing to learn here.** Accuracy is the same from 8 output bits (zeros from 6.2 nats) to 24
  (17.3 nats), and `pbits=auto`'s length-dependent rule changes nothing. Exact zeros only remove mass below 2^-(F+1)
  per key (`tests/test_isoftmax_claims.py`), and here that mass was never what decided the answer. The repo's decoders
  already have the length-dependent threshold (`pbits=auto`); this proxy gives no reason to train it.
- **Train soft, run exact holds.** Training on the float softmax and running the integer one changed no answer beyond
  ±0.0005. The straight-through integer training and the float training reach the same models here.

### Caveats

One layer, width 12, a synthetic task built so that length hurts; 5 to 10 seeds; float weights (the integer
hybrid's are ternary with integer row scales, its keys ternarized per head, which fixes part of the score scale the
proxy's W_k can move). The log n rule's size will depend on the task and on how much attention dilution limits the
model. `tests/test_isoftmax_learning.py` is separate: it shows the integer backward stops before the forward
saturates, and that a wrong hard one-hot can't be undone through attention. That is a different reason to want a
sharper or softer softmax, and it is not tested here.

### Next (superseded by the hybrid's result above)

The measurement worth making in the real model is the zero-parameter one: the hybrid's decoders with scores ×
log n / log T_train (an integer table next to `isq`), evaluated past the training window on modelbench, several
checkpoints. If it holds there, learning s (SSMax) can be tested on top of it with the tern trainer.

```sh
python scripts/research_isoftmax_knobs/run.py --dim 12 --keys 4096 --lengths 32,256,2048 --steps 3000 --seeds 5 \
    --variants fixed,temp,ssmax,fixedlog,poly,bits=8,bits=11,bits=20,bits=24,bitsauto,float
```

About 25 s per run on one core of the container (4 cores in parallel: ~25 minutes for the whole table). The raw rows:
`scripts/research_isoftmax_knobs/results/knobs.jsonl`.

The hybrid's runs (18 rows, ~11 min each on one core of the container: ~50 minutes on 4):

```sh
python scripts/research_isoftmax_knobs/hybrid.py prep TinyStoriesV2-GPT4-valid.txt DIR
python scripts/research_isoftmax_knobs/hybrid.py --corpus DIR --variants base,temp,ssmax,logn,cut=3,cut=6 \
    --seeds 3 --steps 4000 --lengths 64,128,256 --eval-batches 20
```

Raw rows: `scripts/research_isoftmax_knobs/results/hybrid_lm.jsonl`.
