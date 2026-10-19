# The triadic FFN as a bilinear form: weight-based interpretability

`bilinear/` reads the integer hybrid LM's triadic FFN (tern/intref_hybrid.py `codes`, `pair`, `cube`) from its
weights alone, splits one token's FFN output exactly into its pair contributions, and checks causally that what the
weights single out is what the model uses. numpy on the CPU only; checkpoints are read, never written.

## The FFN

Per layer, from the normed residual h (mlp_norm gain gm): p = Wxy h (2F values, F = 80), split into halves; each
half is l2-normalized (n = isqrt(sum p^2 + eps)) and rounded to int8 codes with one absmax unit per half, so its
real value is a^ = c8x acx / 2^32 (b^ likewise): a unit vector up to the rounding. The hidden layer is every pair
a^_i b^_j (index k = i F + j, F^2 = 6400), and

    y = sqrt(D0) C_real (a^ (x) b^),      C_real = C8 e / 2^32  (D x F^2, int8 rows with Q32 row scales)

is added to the residual (in the integers: acc = xy16 C8^T, mult = rshr(rshr(axy SQD, 14) e, 34),
y = rshr(acc mult, 22)). For any residual direction u (D):

    u . y = sqrt(D0) a^T M_u b^,          M_u = reshape(u^T C_real, F, F) = sum_s sigma_s a_s b_s^T  (its SVD)

M_u is input-free. Since |a^| = |b^| = 1, sigma_1 sqrt(D0) bounds |u . y| for any token, and the singular pairs
(a_s, b_s) are the code directions (one per half) whose co-occurrence writes u.

Directions u: a token's logit direction through the tied head and the final norm gain, u = (E_v - mean_w E_w) * gf
(centered: the logit minus the mean logit, as chat/dla.py's `diff`; `--raw` drops the centering), so that u . x / rms
is the token's (centered) logit for a final state x; or a residual-space decoder row of a chat/dictionaries.py SAE or
TopK transcoder (`--sae PATH --feature I`).

Labels: a code direction a_s is driven by the residual direction gm * (Wxy_x^T a_s) (the gradient of a_s . p; the
norm's 1 / rms and the code's own normalization are per-token scalars); the tokens whose embedding rows are most
(cosine) aligned with it, at both signs, are a cheap reading (the label is for a token embedding, i.e. for what layer 0
sees; deeper layers read a residual that has moved).

## Exact pair attribution

For one prompt, layer and position, with u scaled to integers (u_int = rint(u 2^20 / max |u|)):

    c_k = xy16_k W_k,   W_k = sum_d u_d mult_d C8[d, k]          (Python integers, no rounding)
    sum_k c_k = P = sum_d u_d acc_d mult_d                         (asserted, bit for bit)
    A 2^22 = P + R,  A = sum_d u_d y_d                             (asserted; R: the cube's output rounding,
                                                                    |R| <= 2^21 sum |u|)

so the 6400 pair contributions plus one rounding term are the actual integer output projected on u_int, exactly.
Alongside, the same value in the SVD basis: sqrt(D0) sum_s sigma_s (a^ . a_s)(b^ . b_s) (equal up to the cube's unit
roundings, ~1e-6 relative). Concentration is reported as the number of pairs reaching 50 / 90% of sum |c_k|, the
fewest largest pairs whose partial sum reaches 50 / 90% of the net, and the cancellation sum |c| / |net|.

## Global structure

The spectra of C_real (D x F^2) and of its (D, F, F) tensor's unfoldings (mode a: F x D F; mode b) through Gram
matrices (D x D and F x F: nothing like F^2 x F^2 x D is built), with effective rank exp(H(sigma^2 / sum)), the
participation ratio, and the ranks holding 50 / 90 / 99% of the energy, against a Gaussian matrix of the same shape.

## Usage

```sh
uv run python -m bilinear weights CKPT --token " Paris" [--layers 10,11] [--top 3] [--json out.json]
uv run python -m bilinear weights CKPT --sae D.npz --feature 12          # an SAE / transcoder decoder row
uv run python -m bilinear attrib CKPT --prompt "The capital of France is" --token " Paris" --layer 11 [--pos -1]
uv run python -m bilinear global CKPT [--layers 0,11] [--json g.json]
uv run python -m bilinear validate CKPT --out runs/bilinear              # the experiment below (~1 min)
```

Library: `bilinear.core.Model.load(ckpt)`, `M_u`, `svd_pairs`, `weight_analysis`, `global_structure`,
`pair_attribution` / `attribute`; `Model.forward(ids, hooks={l: fn})` is tern/intref_hybrid.py's training forward bit
for bit (tests/test_bilinear.py), with a hook that may add an integer dy to any layer's FFN output.

## Validation (runs/mix-d768-l12-v3-decay100m/step_268556, d768, 12 layers, F 80, CQ 45)

For each fact, u = the target's centered logit direction; at every layer the k largest singular pairs of M_u are
removed from the FFN's write along u (as the weight edit C' = C - u / |u|^2 sum_s sigma_s vec(a_s b_s^T)^T would),
inside the exact integer forward: the hook adds dy = -(u / |u|^2) sqrt(D0) sum_s sigma_s (a^ . a_s)(b^ . b_s), rounded
to Q16, at every position; every other integer is the reference's (no float model; the one approximation is that the
edit is not requantized into C's int8). Baselines: **random** = k pairs of random orthonormal bases of the two code
spaces with their own share a_s^T M_u b_s (3 seeds); **matched** = the same random directions with the top pairs'
coefficients sigma_s (a perturbation of the same size in directions the weights do not single out). Change in the
target's log-probability (rank after) at the last position; "alt" is another prompt with the same target; controls
are 5 unrelated prompts (mean change of their own top token's log-probability).

| fact | base lp (rank) | k=1: top / random / matched | k=4: top / random / matched | k=16: top / random / matched | k=80 (all of M_u) | alt prompt (k=4) | controls (k=4 / 16) | best single layer (k=4) |
|---|---|---|---|---|---|---|---|---|
| The capital of France is -> ' Paris' | -4.03 (5) | -1.05 (r14) / +0.03 / +0.03 | -1.52 (r27) / +0.01 / +0.02 | -2.16 (r59) / +0.04 / +0.34 | -2.95 (r129) | -3.73 | -0.035 / -0.094 | L11 -2.11 |
| The largest planet in the solar system is -> ' Jupiter' | -2.59 (1) | -3.62 (r57) / -0.09 / -0.13 | -4.51 (r125) / +0.01 / +0.06 | -5.28 (r244) / -0.09 / +0.00 | -5.77 (r358) | -3.77 | -0.014 / -0.030 | L11 -3.19 |
| Water boils at 100 degrees -> ' Celsius' | -1.48 (0) | -2.95 (r16) / -0.03 / -0.10 | -4.40 (r50) / -0.07 / -0.14 | -7.03 (r342) / -0.02 / -0.38 | -9.37 (r2461) | -4.28 | -0.061 / -0.058 | L0 -1.45 |
| A spider has eight -> ' legs' | -0.43 (0) | -1.82 (r0) / +0.01 / +0.02 | -2.63 (r0) / +0.02 / -0.02 | -5.48 (r51) / +0.01 / -0.22 | -7.03 (r260) | -3.06 | -0.009 / -0.062 | L11 -1.28 |
| Romeo and Juliet was written by William -> ' Shakespeare' | -3.17 (0) | -3.95 (r193) / +0.06 / +0.14 | -5.16 (r561) / +0.06 / +0.03 | -7.31 (r1526) / +0.01 / +0.02 | -8.74 (r3644) | -4.27 | +0.013 / -0.099 | L11 -1.98 |
| The capital of Germany is -> ' Berlin' | -3.96 (5) | -3.84 (r262) / +0.04 / +0.02 | -4.26 (r390) / +0.04 / +0.01 | -4.31 (r405) / +0.03 / +0.09 | -4.03 (r320) | -4.82 | -0.088 / -0.104 | L11 -3.06 |
| Monday, Tuesday, -> ' Wednesday' | -2.31 (2) | -3.22 (r37) / -0.22 / -0.02 | -3.15 (r33) / -0.10 / -0.21 | -2.38 (r16) / -0.28 / +0.05 | -2.15 (r16) | -2.31 | -0.026 / -0.034 | L11 -2.63 |

Cross-fact (k = 4 per layer, all layers; row: the fact whose pairs are removed, column: the fact measured, change of
its target's log-probability on its own prompt):

| removed \ measured | Paris | Jupiter | Celsius | legs | Shakespeare | Berlin | Wednesday |
|---|---|---|---|---|---|---|---|
| Paris | -1.52 | +0.18 | +0.04 | -0.01 | +0.19 | -0.11 | -0.46 |
| Jupiter | -0.15 | -4.51 | -0.06 | -0.00 | -0.13 | -0.15 | +0.17 |
| Celsius | +0.13 | -0.09 | -4.40 | +0.03 | +0.11 | +0.11 | -0.05 |
| legs | -0.04 | -0.07 | -0.18 | -2.63 | +0.03 | -0.08 | +0.06 |
| Shakespeare | -0.14 | -0.07 | -0.14 | +0.00 | -5.16 | -0.02 | -0.59 |
| Berlin | -1.12 | -0.03 | -0.17 | +0.02 | +0.30 | -4.26 | +0.00 |
| Wednesday | +0.12 | +0.00 | -0.04 | +0.01 | -0.12 | +0.02 | -3.15 |

Exact attribution at the layer that writes the target most (the last position; "logit" = u . y / rms of the final
state, the layer's direct effect on the centered logit):

| target | layer | u . y / rms | pairs to 50% / 90% of sum abs | largest pairs to 50% / 90% of net | sum abs / net | top-1 / top-4 singular pairs' share of the value |
|---|---|---|---|---|---|---|
| Paris | 11 | 2.87 | 526 / 2531 | 63 / 167 | 3.5 | 0.89 / 0.95 |
| Jupiter | 11 | 3.24 | 635 / 2660 | 97 / 247 | 3.4 | 1.00 / 0.98 |
| Celsius | 0 | 2.26 | 542 / 2665 | 106 / 312 | 2.5 | 0.78 / 0.86 |
| legs | 11 | 2.81 | 502 / 2455 | 57 / 152 | 3.8 | 0.88 / 0.92 |
| Shakespeare | 11 | 2.78 | 579 / 2646 | 86 / 235 | 3.1 | 0.73 / 0.74 |
| Berlin | 11 | 3.52 | 467 / 2358 | 86 / 250 | 2.6 | 1.01 / 1.00 |
| Wednesday | 11 | 3.51 | 613 / 2640 | 66 / 171 | 4.1 | 1.03 / 0.97 |

Global structure of C (`global`): C is not low-rank. As a 768 x 6400 matrix its effective rank is 459 (layer 0), 514
(layer 11) and 574-634 in between (a Gaussian matrix of the same shape: 723); 90% of the energy needs 436-576 of 768
components, the top one holds 0.7-2.3%. The code-space unfoldings (80 directions each) are near full rank (effective
rank 76-79 of 80, Gaussian 79.9) except at layer 0 (59: one x-code direction holds 17% of the energy) and layer 11
(69-70: 5-7%). runs/bilinear/global.json has every layer.

Findings:

- **The weight-based top pairs carry the targets causally.** Removing one singular pair per layer (k = 1) lowers the
  target's log-probability by 1.1-3.9 nats (rank 0-5 -> 14-262; `legs` stays top-1 until k = 16); the same number of
  random components changes it by -0.3..+0.06 (k = 1-16), and random directions with the *same* coefficients (matched) by
  -0.4..+0.3 even at k = 16. Control prompts move by under 0.14 nats (KL < 0.015). Removing all of M_u (k = 80)
  costs 2.1-9.4 nats.
- **It is the token, not the fact.** The other prompt with the same target loses about as much (France -> Paris
  -1.5, "The Eiffel Tower is in" -> Paris -3.7 at k = 4), and the cross matrix is diagonal except where targets are
  related (removing Berlin's pairs costs Paris 1.1 nats; Shakespeare's and Paris's cost Wednesday 0.5-0.6). M_u's top
  pairs are "how this layer writes v", whatever the context asked for; which context selects v is in the codes a^, b^,
  i.e. upstream (attention, earlier layers).
- **The last layer does most of it, through a partly shared channel.** One layer at a time (k = 4), layer 11 alone
  accounts for -1.3..-3.2 nats; layer 0 matters for Celsius (-1.45, its top pair's x-code reads " degrees") and
  Shakespeare (-1.7, both halves read " William": the bigram, readable from the weights). At layer 11 the different
  targets' top pairs overlap (mean |cos| 0.47 / 0.51 between targets) and align with the mean code (cos 0.47 / 0.56):
  a large part of the layer-11 effect is a bias-like channel that every input excites, with each token's own output
  weighting; its labels are " the" / " a" (generic).
- **The pair basis is not where the structure is; the SVD basis is.** The exact attribution needs ~500 of 6400 pairs
  for half of sum |c| and 60-110 of the largest for half of the net (with 2.5-4x cancellation), while M_u's top-1
  singular pair alone gives 73-100% of the same value. The top singular pair holds only ~9% of M_u's energy (mean over
  layers; top 4: 23%, top 16: 59%): the inputs align with it, the weights alone do not make it dominant.
- Removing more components is not monotone (Berlin, Wednesday: k = 80 hurts less than k = 16): other components of
  M_u push the target down, and later layers compensate.

Caveats. The weight-based reading is exact for *directions*: u . y = sqrt(D0) a^T M_u b^ holds for unit codes, but
the codes' magnitudes are normalized away per half (the l2 norm) and rounded to CQ levels, so how strongly a
residual input drives a_s is not linear in it (labels are about direction only, through the norm's per-token 1 /
rms). The effect on the logits passes through the final norm (its 1 / rms), the int8 head and, for every layer
before the last, later attention and FFNs: the M_u of a token measures the *direct* write, and the ablation results
include the indirect effects. The ablation acts in real arithmetic along u only (C unchanged off u); an edit written
into C's int8 weights would differ by its rounding. Seven facts, one checkpoint, and three random seeds per baseline:
the effect sizes are far apart (nats vs hundredths), the exact numbers are not precise estimates.

Files: runs/bilinear/validation.json (every condition, per-layer weights, labels, the exact attributions),
runs/bilinear/summary.md, runs/bilinear/global.json. Tests: tests/test_bilinear.py.
