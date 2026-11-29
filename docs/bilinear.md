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
(centered: the logit minus the mean logit, as lens/dla.py's `diff`; `--raw` drops the centering), so that u . x / rms
is the token's (centered) logit for a final state x; or a residual-space decoder row of a lens/dictionaries.py SAE or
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
uv run python -m bilinear atlas CKPT [--tokens 300 | --ids 1,2,3] [--layers 0,11] [--out runs/bilinear/atlas]
uv run python -m bilinear word " Paris" [--atlas runs/bilinear/atlas] [--ckpt CKPT] [--n 6]
uv run python -m bilinear concepts CKPT [--tc a.npz,b.npz] [--out runs/bilinear/concepts]
uv run python -m bilinear sparsity CKPT [--eval 32] [--runs weak:0.5,extreme:0.99] [--export 0.5]   # ~9 min
```

Library: `bilinear.core.Model.load(ckpt)`, `M_u`, `svd_pairs`, `weight_analysis`, `global_structure`,
`pair_attribution` / `attribute`; `Model.forward(ids, hooks={l: fn})` is tern/intref_hybrid.py's training forward bit
for bit (tests/test_bilinear.py), with a hook that may add an integer dy to any layer's FFN output, and `xy_hook` that replaces the pair codes before
the cube (bilinear/sparsity.py).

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

## Token atlas

`atlas` (bilinear/atlas.py) stores, for every vocabulary token v (u_v its centered logit direction) and every layer,
from the weights only: |M_v|_F, the top 4 singular values (push = s_1 sqrt(D0)), the top 2 singular pairs (a, b code
directions, float16, the sign fixed so that a . mean code >= 0), and three quantities against the layer's code
statistics over a text sample (8 windows of 128 tokens of data/mix/valid.bin, through the exact forward):

    chan     g = ma^T M_v mb             ma, mb: unit mean codes E[a^], E[b^]: the generic channel every input excites
    mean_w   sqrt(D0) <M_v, G>           G = E[a^ b^T]: the layer's average (bias-like) write on v's logit
    fro_p, s1_p                          M_v with the channel projected out: (I - ma ma^T) M_v (I - mb mb^T)

Files under runs/bilinear/atlas/: meta.npz (ids, token counts from valid.bin + 8 x 4M tokens of train.bin, python
counts from valid_python.bin, |u_v|, the code statistics), one .npy per field of shape (layers, tokens, ...) written
with open_memmap layer by layer (one layer's C and a chunk of 1024 tokens' M_v in memory), build.json (timings), and
summary.json: per token kind (special, whitespace, digits, punct, word, word_cap, subword, mixed, code = tokens over-
represented in the python sample) and per frequency decade the mean layer profile (push per layer over its sum, with
and without the channel), the strength, the channel share g^2 / |M|_F^2 and the mean write; the least / most written
tokens; per layer the top mean-write tokens and the Spearman correlations of push and mean write with log count;
group coherence of the top pairs (capitals, countries, number words, digits, months, weekdays, colors, python
keywords, pronouns): the mean pair similarity sim(v, w) = (a_v . a_w)(b_v . b_w) within the group vs random token pairs,
the share of each member's 10 nearest neighbours in its group, and the same groups' cosine of the directions u
themselves (M_v is linear in u_v, so neighbours partly inherit the embedding's similarity: the baseline).

`word` reads the stored atlas with mmap (no full model load: E, gf, the code projections and gains for labels):
the token's layer profile, per layer its push (with the channel out), channel share, mean write, the top 2 pairs with
the input-direction token labels (as `weights`), and the nearest tokens by pair similarity, each with its u-cosine.

A contrastive color-word versus fruit-word direction has a held-out prompt and causal ablation probe in
[bilinear_color_concept.md](bilinear_color_concept.md) (`python -m bilinear.color_concept`). It separates an actual
color-word continuation component from a misleading single-token ` orange` component driven by `bright`.

**Cost of a full atlas** (32768 tokens x 12 layers, measured on a 390-token, 2-layer smoke run on step_268556):
0.77 ms per token-layer (two batched 80 x 80 SVDs, numpy CPU), so ~5 minutes plus ~2 s of code statistics; peak
RSS 2.9 GB (the integer model's matrices; one layer's C and a 1024-token chunk at a time); disk ~270 MB (676 bytes per
token-layer, mostly the float16 pairs).

Smoke-run observations (390 tokens: the groups' tokens plus 300 random; layers 0 and 11; step_268556; to be redone on
the final checkpoint, these are not atlas-wide statistics):

- Strength follows frequency: Spearman(push, log count) 0.65 (layer 0) / 0.73 (layer 11); the layer-11 mean write
  (the bias-like average push) correlates 0.82 with log count, and its top tokens are the most frequent function
  words (" in", " for", " if", " it", " 1", " we"): that channel is a unigram prior. The least written tokens are
  rare junk (" =-=-=-...", "XXXXXXXX", byte fragments).
- The rank-1 channel itself holds little of each M_v: channel share 0.2% of the energy at both layers (a random rank-1
  direction: 1 / 6400 = 0.016%), and projecting it out leaves s_1 at 80% (layer 0) / 87% (layer 11) of its value.
  Earlier (validation) the targets' top pairs align with the mean code at cosine ~0.5: the channel is aligned with the
  top pairs but the top pairs are much more than it.
- Groups cohere at layer 11: within-group pair similarity 0.49 (colors) to 0.98 (digits) vs 0.025 for random pairs;
  digits and weekdays have all their 10 nearest neighbours (within the sample) in the group, capitals 58%, countries
  68%. The directions u already group (cosine 0.24 capitals to 0.78 digits vs 0.008 random), so the ratio within /
  random is similar in both (capitals: 30x in u, 26x in M at layer 11): the FFN's write structure mostly inherits the
  embedding's, it does not create new groupings. At layer 0 the groups are weaker (capitals 0.08, python 0.34).
- " Paris" at layer 11: nearest neighbours " Berlin" 0.81, " Italy" 0.73, " Vienna", " Rome", " London" (pair
  similarity; their u-cosines 0.26-0.46).

## Concept map

`concepts` (bilinear/concept.py) lists every dictionary under runs/ (tc/, dictionaries/, sae*/, transcoder*/: path,
kind, layer, the checkpoint in its config) and whether that checkpoint holds the same weights as CKPT; then, for the
dictionaries with one output direction per feature (sae/transcoder.py tc-mlp; tc-sparse / tc-dense units have none
and are skipped), per feature: the push of each layer's FFN along its unit decoder row, its usage and top activating
context on a text sample (the exact forward's FFN inputs encoded by lens/dictionaries.py's TCDictionary), and for the
most used: the logit tokens of its decoder row, M_u's top pair at its layer with input labels, and the reading side:
the features of the same transcoder whose reading directions gm * W_enc[:, g] align best with that pair's input
directions gm * (Wxy_half^T a_0). Baseline: the same push for 256 random unit directions.

What exists: no SAE or transcoder fits step_268556 (0 of 35 dictionaries). All 35 (runs/transcoder/tc: 8 tc-mlp, 17
tc-sparse, 10 tc-dense) were trained on runs/transcoder/ckpt, a copy of runs/mix-d768-l12/step_21972 (an earlier run
of the same architecture and tokenizer; its weights differ). The smoke run maps two of them on that checkpoint
(l0-mlp-m3264-k32, l11-mlp-m3264-k32; 4 windows = 508 positions, so "live" = used >= 3 times in that sample; 30 s):

- Writing side: for 98% of the live features the layer that writes them most is the transcoder's own (652 live at
  layer 0, 121 at layer 11), against 29% / 71% for random directions (layers 0 and 11 write more along any direction:
  mean push of random directions 28.6 at layer 0, 12-24 in between, 30.9 at layer 11). Own-layer push is 2.6x
  (layer 0) / 5.1x (layer 11) the other layers' mean. Expected for transcoders (they imitate that FFN), so this checks
  the method rather than discovering anything.
- Reading side: at layer 11, for 84% (a) / 94% (b) of the live features the best-aligned reading direction among the
  3264 features of the transcoder is the feature's own encoder (|cos| 0.71 / 0.70; chance 0.03%): the transcoder's
  feature reads what feeds M_u's top pair and writes what that pair writes. At layer 0: 13% / 12% (|cos| 0.38): layer
  0's pairs are read by several features.
- Labels are mixed: some features are readable from the weights (layer 11 f1921: logits " even", "digits", "1000",
  its pair reads "1", "0", "2" on both halves: a digit feature), most top pairs' token labels are not (byte fragments,
  formatting); the top context of the sample is often more telling than the embedding labels, which read layer 11's
  inputs as if they were token embeddings.

Caveats: the atlas is a property of the weights (the direct write along the token's logit direction, for unit codes);
how often a token's top pair is excited depends on the inputs. Strength in raw units grows with |u_v| (the
embedding's norm times gf); `push_per_unit` divides it out. The token kinds are string heuristics. The concept map's
usage comes from a few hundred positions (most features look dead at that size), and it is on a different checkpoint
than the atlas; rerun both on the final checkpoint (a transcoder of it needs training first).

Files (smoke runs): runs/bilinear/atlas-smoke/, runs/bilinear/concepts-smoke/ (one .npz / .json per dictionary and
concepts.json). Tests: tests/test_bilinear_atlas.py (tiny random hybrids and transcoders: every stored field against
direct SVDs, subsets against the full atlas, the summaries, the word query, the concept map, the CLI).

## Activation sparsity

`python -m bilinear sparsity` (bilinear/sparsity.py) zeroes pair activations before the cube and measures the cost.
Pair k = i F + j of a token is kept iff |xy_k| a_xy >= thr[l, k] (exact integers: |xy_k| a_xy is |a^_i b^_j| in units
of 2^-32 up to the int8 rounding), else xy_k = 0; thr is the per-pair quantile q over 4 calibration windows of 256
tokens (`weak`). A zeroed pair is a C column the decoder can skip, and the result is the dense cube of the zeroed codes
bit for bit. Other modes: `extreme` zeroes above the quantile, `topk` keeps the (1 - q) F^2 largest |xy| per token,
`code` zeroes the codes |c8| ac below their per-dimension quantile in each half (structured: whole rows / columns of
pairs). Measured on 32 held-out windows of 256 tokens of data/mix/valid.bin, the second half of 10 memorized passages
(the Constitution, Gettysburg, Hamlet, counting, the alphabet, weekdays, months, ...; `recite`, nats / token), and
capitals (53) / facts (44) as the choice of the highest summed log-prob (not modelbench's scoring). `--export Q` writes
the weak thresholds (int64 (NL, F^2) .npy) for a sparse decoder.

runs/mix-d768-l12-v3-decay100m/step_268556 (zero: the share of the pairs that are 0; 4.7 % are 0 without any
zeroing, from the codes' int8 rounding):

| mode | q | zero | loss | recite | capitals | facts |
|---|---|---:|---:|---:|---:|---:|
| dense | | 0.047 | 2.676 | 2.444 | 88.7 | 72.7 |
| weak | 0.5 | 0.502 | 2.683 | 2.470 | 88.7 | 70.5 |
| weak | 0.75 | 0.751 | 2.754 | 2.546 | 79.2 | 70.5 |
| weak | 0.9 | 0.898 | 3.121 | 3.259 | 45.3 | 54.5 |
| topk | 0.9 | 0.899 | 3.098 | 3.099 | 56.6 | 63.6 |
| topk | 0.95 | 0.949 | 4.171 | 4.554 | 32.1 | 45.5 |
| code | 0.5 | 0.754 | 2.799 | 2.738 | 73.6 | 72.7 |
| code | 0.75 | 0.937 | 4.080 | 4.747 | 30.2 | 47.7 |
| extreme | 0.95 | 0.098 | 4.181 | 4.021 | 34.0 | 52.3 |
| extreme | 0.99 | 0.061 | 2.885 | 2.754 | 69.8 | 70.5 |

- Half the pairs are free: zeroing the weakest 50 % costs 0.007 nats, 0.03 nats of recitation, one fact item.
- 75 % is not free: +0.078 nats, capitals 88.7 -> 79.2 (5 of 53 items), recitation +0.10. The claim from ReLU / GELU
  MLPs that ~75 % of the activations can go does not carry over; the triadic FFN's products are denser.
- The extreme activations carry recall: zeroing only the top 1 % (6.1 - 4.7 = 1.4 % of the pairs) costs 0.21 nats
  and 19 points of capitals, more than removing the weakest half; the top 5 % takes capitals to 34 % and doubles the
  recitation loss (counting 0.11 -> 1.4 nats / token).
- Structured zeroing (`code`, whole code dimensions) is worse than per-pair zeroing at the same share (75 %: +0.12
  vs +0.08 nats), so a decoder that skips rows / columns of pairs gains simplicity at a cost.

Files: runs/bilinear/sparsity/ (sparsity.json, sparsity.md, thr_weak_q0.5.npy, thr_weak_q0.75.npy). Tests:
tests/test_bilinear_sparsity.py (tiny random hybrid: no zeroing is the dense forward, all zeroed is the FFN removed,
the sparse sum over the kept C columns equals the dense product of the zeroed codes, the CLI and the export).
