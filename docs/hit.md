# Hierarchical Diffusion Transformer in integers

**Status: provisional.** Measured only at toy scale: 16×16 synthetic images, D 32, 3000 steps, 3 seeds, on a
4-core x86-64 CPU. The paper's claims (ImageNet 256, FID) are not tested here.

`examples/hit_int.tern` implements HiT from Wu, Wang, Guo, Wei, Kavraki, Mireshghallah and Wu, *Hierarchical
Diffusion Transformer for End-to-End Image Generation* (arXiv:2611.22962, 2026). It is a pixel-space diffusion
transformer with ternary weights, trained with integers only. `hit/intref.py` is its numpy spec, and the program
matches it bit for bit, interpreted and compiled (`tests/test_hit.py`).

```sh
uv run python -m tern.compiler examples/hit_int.tern --run -- steps=3000 every=500 neval=8 pred=1 mode=1 ppm=1
uv run python -m hit.intref steps=200 every=50 mode=1          # the spec (slower)
uv run --with jax python -m hit.gradcheck                      # the grouping backward against autodiff
uv run python -m tern examples/hit_summary.tern dir=runs/hit/main seeds=3
```

## The architecture

HiT's idea: let the generator learn a visual hierarchy instead of keeping one token per patch through the whole
network. After the first transformer blocks, related tokens are *grouped*. The deeper blocks process one token per
group, and *ungrouping* puts the result back at the token positions.

    patches -> NE encoder blocks -> group -> NM middle blocks on [class, time, groups] -> ungroup + skip -> ND decoder blocks -> head

- **Affinity.** Two ternary projections of the token features, each row normalized to unit length, give
  `S = ½(qᵢ·kⱼ + qⱼ·kᵢ)` (paper eq. 2).
- **Hard groups.** Average-linkage agglomerative clustering repeatedly merges the two clusters with the highest
  mean affinity. Merges whose mean affinity is at least τ are kept. Groups need not be connected in the image.
- **Soft weights.** Each token's mean affinity to each hard group goes through a softmax with temperature `T_r`,
  giving `A` (N × K, rows sum to 1). Pooling: `Z = Pᵀ H` with `P` the column-normalized `A`. Ungrouping:
  `H̃ = A·M(Z) + H·Wᵀ`, the skip `W` initialized to the identity (eq. 3). Gradients reach the projections through
  `A`, not through the hard partition.
- **Compression loss.** The H-Net ratio loss `1 + (f_h − ρ)(f_s − ρ)/(ρ(1 − ρ))`, where `f_h` is the actual
  retained fraction and `f_s` a soft one: each merge of the full tree replaced by `σ((s_m − τ)/T_b)` (eqs. 4, 11).
  τ is calibrated once, before training, to the target ratio r on noised training batches (A.3).
- **Diffusion** as in JiT: `x_t = t·x + (1 − t)·ε`, loss `MSE / max(1 − t, 0.05)²` (the velocity loss), Euler
  sampling. **Conditioning** by tokens only: a class token and a time token, no adaLN (A.4). They bypass grouping.

`mode=` selects the middle: `0` no grouping (every block at full resolution, the JiT-like baseline), `1` HiT's learned
grouping, `2` a fixed grid grouping (r consecutive tokens in raster order per group: the same compression, no
learning). Modes 0 and 2 run the same blocks; mode 1 adds the two affinity projections.

## In integers

There are no floats in the program. Every matrix is ternary (packed `ptrit`) and trained by the trit update; the
blocks, the norm (q8r: per-row power-of-two shift to int8), FiLM gains, the integer softmax and the `(int64,
exponent)` gradient pairs are `examples/lol_int.tern`'s (docs/lol.md), with bidirectional attention and a key mask
for the padded group slots.

| piece | integers |
|---|---|
| affinity | `a = q8r(H)`; `q = a W_qᵀ`; `qn = round(q·2⁷ / isqrt(q·q))`; `S = qn knᵀ + kn qnᵀ` (Q15 cosines, exact) |
| merge tree | means `floor(Σ_{U×V} S · 2⁸ / (\|U\|\|V\|))` (Q23), ties to the first pair in row-major order; merge = row and column a += row and column b of the (symmetric) sum matrix |
| hard groups | the prefix of merges with height ≥ τ (heights never increase); a group is labelled by its smallest token |
| soft weights | `e = floor(S·Mem / \|G\|)`, `A = isoftmax(e ≪ (TR + 1))` (Q15), `T_r = 2^-TR` |
| pool / ungroup | `Z = round(Aᵀ H / ΣA)`, `R = rshr(A·M(Z), 15)`, skip `(q8r(H) W_skᵀ) ≪ k` |
| merge sigmoids | `σ(rshr(s − τ, 7 − TB))` from `iexp` (Q16 in, Q15 out), `T_b = 2^-TB` |
| noise | Irwin–Hall: 4 uniforms from `rand32`, scaled to std 64 (pixels are ±64) |
| time | `t = j / NT`, `j` in 0..NT−1; loss weight `NT² / (NT − j)²` (Q8); Euler `x += round((x̂ − x)/(NT − j))` |

The backward of the grouping is new code: softmax, pooling and ungrouping, the normalization
(`dq = (2¹⁴ dqn − qn (qn·dqn)) / (2⁷ ‖q‖)`), the symmetric affinity, and the compression loss in the same loss units
as the diffusion loss (scaled by `B·P·2048`, P the pixels per image). `hit/gradcheck.py` builds the float twin with
the integer pass's partition, merge tree and shifts, and compares with JAX autodiff: cosine ≥ 0.9998 and norm ratio
within 0.3 % for both projections, the skip and H, for the soft-weight path and the compression path separately.

**Departures from the paper.**

- One grouping stage (the paper uses two 2× stages), on a 16×16 image of 8×8 patches of 2×2 pixels.
- Two grouping projections of width DG = 16, ternary, after a power-of-two norm (q8r) instead of a learned norm.
- ReLU FFN, power-of-two max norm, learned trit position table instead of SwiGLU, RMSNorm, RoPE.
- Time levels on a grid of NT = 16, uniform (JiT samples t from a logit-normal).
- The trit update instead of AdamW, no EMA of weights, no group guidance, no CFG.
- **`pred=1`, velocity prediction**: `x̂ = x_t + (1 − t)·F`, same loss. With the network predicting x directly
  (`pred=0`, JiT and HiT), the 1/(1−t)² weight is dominated by nearly clean inputs, where an int8 / ternary network
  must reproduce `x_t` almost exactly. At 1000 steps (mode 0, seed 1) x-prediction reached val loss 2.6–2.9, worse
  than the per-level linear shrink of the input (1.57). Velocity prediction reached 1.06 at 500 steps. All the runs
  below use `pred=1`.
- Synthetic data (below), not ImageNet.

## The data

Each 16×16 RGB image has a background of one of six palette colours (±64 per channel) and two objects of one class
(square, disc, triangle, cross) in other palette colours, at random positions and sizes (radius 2–5). The class is
the conditioning. Each patch's label (background, object 1, object 2: the most frequent pixel label) gives the
grouping **purity**: the share of tokens whose group's majority label is theirs. Sample quality is measured by the
**palette distance**: the mean, over the pixels of 16 samples (four per class), of the squared distance to the
nearest palette colour, per channel (0 for real images).

## Results

All runs: D 32, 4 heads, F 64, one encoder, two middle and one decoder block, r 2, B 16, NT 16, η 20000, γ 100,
`pred=1`, 3000 steps, seeds 1–3 (`hit/results/main/`). Validation is 128 fixed images (8 batches), the 16 time levels
spread evenly, with fixed noise; val loss and mse are the means of the evaluations at steps 2500 and 3000. Values are
×1000 (val loss: the weighted loss; mse: per pixel in units of the palette amplitude²), purity and groups (per token)
×1000, tokblocks the tokens processed per image summed over blocks (a compute proxy). Each cell has the mean in bold,
then the seeds 1, 2, 3.

| mode | val loss | mse | palette | groups | purity | tokblocks |
|---|---|---|---|---|---|---|
| no grouping (JiT-like) | **1077** (1052, 1105, 1075) | **415** (400, 426, 421) | **1139** (1083, 1210, 1124) | **1000** (1000, 1000, 1000) | **1000** (1000, 1000, 1000) | **264** (264, 264, 264) |
| learned grouping (HiT) | **1091** (1080, 1096, 1099) | **420** (415, 421, 424) | **1076** (1116, 1054, 1059) | **486** (435, 525, 498) | **819** (817, 808, 834) | **197** (191, 203, 199) |
| grid grouping | **1062** (1059, 1071, 1057) | **402** (398, 404, 406) | **1138** (1076, 1155, 1185) | **500** (500, 500, 500) | **916** (914, 918, 916) | **200** (200, 200, 200) |

References: predicting 0 gives val loss 25.3 and mse 1.000; the best linear shrink of the input per time level
(fitted on training batches) gives 1.572 and 0.531. Random pairs of tokens (32 groups of 2) have purity 0.801.

**Grouping saves a quarter of the token work for free here, but learning the groups does not help.** The fixed grid
grouping matches or beats the full-resolution baseline at 200 instead of 264 token-blocks per image (1.062 vs 1.077,
within the baseline's seed spread). The learned grouping, at about the same compression (0.49 of the tokens), is the
worst of the three: all three of its seeds (1.080–1.099) lie above all three grid seeds (1.057–1.071). The gap is
small (1.3 %), and the baseline's spread (1.052–1.105) covers both.

**No semantic grouping emerged.** The paper's headline behaviour, groups that follow objects and parts, does not
appear at this scale. The learned groups' purity is 0.81–0.83, about chance (random pairs: 0.801) and below the grid
(0.916, whose adjacent pairs mostly share a label). It does not rise during training (seed 1: 0.843 at step 500, 0.817
at step 3000; `hit/results/main/m1_s1/groups.png`: clean image, noisy input at t = 0.75, groups). The diffusion loss
reaches the affinity only through the soft weights, and at D 32 with one encoder block the features it groups are
dominated by the position table and the noise.

**The compression loss works.** From a threshold calibrated at initialization, the retained fraction stays near the
target 0.5 through training (0.435–0.525 at step 3000; the paper's mechanism, with the hard counts from τ and the
gradient from the merge sigmoids).

**None of the models generates shapes.** Their samples (`samples.png`) are patches of palette-ish colours with no
objects, for all three modes. The palette distance (1.06–1.14 ×1000, i.e. ~33 per channel) is not a useful quality
measure at this level, and its differences between modes are noise. The denoisers beat the linear reference by a
third on val loss, but not by enough to generate. So the comparison above is about denoising loss and compute, not
image quality.

**Cost.** The merge tree is N − 1 sequential merges of an N × N matrix per image: compiled on x86-64, a learned-
grouping step took about 2.5× a no-grouping step (0.3 vs 0.12 s alone), more than the blocks it saves. On this toy
the saved token-blocks (25 %) do not pay for the clustering; the paper's images have 256 tokens and much wider
blocks, where the balance differs.

**A larger model does not change this** (D 64, F 128, DG 32, 4000 steps, seed 1, `hit/results/big/`). Val loss at
the eight evaluations (every 500 steps, ×1000):

| mode | steps 500 … 4000 | palette |
|---|---|---|
| no grouping | 1070 1065 1081 1046 1148 1089 1058 1178 | 1252 |
| learned grouping | 1077 1049 1061 1074 1111 1070 1058 1070 | 1063 |
| grid grouping | 1056 1108 1043 1101 1077 1107 1064 1121 | 1136 |

Every mode reaches ~1.05–1.08 by step 500 and then moves only within the evaluation's noise (±5 %), at twice the
width as at D 32. Learned-grouping purity stays at chance (0.807 at step 4000), and the samples still have no shapes.
So the limit at this scale is the training setup (the trit update's rate, or the integer pipeline's precision at
the noisy end), not width. That is the next thing to fix before learned grouping can be judged: a base model that
keeps improving and generates.

## Making the base model generate

Follow-up work (`hit/results/disc/`, all mode 0, seed 1, no grouping) on why no model generates, and what fixes part
of it. Every finding is one seed at D 32 unless noted.

**Gaussian diffusion fails on nearly clean inputs.** `levels=1` prints the val loss per time level. The per-pixel
Bayes denoiser (it knows the six palette colours, but nothing about space) is 0.98 overall and ~0 at the last four
levels; the trained net (velocity prediction) beats it at mid levels, so it does use spatial structure, but is
1.0–1.2 at the nearly clean end. There the target needs x_t to ~1 unit, and the int8 activations and ternary
projections lose that. EDM preconditioning (`pred=2`), a smaller position scale (`emb=`), time added to every token
(`tadd=1`), a larger batch and other rates (η 5000–200000) do not fix it.

**So the generative objective changed to masked discrete diffusion** (`disc=1`; MaskGIT / MDLM). Pixels are palette
indices: inputs are a one-hot colour (or mask) per pixel, the head gives 6 logits per pixel, the loss is the
cross-entropy of the masked patches (weight NT / (NT − j), capped at `wcap`), and the sampler unmasks from all
masked over `nsteps` steps (most confident or random order, temperature 2^-st, or temperature 1 for the first
quarter then 1/4). This plays to the integer softmax and needs no fine precision. Grouping, the blocks and the
token conditioning are unchanged. Generation metrics: the share of adjacent pixel pairs of one colour (real images:
0.909) and colours per image (2.70).

| change (D 32, B 32 unless noted) | masked-pixel val accuracy | samples |
|---|---|---|
| B 16, 3000 steps | 0.612 | coherent background, scattered specks |
| B 32 | 0.645–0.671 | backgrounds of all colours, specks |
| `posfix=1` (2-D thermometer positions) | 0.643 | no change |
| `AS` 0 / 1 / 2 (softer attention) | 0.600–0.608 at 2000 steps | no change |
| **`alibi=262144`** (2-D ALiBi) | **0.717 at 2000 steps** | blobs, colours collapse onto two or three |
| ALiBi + `alpha` 0.5 / 0.25 / 0.125, η 8000 | 0.698–0.718 | no change |
| ALiBi + D 64, 8 blocks, F 256, 8000 steps | 0.701–0.714 | no change |

Before ALiBi, accuracy did not depend on how much was visible: the model predicted the image's majority colour
(global averaging attention). With ALiBi it in-paints from neighbours (accuracy rises from 0.70 to 0.87 with the
visible share). But every configuration then plateaus at ~0.71 by step 1000–2000, whatever the width, depth,
damping or rate, a little below a non-learned in-painter (each masked pixel takes the nearest visible pixel's
colour: 0.757 overall, 0.81–0.91 once anything is visible).

**Sampling.** With the best checkpoint (`hit/results/disc/ck/`), 64 one-token steps give smoother images with fewer
colours than 16 four-token steps on every setting. Confident order at temperature 1 matches real images' colour count (2.56 vs 2.70) but its images are
plain backgrounds with a few specks (`samples_ns64_confident_t0.png`); random order at 1/4 gives a few blobs. Objects,
20–40 % of a real image's pixels, are under 5 % of a sample's, and no recognizable square, disc, triangle or cross
appears.

### The integer hybrid's weights (`wq=1`)

The precision the Gaussian path lacked is the weights'. The integer hybrid's matrices are not ternary: an int16 master P
(|P| ≤ 32512) with a per-row Q32 scale e, the products reading the int8 copy rshr(P, 8) (real = P·e/2^40), trained by
its `srm` rule (normalized gradient, momentum 7/8 in int16 Q11, stochastic rounding, decoupled weight decay lr/10;
`examples/int_params.tern` `embed16m`, spec `tern/intref_params.py`; docs/integer_hybrid.md "Formats"). `wq=1` uses
them for every matrix, starting from the ternary model's trits exactly (P = t·2^14, e = 2^26); the model reads the real
weights in Q16, rshr(rshr(P, 8)·e, 16). The activations stay as they were (int8 at every norm, as the hybrid's).
`lr=` is the step in Q32 (default 2^25 ≈ 0.0078). Spec and program agree bit for bit (`tests/test_hit.py`).

| Gaussian, velocity prediction, D 32 unless noted | val loss | mse | palette distance |
|---|---|---|---|
| trits (the runs above) | 1.02–1.06 | 0.39–0.42 | 1050–1250 |
| per-pixel Bayes denoiser (reference) | 0.981 | 0.479 | |
| `wq=1`, 2000 steps | 0.632 | 0.305 | 371 |
| `wq=1`, ALiBi + posfix, 4000 steps | 0.518 | 0.266 | 220 |
| the same, `lr=2^26` | 0.541 | 0.274 | 286 |
| the same, D 64 F 128 | 0.468 | 0.248 | 183 |
| the same, 16000 steps, `sched=1` (warmup 5 %, cosine to 0.1) | **0.328** | **0.206** | 53 |
| the same, B 64 | 0.337 | 0.217 | **26** |
| the B 32 run continued to 40000 steps (schedule restarted, warmup 0) | 0.326 | 0.207 | 34 |

Continuing the B 32 run from its 16000-step checkpoint on a new 40000-step schedule (`hit/results/wq/ext40k`) bought
almost nothing: the restart near the peak lr cost about 6000 steps (val 0.392 at 20000) and the rest only got back to
0.326; the samples are still regions and blobs. More steps of this model won't make shapes. The 16000-step runs (`hit/results/wq/long64*`, checkpointed every 1000 steps with `ckpt=`) were still improving at
the end of the schedule; at B 64 most samples are one background with one or two blobs, the closest to the data so
far, but the blobs are irregular, not the classes' shapes. Per level at 16000 steps the nearly clean end (levels
12–15) is 0.04–0.21. At 4000 steps (D 64) it was 0.16–0.60 instead of 1.0–1.2, still above the per-pixel
Bayes denoiser's ~0 there; the model beats it at levels 1–11 (by up to 4×) and is just above it on pure noise. The samples (`hit/results/wq/ga64/samples.png`) are the most image-like
so far: large regions of palette colours with blobs, every background colour (no collapse). They still have more
regions than real images and no crisp square / disc / triangle / cross. On the discrete objective `wq=1` helps less
(masked accuracy 0.735 vs 0.718 with trits, ALiBi, 2000 steps). One seed each.

**Where it stands.** With the hybrid's weights the Gaussian model learns past every ternary configuration and its
samples are images of regions and blobs; objects with the classes' shapes do not appear yet. The ternary discrete
model stops at about the accuracy of nearest-neighbour fill.
Candidates not yet tried: a fixed local mixing layer (a convolution) beside attention; masking whole objects in
training; larger objects or fewer colours (simpler data); a classifier-free class signal at sampling.

### Grouping again, on the hybrid's weights

The comparison of "Results", rerun with `wq=1 pred=1 alibi=262144 posfix=1 sched=1 B=32`, D 32, 4000 steps, three
seeds (`hit/results/grp2`; `examples/hit_summary.tern dir=runs/hit/grp2 seeds=3`; values ×1000, val loss and mse the
mean of the last two evaluations):

| mode | val loss | mse | palette | groups | purity | tokblocks |
|---|---|---|---|---|---|---|
| no grouping (JiT-like) | **534** (508, 549, 547) | **265** (253, 274, 269) | **212** (197, 220, 220) | 1000 | 1000 | 264 |
| learned grouping (HiT) | **564** (555, 574, 564) | **267** (262, 271, 268) | **261** (260, 238, 287) | **449** (440, 462, 445) | **904** (900, 909, 905) | **193** |
| grid grouping | **613** (588, 628, 625) | **283** (276, 288, 287) | **356** (336, 363, 369) | 500 | 918 | 200 |

With the precise weights the result turns around. Learned grouping now beats the fixed 2×1 grid on every seed (val
loss 0.555–0.574 against 0.588–0.628, mse and sample palette distance likewise), while keeping fewer groups (0.45 of
the tokens against 0.50) and so fewer token-blocks. Its groups are no longer at chance: purity 0.90–0.91 (random
pairs 0.80, trits 0.81–0.83), close to the grid's 0.92 whose pairs are neighbours by construction. The group maps
(`hit/results/grp2/m1_s*/groups.png`, third column) show the paper's emergent behaviour at toy scale: the background
becomes one or a few large groups and each object (cross, triangle, square, disc) its own, outlines visible, with no
segmentation labels. Not grouping at all is still best on loss (0.534), as expected on 16×16 images where the
middle blocks at full resolution cost little; the paper's claim is about compute at a fixed quality, which this scale
can't test. Three seeds, one size.

## Bytes as a 2-D grid (`text=1`)

The same model on text: the lines of a file as a grid of 8 lines x 32 bytes (lines cut and padded with newlines), a
token = 4 bytes of a line, so the 8x8 token layout, the 2-D positions and ALiBi are the images'. Each byte goes in as
its 6 balanced trits of (byte - 128) plus a mask trit (no embedding table; docs/byte_level.md found the trit code as
good as a table) and comes out of a 256-way softmax; the objective is the masked discrete diffusion of `disc=1`. The
reported `bpb` is the discrete diffusion bound in bits per byte: per validation example the masked bytes'
cross-entropy x N / (masked tokens), summed over a batch whose levels are spread evenly (bytes within a token are
predicted independently, so it is a loose upper bound). Purity is measured against byte classes (whitespace and
control, word bytes, symbols; chance for two tokens of a window: 0.754).

Corpus: `examples/*.tern` concatenated (68 k lines of tern), training windows from the first 90 % of the lines,
validation from the rest. Reference points on the same validation grid: byte frequencies 4.33 bits per byte; xz over
the whole validation text 1.54 (far more context than 8 lines). 23 % of the grid is newline padding and 22 % spaces.

D 32, `wq=1 alibi=262144 posfix=1 sched=1 B=32`, 4000 steps, three seeds (`hit/results/text`, values x1000, the
mean of the last two evaluations):

| mode | bits per byte | masked-byte acc | groups | purity | tokblocks |
|---|---|---|---|---|---|
| no grouping | **3389** (3423, 3386, 3360) | **411** | 1000 | 1000 | 264 |
| learned grouping (HiT) | **3461** (3523, 3427, 3434) | 403 | 485 | 819 | 197 |
| grid grouping (neighbour pairs) | **3392** (3454, 3355, 3369) | 407 | 500 | 858 | 200 |

On text the image result does not repeat. Pairing horizontal neighbours costs nothing (3.392 vs 3.389 bits per byte
at 76 % of the token work), so text has tokens to spare, but the learned grouping is 0.07 bits per byte behind both
and its purity (0.79–0.84) stays below the grid's. What the groups follow is 2-D, though: in the group maps
(`groups 0:` in the logs, a letter per token under the text) the leading indentation of every line is one group and
the trailing padding of many lines another, columns across lines, while word tokens mostly stay alone. The samples
have the corpus's layout (indented lines, `let`, `=`, braces) but not its words, as expected of a model this size at
4000 steps. One corpus, one size; what might make learned grouping pay on text: a token of 1 byte (finer groups
can form words), longer runs, or code-aware purity labels (indent blocks, brackets) instead of byte classes.

## Prototype grouping after e-means (`mode=3`)

e-means (Bessa et al., Meta FAIR 2026, arXiv:2611.09501; read from its code in faiss 1.16.0, `faiss.contrib.e_means`)
is mini-batch k-means with a moving average per centroid, c <- c + (a n / N)(batch mean - c) with mass
N <- (1 - a) N + a n, and dead clusters revived by splitting busy ones. It clusters a dataset into a fixed k, not an
image into a varying number of groups, so here it trains *prototypes* instead: KP = 64 unit vectors in the grouping
projection's space, shared by all images; each token joins its nearest prototype, and an image's tokens with one
prototype form a group (the count varies with the image). The soft weights come from the cosines to the image's group
prototypes, so the projection trains by gradient; the prototypes move by the integer moving average (step 2^-4,
fixed: the features keep moving) and every 5 steps a prototype with less than a tenth of the mean mass is replaced by
a split of the heaviest (e-means draws donors at random by mass; here deterministically). One parallel assignment
instead of N - 1 sequential merges: at 256 tokens a step costs 1.75 s against 2.75 s with no grouping at all.

Images, the grouping rerun's recipe, three seeds (`hit/results/proto`; val loss x1000, mean of the last two
evaluations):

| grouping | val loss | palette distance | groups | purity | tokblocks |
|---|---|---|---|---|---|
| none | **534** (508, 549, 547) | **212** | 1000 | 1000 | 264 |
| prototypes (mode 3) | **555** (532, 570, 564) | 312 | **270** | 905 | **171** |
| learned, average linkage (mode 1) | 564 (555, 574, 564) | 261 | 449 | 904 | 193 |
| grid pairs (mode 2) | 613 (588, 628, 625) | 356 | 500 | 918 | 200 |

The prototypes match or beat the merge tree on every seed (by 0.023, 0.004, 0.000) with 40 % fewer groups (0.27 of
the tokens, chosen by the model, not by r) and the least token work of any mode, and beat the grid by 0.06 at half
its groups. Purity is the merge tree's (0.90), but the group maps (`groups.png`, third column) look different:
a prototype is a kind of patch shared across images, so an image's groups are scattered sets of similar patches, not
connected regions; objects show as groups only in places. Samples are a little worse than the merge tree's (palette
312 vs 261). Three seeds, one size; not grouping is still best on loss.

## Looping (`loop=R`)

The NM middle blocks run R times with shared weights, on the groups in the grouping modes (each pass about half a
full-resolution block), carrying the residual stream; the backward goes through every pass and the shared weights'
gradients sum. `loop=1` is the model above exactly.

Images, learned grouping, the grouping rerun's recipe (`mode=1 pred=1 wq=1 alibi=262144 posfix=1 sched=1 B=32`, D 32,
4000 steps), three seeds (`hit/results/loop`; val loss x1000, the mean of the last two evaluations):

| middle | val loss | palette distance | purity | tokblocks |
|---|---|---|---|---|
| NM 2, loop 1 (the grouping rerun) | **564** (555, 574, 564) | **261** | **904** | 193 |
| NM 2, loop 2 | 570 (572, 568, 572) | 277 | 887 | ~258 |
| NM 4, loop 1 (loop 2's compute, twice the middle weights) | 573 (584, 575, 562) | 274 | 873 | ~265 |
| NM 2, loop 3 | 581 (590, 601, 554) | 341 | 884 | ~328 |

More middle depth does not pay here, looped or not: loop 2 is level with loop 1 within the seeds (one win, two
losses) at a third more token work, loop 3 is worse, and the groups' purity drops a little with any deeper middle.
Looping is a hair ahead of distinct blocks at the same compute (570 vs 573, inside the seed spread), unlike the float
proxy of docs/infiloop.md where distinct layers won. At this size the middle's depth is not the bottleneck.

## Next steps

- A base denoiser that generates objects (above, "Where it stands"), and grouping at a size where the middle
  blocks' compute matters (larger images, compute-matched runs against no grouping).
- Two grouping stages, as in the paper, and a check that the affinity can see the image: group on features with
  less of the position table (the encoder output is dominated by it at D 32).
- The clustering is the cost: N − 1 sequential merges. Nearest-neighbour chains, or merging several mutually best
  pairs per round (exact for average linkage, which is reducible), would cut the rounds; on the GPU it needs
  deterministic rounds like `tern/std/ic_gpu.tern`'s.
- The exact replay matters for crowd training (docs/crowd_training.md): float agglomerative clustering is
  tie-sensitive and can flip groups across hardware. This one is plain integer arithmetic with fixed tie-breaking,
  checked identical between the interpreter and the compiled x86-64 build here; Metal, wasm and WebGPU are not
  tested yet.

## Files

- `examples/hit_int.tern`: the program (keys in its header). `ppm=1` writes the samples (`hit_samples.ppm`) and,
  for the grouping modes, the validation images, their noised inputs and the groups (`hit_groups.ppm`).
- `hit/intref.py`: the numpy spec, the same lines bit for bit (`python -m hit.intref key=value ...`).
- `hit/gradcheck.py`: the float twin of the grouping and the autodiff check.
- `examples/hit_summary.tern`: the table from the run logs.
- `hit/results/`: the logs and pictures behind the results.
- `tests/test_hit.py`: tern against the spec in four configurations, compiled against interpreted, the merge tree
  against a reference average linkage, the grouping's invariants, calibration, the data, the autodiff check.
