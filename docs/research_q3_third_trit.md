# Q3: does the third trit value earn its keep?

Four results in this repo suggest that −1 rarely pays. The hypothesis drawn from them: what "ternary" really buys
is the 0 (sparsity), and the sign is mostly spare. If that held, a ternary FFN could be a {0, 1} FFN. This note does
three things. (a) It re-reads the four results against their code and docs. (b) It runs ablations that separate
sign from sparsity in trained ternary-*weight* networks: an MLP on MNIST trained with the repo's latent-free rule
and with STE, and the FFN of a tiny char-level transformer. (c) It draws the consequences for a ternary FFN.

## Answer

**For codes and activations the hypothesis holds. For weights it does not.**

- **Codes and activations:** the sign is mostly spare (SAE codes, triadic codes, and here the MLP's hidden
  activations: trit and binary activations tie).
- **Weights:** in every trained ternary weight matrix here (MLP and transformer FFN), every row and every column
  uses both signs in near-equal amounts. The median minority-sign share is 0.43-0.48, and no row or column is
  one-sided.
  - Removing a unit's minority sign drops the MLP to chance (9-17%). Removing the same number of random nonzero
    weights leaves 48-76%.
  - In the LM it pushes the FFN to 3.34-3.36 nats, worse than unigram (3.31), against 2.50-2.51 for random removal.

The sign of a weight is cheap to *replace*, though. It is not cheap to *drop*.

- **Plain `{0, 1}` with no offset and no centring fails:**
  - MNIST: 78-85% against 95-97% (`rms` rows);
  - LM FFN: +0.19 nats, and 1.58× the width does not recover any of it.
- **A two-level alphabet only needs a per-output offset to stand in for the sign:** B x − c_j Σx, one extra
  reduction per token. Or the norm that follows can subtract the mean. `{−1, +1}` and "centred `{0, 1}`" are the same
  alphabet up to that offset.
- **At equal width**, ternary beats every 1-bit alphabet:
  - MNIST: by 0.3-2.2 points;
  - LM FFN: by 0.03-0.04 nats.

  Removing the zeros (`{−1, +1}`) and removing the sign (offset `{0, 1}`) cost about the same, so neither the zero
  nor the sign is "the" benefit.
- **At equal bits** (1-bit alphabets at log2(3) = 1.58× the width), sign-only or offset-{0, 1} comes within:
  - MNIST: 0.1-0.4 points of ternary under LayerNorm, and 0.4-1.3 under RMSNorm;
  - LM FFN: 0.012-0.019 nats, about one seed's spread.

So for weights, the third value is worth about what its bits cost, no more and no less. The hypothesis needs
restating for the FFN. What a layer needs is two levels plus a signed offset. A ternary FFN can keep ternary (best
per weight, slightly best per bit, and its zeros can be skipped). It can also go to 1 bit per weight with `{−1, +1}` or
`{0, 1}` minus a per-row offset, if it widens ~1.6×. It must not go to plain `{0, 1}`.

## (a) The four results, re-read

| result | what it actually ablates | sound? | is it about weights? |
|---|---|---|---|
| SAE: 82% of trit latents one-sided (docs/sae_interp.md) | the sign of a sparse **code** whose dictionary (decoder) is fp32 | yes, for reconstruction | no |
| Overmann's memory (triadic/README.md §1, §41) | the sign of **memory cells** and of hypervector **codes** | yes, but narrower than the paraphrase | no |
| HTM inhibitory synapses (docs/htm.md) | {0,1} vs {−1,0,1} **synapses** (weights) under a Hebbian rule | underpowered | yes, the only one |
| K/V cache, two trits (triadic/README.md §54) | 3 levels vs 9 levels of a signed **activation** | yes, but it is not a sign ablation | no |

**SAE.** The table and finding 2 of docs/sae_interp.md match the code. `sae/model.py` `levels`: the binary SAE's
code is the mask, so it is 0/1. The trit SAE's code is sign × mask. Both have the same m, the same k = 32 and an fp32
decoder. "One-sided" means the minor polarity carries < 5% of a latent's activations (`sae/interp.py` `coherence`).
- Binary at the same m reconstructs as well as trit (FVU 0.078 vs 0.080), and splicing either into the model costs
  about the same loss (+0.066 vs +0.062).
- 82% of trit latents are one-sided, and 92% of the two-sided ones pack two unrelated features.

The inference "the code's sign is spare" is sound. Caveats: one seed, 4M tokens, and per-unit autointerp is
*higher* for trit polarities (0.76 vs 0.70).

The result does not transfer to weights, and the mechanism shows why. A signed code with a free fp32 dictionary
only gains from the sign when two features are antipodal (d and −d). In superposition, features rarely are.
−1 · d_i is just one more direction, and an unused one. A weight matrix has no free dictionary behind it.

**Overmann's memory.**
- §1 (`sim.py`): signed hypervector codes and signed cells *lose* to binary at equal memory. Binary at n = 378 gets
  1.00 / 0.997 against 0.84 / 0.23 for trit cells at n = 300.
- §41 (`creating.py`): with positive-only writes, a trit cell stores exactly what a bit stores.
- When facts are revised, trit cells are no better than bit_clear, and writing −1 (inhibition) is *worse*. The
  winner is a 2-bit **counter** (magnitude), not the sign.
- The one place the third state does something a bit cannot is *exceptions* ("A → B unless C"). Writing −B on the
  context pairs lets c = 4 context bits override the default: 0.91 exact recall, against 0.00 for binary. That
  needs a single-pass read.

So "ternary helps only when something writes negatives" is accurate, but even then counters match it (int8 0.90).
The paraphrase is generous on one point: §41's revision experiment *does* write negatives and ternary still loses.
These are memory cells and codes. They are not trained weights.

**HTM.** HTM is the only one of the four that ablates a weight alphabet. `int` synapses are {0, +1} plus an
accumulator, and `ternary` synapses are {−1, 0, +1} (`htm/core.py`). The data in docs/htm.md:
- In the temporal memory (int / int vs int / ternary), the likelihood AUROC is 0.700 vs 0.757 (noise 0.02) and
  0.671 vs 0.714 (noise 0). The raw AUROC is 0.630 vs 0.603 and 0.626 vs 0.626.
- About a quarter of the ternary memory's synapses become vetoes (16,689 of 64,273).

The doc itself puts the run-to-run noise between HTM variants at ~0.1 AUROC. "Inhibitory synapses gave nothing"
should therefore read "**no gain detectable at a 0.1 noise floor**". The point estimates even lean towards ternary in
the temporal memory. The ternary *pooler* is worse at catching spikes (67-89% vs 100%). That is a real effect, but it
comes from its −1 synapses to inactive inputs making columns more selective. A Hebbian rule decides which synapses
go negative (only on false predictions), so this is not a test of whether gradient-trained weights need a sign.

**K/V cache.** §54 compares ternary K/V (3 levels, 1.58 bits) with **two balanced trits** (9 levels −4..4,
3.17 bits). Both arms are signed. The 0.13 of 0.14 recovered (val 2.904 → 2.770, full precision 2.765) shows that
3 *levels* are too few for K/V activations. It says nothing about whether the sign matters: there is no {0, 1} or
{−1, +1} arm, and K after RoPE is a signed quantity. "Precision mattered more than sign" is an extrapolation. The
measured statement is "3 levels are too few for attention activations". That is consistent with the activation
result below, where magnitude (ReLU) beats both trit and binary activations by ~1.7 points.

**Net of (a):** three of the four results concern codes, cells or activations. The fourth (HTM) concerns weights
but cannot resolve a 0.1 difference. None of them tests the sign of a gradient-trained weight. That is the gap the
ablations below fill.

## (b) Ablations: weights

### Setup

**MLP** (`evo/sign_ablation.py`). This is evo/ternary_evo.py's model: 784 → H → 10, no biases, no scales, ReLU,
each layer's pre-activations normalized per sample. MNIST, 6000 steps of batch 128, test accuracy over 10k images,
2 seeds (± is the spread). The weight alphabets:

| name | values | note |
|---|---|---|
| `tern` | {−1, 0, +1} | |
| `b01` | {0, +1} | sparsity, no sign |
| `b01c` | {0, +1} minus each output unit's mean | a per-channel negative offset: B x − c_j Σx; at density ½ this *is* ±½ |
| `pm1` | {−1, +1} | sign, no sparsity |

Two trainers:
- **`lf`**: the repo's latent-free rule (phase0/optim.py, evo/ternary_evo.py `LF`), clipped to each alphabet.
  `pm1` flips −1 ↔ +1 in one step.
- **`ste`**: fp32 latents with Adam. `@d` fixes the density by a top-k, which gives *matched sparsity*:
  `tern@0.5` and `b01@0.5` both have exactly half their weights nonzero.

Two normalizations:
- **`ln`** (the repo's MLP): subtract the mean over units, then divide by the std. A {0,1} layer followed by `ln`
  computes Σ_i x_i (B_ij − r_i), where r_i is the mean of input row i, so `ln` *gives b01 an offset for free*.
- **`rms`**: divide only. That is the situation of a transformer FFN's up-projection output, which goes straight
  into the activation.

**Matched bits:** the 1-bit alphabets get 1.58× the hidden units: H 32 → 51, 128 → 202.

### Results: equal width, matched sparsity, matched bits

Test accuracy in %, 2 seeds. "density" is the fraction of nonzero weights in layer 1.

| trainer, norm | H | tern | b01 | b01c | pm1 | b01c at 1.58×H | pm1 at 1.58×H |
|---|---|---|---|---|---|---|---|
| lf, ln | 32 | **95.59 ± 0.12** (d 0.73) | 93.69 ± 0.43 (d 0.50) | 93.37 ± 0.51 | 93.66 ± 0.22 | 95.47 ± 0.04 | 95.36 ± 0.08 |
| lf, ln | 128 | **97.15 ± 0.10** | 96.61 ± 0.20 | 96.50 ± 0.10 | 96.87 ± 0.04 | 96.72 ± 0.20 | 96.97 ± 0.04 |
| lf, rms | 32 | **94.98 ± 0.14** | *84.41 ± 0.12* (d 0.27) | 93.36 ± 0.54 | 92.98 ± 0.27 | 94.25 ± 0.59 | 93.68 ± 0.83 |
| lf, rms | 128 | **96.94 ± 0.27** | *84.95 ± 0.07* | 96.36 ± 0.03 | 95.35 ± 0.07 | 96.50 ± 0.11 | 95.91 ± 0.16 |

The same comparisons with STE at fixed density (matched sparsity):

| norm | H | float | tern (absmean) | tern@0.5 | b01@0.5 | b01c@0.5 | tern@0.25 | b01@0.25 | b01c@0.25 | pm1 | b01c@0.5 at 1.58×H | pm1 at 1.58×H |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ln | 32 | 94.87 | 91.92 | **93.36** | 92.22 | 91.48 | 92.08 | 91.43 | 91.09 | 92.55 | 92.89 | 93.75 (b01@0.5: 94.19) |
| ln | 128 | 96.62 | **96.16** | 95.70 | 95.53 | 95.43 | 95.43¹ | 94.73¹ | 94.95¹ | 95.59 | 95.64 | 95.96 |
| rms | 32 | 94.91 | **93.48** | 92.67 | *77.75* | 89.74 | 92.20 | *83.55* | 91.18 | 92.49 | 92.22 | 94.04 |
| rms | 128 | 96.56 | **96.23** | 96.07 | *80.16* | 95.49 | – | – | – | 95.81 | 95.72 | 95.94 |

¹ one seed. The STE spreads are ±0.0-0.6, except rms b01c@0.5 at H = 32 (±2.5).

- **Without an offset, `{0, 1}` fails.** With RMS normalization, plain b01 loses 10-18 points under both trainers.
  With nonnegative inputs (pixels, ReLU outputs), every pre-activation of a {0,1} layer is positive, so
  differences between inputs cannot be formed. The LF rule even drives b01 to density 0.27 (vs 0.50 under LN),
  because only removing weights can lower a unit relative to the others.
- **A per-channel offset restores almost all of it.** b01c is 0.6-2.2 points behind ternary at equal width (lf). Under
  LN the norm does the centring, and b01 ≈ b01c.
- **Matched sparsity, STE:** tern@d beats b01c@d by 0.3-2.9 points and b01@d (under LN) by 0.2-1.1 points.
- **Matched bits:** 1.58× wider 1-bit layers come within 0.1-0.2 points of ternary at H = 32 / 51 under LN
  (95.47 / 95.36 vs 95.59), and within 0.2-0.4 at H = 128 / 202 (96.72 / 96.97 vs 97.15). Under RMS the gap is
  0.4-1.3 (b01c 94.25 vs 94.98; 96.50 vs 96.94). With STE the wide 1-bit layers tie or beat ternary under LN
  (pm1 93.75 and b01 94.19 vs 93.36) and under RMS at H = 32 (pm1 94.04 vs 93.48). At H = 128 / 202 under RMS
  they are 0.3-0.5 behind (95.94 / 95.72 vs 96.23).
- **Sign vs zeros:** at equal width, dropping the zeros (pm1) and dropping the sign (b01c) cost about the same
  (lf: −1.9 / −2.2 at H 32 LN; −0.3 / −0.7 at H 128 LN; −1.6 / −0.6 at H 128 RMS). Neither one is the "real"
  benefit. The third value buys roughly what its extra 0.58 bit buys.

### Sign usage and knockouts in the trained ternary weights

Every trained ternary matrix above was measured in two ways: the minority sign's share of the nonzeros per output
unit (column) and per input (row), and post-hoc knockouts on the test set.

| run | median minority share, W1 columns / rows | one-sided (< 5%) units | base | drop minority sign, per unit | drop as many random nonzeros | −1 → 0 | −1 → 0, then centre |
|---|---|---|---|---|---|---|---|
| lf ln H32 | 0.478 / 0.434 | 0% | 95.6 | 13.8 | 67.5 | 79.7 | 84.6 |
| lf ln H128 | 0.477 / 0.466 | 0% | 97.1 | 11.9 | 69.8 | 75.2 | 86.1 |
| lf rms H32 | 0.467 / 0.426 | 0% | 95.0 | 9.8 | 62.6 | 14.7 | 83.5 |
| lf rms H128 | 0.455 / 0.438 | 0% | 96.9 | 10.2 | 75.5 | 25.6 | 86.7 |
| ste ln H128 | 0.482 / 0.463 | 0% | 96.2 | 15.1 | 47.7 | 80.2 | 62.1 |
| ste rms H128 | 0.481 / 0.462 | 0% | 96.2 | 17.4 | 53.6 | 16.4 | 68.9 |
| ste rms H32 tern@0.25 | 0.442 / 0.400 | 0% | 92.2 | 8.9 | 55.3 | 18.6 | 56.5 |

The weights are the opposite of the SAE codes. No unit is one-sided, and the minority sign holds ~45% of every
unit's nonzeros: as balanced as random signs. Deleting a unit's minority sign does far more damage than deleting
the same number of random weights (chance level vs 48-76%). The trained network depends on its −1s. Under RMS,
"−1 → 0" collapses the network (15-26%). Centring after the projection recovers much of the loss (84-87% for lf).
This is the post-hoc version of the b01c result: most of what the −1s do is a per-unit offset. The fine
structure still matters, which is why the 1.58× width is needed.

### Results: the FFN of a tiny language model

`evo/sign_ablation_lm.py`: a char-level transformer on tiny shakespeare (1.1 MB, 90/10 split). It has 2 layers,
d 128, 4 heads, context 64, pre-RMSNorm, and an FFN 128 → F → 128 with ReLU² (BitNet b1.58's). Training is 1500 steps
of 32 × 64 tokens with AdamW at 3e-3. Only the FFN's weights are quantized (STE, BitNet's absmean scale s = mean |W|);
embeddings, attention and the head are fp32. This is the setting the MLP's `rms` rows imitate. The up-projection's
output goes straight into ReLU², and the down-projection reads nonnegative inputs. Validation loss is in nats per
character, over 204,800 fixed positions. Seeds 0 / 1 where two are given; tern's two seeds differ by 0.015.

| FFN weights | F = 512 | F = 810 (1.58×: equal bits) |
|---|---|---|
| fp32 | 1.706 | |
| tern (absmean, density 0.65-0.67) | **1.765** (1.772 / 1.757) | |
| tern@0.5 | 1.775 | |
| pm1 {−1, +1} | 1.809 (1.813 / 1.804) | **1.777** (1.778 / 1.777) |
| b01o@0.25: {0, 1} − learned c_j, scale-matched | 1.799 (1.797 / 1.802) | 1.784 (1.785 / 1.783) |
| b01c@0.25: {0, 1} − row mean, scale-matched | 1.804 | 1.784 |
| b01c@0.5, scale-matched (≈ ±½, i.e. pm1) | 1.842 | |
| b01@0.5: plain {0, 1} | *1.956* (1.964 / 1.948) | *1.956* |
| b01c@0.25 / b01o@0.25 / b01c@0.5 without the scale match | 1.858 / 1.853 / 1.889 | 1.830 / 1.820 |

"Scale-matched" (`--offset-scale`) divides the offset alphabets by 2d(1−d), so that their mean |W| equals ternary's.
Without it they start at a smaller effective scale. With ReLU², that cost 0.03-0.06 nats, so the first runs
understated the offset alphabets. The MLP normalizes every layer and is immune to this.

- **Plain {0, 1} FFN weights are the failure case again:** +0.19 nats, and 1.58× the width does not help at all
  (1.956 at both widths). Without a sign or an offset, a wider layer has nothing new to express.
- **At equal width**, ternary beats every 1-bit alphabet by 0.03-0.04 nats. The sign-only alphabet (pm1) and the
  offset {0, 1} (b01o) are within 0.01 of each other.
- **At equal bits**, pm1 at 810 is 0.012 behind ternary and offset-{0, 1} 0.019 behind: within about one seed spread.
  The same picture as the MLP: the third value is worth about its bits.
- **Sign usage in the trained ternary FFN** (both seeds, all four matrices): the median minority share per output row
  is 0.46 and per input column 0.44-0.47, with 0 one-sided rows or columns. Knockouts on seed 0 / 1 (base
  1.772 / 1.757): dropping each row's minority sign gives 3.36 / 3.34 nats. Dropping as many random nonzeros gives
  2.51 / 2.50. −1 → 0 gives 3.89 / 4.04, and −1 → 0 then centring each row gives 2.80 / 3.00. Unigram entropy is
  ~3.3 nats, so dropping the minority sign is worse than knowing nothing but the letter frequencies.

## (b') Ablations: activations (codes)

The same MLP (lf, LN, H = 128, ternary weights) with the hidden activation as the variable:

| hidden activation | test % | activation density (test set) |
|---|---|---|
| ReLU (magnitude) | **97.04** (1 seed; 97.15 ± 0.10 over 2) | not measured |
| trit, ±1 at \|y\| > 0.5 | 95.31 ± 0.05 | 0.54 |
| binary {0, 1} at y > 0.5 | 95.31 (1 seed) | not measured (0.31 for y ~ N(0, 1)) |
| binary {0, 1} at y > −0.3 (density matched to trit) | 94.94 (1 seed) | not measured (0.62 for y ~ N(0, 1)) |

As with the SAE codes, binary activations do as well as trit activations; the sign of a code is spare here too.
This is so even though the trit units are not one-sided by the SAE criterion: the median minor share is 0.29 and
0.4% of units are below 5%. The network uses the negative activations, but the following layer can do without
them. The caveat is the same as for weights: layer 2's LN centres its input, which gives binary codes an offset
for free. Magnitude matters far more than sign. ReLU beats both 3-level and 2-level codes by ~1.7 points, the
same lesson as the K/V cache (3 levels too few).

## (c) What this means for a ternary FFN

1. **Keep signed weights, or replace the sign deliberately.** A plain {0, 1} FFN is the failure case. The
   up-projection's outputs feed ReLU² / SiLU directly, with no mean-centring norm in between, and the
   down-projection's inputs are nonnegative after ReLU. That is the `rms` row of the MLP tables (−10 to −18 points)
   and the b01 rows of the LM table (+0.19 nats, which widening does not fix).
2. **If 1 bit per weight is wanted, use `{−1, +1}` or an offset `{0, 1}`, and widen.** W = B − c_j·1 with
   B ∈ {0, 1} costs one Σx per token and one scalar per output row. It keeps an add-only, 1-bit-per-weight GEMM, and
   at density ½ it is exactly `{−½, +½}`.
   - Give it the same mean |W| as the ternary layer it replaces. Unmatched, it lost 0.03-0.06 nats.
   - Ternary quality needs ~1.58× the width (equal bits, ~1.58× the MACs). The LM result is within one seed spread
     (+0.012 for pm1, +0.019 for offset-{0, 1}).
   - In the LM, sparse offset-{0, 1} (d 0.25) and dense pm1 were equal at equal width, and pm1 was slightly better
     at equal bits. The zeros of a 1-bit alphabet buy nothing over the sign.
3. **Ternary remains the best alphabet per weight, and narrowly per bit.** At equal width it beats both 1-bit
   alphabets: by 0.3-2.2 points on MNIST, by 0.03-0.04 nats in the LM. At equal bits its lead is small: 0.1-1.3
   points, 0.01-0.02 nats. Its zeros (~30-35% of trained weights here) can also be skipped by sparse kernels. Packed
   2 bits per weight (as the repo packs trits) rather than 1.58, the per-bit comparison tilts slightly towards the
   1-bit alphabets.
4. **Codes and activations are where sign is spare.** In an FFN with ternary *activations* or codes (the triadic
   FFN's codes, SAE features), a {0, 1} code with a signed dictionary or a centring norm loses little.
   But activations want *levels* (K/V cache, ReLU vs trit), so if bits are spent there, spend them on magnitude.
5. **What transfers from the four results:** SAE → activation codes (yes); triadic memory → memory cells and
   codes (yes, and counters beat signs); HTM → weights (only as "no large effect", and under a Hebbian rule);
   K/V cache → activations need levels (yes, but it says nothing about sign). Nothing in them licenses dropping
   the sign of trained FFN weights. The weight-level evidence goes the other way: trained ternary weights are
   perfectly two-sided, and their minority sign is load-bearing.

## Caveats and what is not verified

- **Scale.** MNIST MLPs (H 32-202, 6000 steps, 2 seeds) and a 2-layer, d-128 char-level transformer on tiny
  shakespeare (1500 steps). These are not the repo's integer hybrid or a TinyStories model, and nothing here is
  converged. On a shared 4-core machine at load ~30, larger runs were not feasible.
- **Not tested:** the integer trainer (`examples/train_int_tensor.tern`, `trit_update.tern`); integer activations
  in the FFN; SwiGLU (its gate is a signed product, which may need the sign more or less); a learned offset under
  the LF rule (the MLP used the fixed column-mean offset); paired-neuron constructions beyond the observation that
  ternary = B⁺ − B⁻ is two {0, 1} layers at 2 bits.
- The LF hyper-parameters (γ 0.01, τ 0.05) were tuned for ternary in evo/; pm1 with τ 0.1 was sometimes better
  (96.52 vs 95.35 at rms H 128) and sometimes worse, so the 1-bit LF rows may be slightly under-tuned.
- The STE runs are under-trained relative to LF (float STE 94.9 at H 32 against LF ternary 95.6), so compare
  within a trainer.
- **LM:** one seed for several cells. The measured seed spread is 0.015 for ternary and ≤ 0.009 for the 1-bit
  alphabets, so the equal-bits gaps (0.012-0.019) are not resolved. The equal-width gaps (0.03-0.04) and the plain
  {0, 1} failure (0.19) are resolved. The MLP sweep is missing seed 1 of three STE cells (marked) and of the
  binary-activation runs. Seed 2 was not run.
- Bits are counted as log2(3) = 1.58 per trit (entropy-packed). Ternary's actual entropy at density 0.7 with
  balanced signs is ~1.58 bits, and a {0, 1} code at density 0.25 needs only 0.81 bits entropy-coded. Matching
  *entropy* instead of storage would favour the sparse 1-bit alphabets a little more.

## Reproduce

```sh
# raw results of this note: evo/results/sign_ablation_mlp.jsonl, evo/results/sign_ablation_lm.jsonl
# MNIST idx .gz files in DIR (git-ignored; e.g. a clone of github.com/fgnt/mnist)
sh evo/sign_ablation_sweep.sh DIR out.jsonl > cmds.txt     # 216 runs; run 2 at a time (each ~1-4 min unloaded)
python3 evo/sign_ablation.py --data DIR --trainer lf --alpha b01c --hidden 51 --norm rms --seed 0
python3 evo/sign_ablation.py --check                       # finite-difference check of both norms
# tiny shakespeare: data/tinyshakespeare/input.txt of github.com/karpathy/char-rnn
uv run --no-project --with torch --with numpy python evo/sign_ablation_lm.py --text input.txt --alpha tern --steps 1500
uv run --no-project --with torch --with numpy python evo/sign_ablation_lm.py --text input.txt --alpha b01o@0.25 \
    --offset-scale --ff 810 --steps 1500     # F 512 / 810, seeds 0 / 1: the table above (~8-15 min each, 1 thread)
```
