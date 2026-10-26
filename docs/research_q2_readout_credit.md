# Q2: should readout credit replace straight-through backprop for all-trit training?

**Short answer: no, not on this evidence.** Readout credit (`evo/boost_deep.py`, `examples/evo_boost_deep.tern`,
docs/neuroevolution.md rounds 7-9) beat integer straight-through backprop on MNIST at every depth, but that
lead did not carry over to the two new tests here:

- **Fashion-MNIST, same all-integer networks and settings:** backprop is ahead by 2.0 points at 1 layer
  and 2.7 at 3 layers, at equal tern wall clock (2 seeds). At a lower rate the order flips (readout credit
  +0.9 at η = 1,000, 1 seed, validation). Both methods do badly here (73-81%, against 86-87% for the float
  versions in round 8). The recipe does not transfer, and the comparison happens in a regime where
  neither method works well.
- **A first language-model test (next character, fixed-window all-trit MLP, 2 corpora):** at an equal
  number of updates they **tie** on the repository's docs (32.5% against 32.9% accuracy, 3.59 against 3.58
  bits per character, 2 seeds), and backprop is slightly ahead on wikitext-2 (36.7% against 37.7%, 3.14
  against 3.09 bpc, 1 seed). At equal numpy wall clock, backprop is clearly ahead (35.0%, 3.43 bpc),
  because a readout-credit step costs 3.2 times a backprop step at a 62-class output.
- **The finer accumulator (`acc 5`) matters far more than the choice of method**, for both methods:
  dropping to whole levels (`acc 0`) costs 7.0-7.4 points of accuracy and 0.5 bpc for both, while
  readout credit and backprop are within 0.4 points of each other.

**Update: on MNIST too, the lead was the baseline's.** The integer backprop baseline left out the
standardization's scale term (float `std_backward`'s y · mean(dy · y)). With it (`bpv 1`,
docs/neuroevolution.md round 9, "A fair baseline"), integer backprop beats readout credit at 1 / 3 / 5 layers:
96.16 / 97.01 / 96.51 against 95.70 / 96.32 / 95.96 (compiled tern, 180 s, 3 seeds). The Fashion-MNIST and LM
comparisons below used the old baseline.

So readout credit stays what docs/neuroevolution.md now says it is: the one competitive forward-only
method, the better trainer for the MNIST MLPs it was developed on, and not a demonstrated replacement for
straight-through backprop. Everything here is small (see "Scale caveats"), and the LM runs are far from
converged.

## What was run

All runs use the numpy specification `evo/boost_deep.py`, which is bit-identical to the tern program
(`tests/test_evo.py`). On this machine (a shared 4-core x86-64 container, load 20-30 from other agents,
one thread per run), compiled tern was not used for timing; step counts are matched instead.

Both arms share everything except the credit: trit weights, trit activations (|y| > 1/2 of the integer
standardized pre-activation), the integer hinge (margin M = nnz >> mshift), the integer latent-free trit
update (`tern/intref_update.py`, γ = 10, batch 128), the linear rate warmdown over the last 30%, and the
same initial trits per seed. **Accumulator:** `acc 5` (5 fractional bits in the int8 accumulator, merge
#25) for both arms in every table unless marked `acc 0` (whole levels −4…4, the 2-trit format).

`evo/boost_deep.py` now takes any input width and number of classes (`C`, default 10: the MNIST runs and
their bit-exactness tests are unchanged). `evo/boost_lm.py` is the LM driver.

## Fashion-MNIST, all-integer

`evo/boost_deep.py full --dataset fashion`, round 9's final setting (H = 256, B = 128, η = 10,000,
M = nnz/8, wd 30, `acc 5`), test set. Step counts are those compiled tern reached in 180 s on MNIST
(round 9's last table). Per-step cost depends only on the shapes, which are the same, so this is the
equal-tern-wall-clock comparison:

| trit layers | readout credit | steps | straight-through backprop | steps |
|---|---|---|---|---|
| 1 | 73.67 (72.85, 74.48) | 7,166 | **75.65** (75.76, 75.54) | 10,337 |
| 3 | 72.53 (72.19, 72.86) | 3,279 | **75.20** (74.33, 76.07) | 3,875 |

- Backprop leads on every seed and at both depths. That reverses MNIST, where readout credit led by 3.0 and
  1.0 points with the same settings.
- **Both are broken here.** Accuracy peaks at 76-77% early (step 500-2,500) and then drifts down for
  both methods. Float readout credit and float backprop reach 86.9% and 86.3% on the same task (round 8).
- **A lower rate helps both**, and the order depends on it. 1 layer, 3,000 steps, validation split, seed 0:

  | setting | readout credit | backprop |
  |---|---|---|
  | η = 10,000, M = nnz/8 (the MNIST setting; test set above) | 73.7 | 75.7 |
  | η = 2,500 | 79.38 | 79.34 |
  | η = 1,000 | **80.68** | 79.74 |
  | η = 10,000, M = nnz/4 | 77.60 | 73.52 |

  Both plateau near 80% from step 500 on.

The integer recipe was tuned on MNIST and does not transfer. Neither method is the cause (both stall), and
this round did not find the cause. Which method leads flips with the rate, by about a point either way. The candidates are the hinge with a margin proportional to the hidden
activity (the float runs use a softmax), and the unnormalized 0..127 inputs, whose large bright regions
on Fashion images feed a per-example offset through every column. Until that is fixed, the Fashion
comparison says only that readout credit's MNIST lead is not robust to a change of data at fixed
settings.

## A first language-model test

**Model.** A fixed-window MLP LM in the style of Bengio et al. (2003). The input is the one-hot code of the
previous 8 characters (8 × 62 integers in {0, 1}), and the target is the next character. That feeds 1 or 2
trit layers of 256 units and a trit output head over 62 classes: lower-cased letters, digits, whitespace,
common punctuation, and one class for everything else. It is the smallest sequence model both trainers run
unmodified. Readout credit gives every hidden layer its own 256 × 62 trit head. It has no recurrence or
attention, so it does **not** test credit through an attention block or a recurrent state.

**Data.**
- *docs:* the English Markdown of this repository (docs/*.md and the top-level *.md, excluding this
  findings file): 1.30 M characters, no download.
- *wikitext-2:* the first 2 MB of the raw text, 2.0 M characters. No TinyStories download was reachable
  from this container.

The last 10% of each corpus is held out. Its first half fits one softmax temperature on the integer logits,
the same procedure for both methods. Its second half reports the numbers: 20,000 windows, top-1 accuracy
and bits per character (bpc). Tuning used the fit half only.

**Tuning** (docs corpus, 2 layers, 1,000 steps, `acc 5`, seed 0; mshift ∈ {2, 3, 4} × η ∈ {5k, 10k, 20k}
for each method):

| method | best setting | val acc | val bpc | spread over the 9 settings |
|---|---|---|---|---|
| readout credit | M = nnz/8, η = 10,000 (round 9's) | 27.96 | 3.900 | 25.0-28.0 |
| backprop | M = nnz/8, η = 5,000 | 28.12 | 3.948 | 23.6-28.1 |

**Results.** Docs corpus, test half, 4,000 steps (512 k training windows, about 0.4 epochs):

| setting | readout credit acc / bpc | backprop acc / bpc | s/step (numpy, loaded machine) |
|---|---|---|---|
| 2 layers, `acc 5`, seeds 0, 1 | 32.46 / 3.612, 32.56 / 3.569 | 32.71 / 3.592, 33.13 / 3.572 | 0.31 / 0.098 |
| mean | 32.51 / 3.591 | **32.92 / 3.582** | |
| 2 layers, `acc 0`, seed 0 | 25.07 / 4.164 | 25.70 / 4.104 | |
| 1 layer, `acc 5`, seed 0 | 31.29 / 3.661 | 31.43 / 3.670 | 0.092 / 0.052 |
| 2 layers, backprop for 12,000 steps (≈ readout credit's 4,000-step time) | | **35.04 / 3.428** | |
| wikitext-2, 2 layers, `acc 5`, seed 0 | 36.68 / 3.138 | **37.68 / 3.092** | 0.25 / 0.070 |

Reference points on the same splits (add-0.1-smoothed n-gram counts over the whole training part):

| corpus | unigram | bigram | 3-gram | 4-gram |
|---|---|---|---|---|
| docs | 17.7 / 4.80 | 23.8 / 3.92 | 38.0 / 3.09 | 48.8 / 2.60 |
| wikitext-2 | 19.5 / 4.42 | 30.5 / 3.38 | 40.6 / 2.82 | 49.7 / 2.42 |

- **At equal updates the methods tie.** The bpc difference (0.009) is smaller than the seed spread (0.04
  for readout credit), and the accuracy difference (0.4) equals backprop's seed spread. Neither
  matches readout credit's MNIST lead. At 1 layer, readout credit has the lower bpc (3.661 against
  3.670), backprop the higher accuracy. On wikitext-2 (1 seed) backprop leads by 1.0 point and 0.05 bpc.
- **At equal numpy wall clock backprop wins**, by 2.5 points and 0.16 bpc. In tern on MNIST, a readout
  credit step was cheaper than a backprop step at depth. That does not carry over to a wide output: the
  per-layer credit work grows with the number of classes C (below).
- **The accumulator dominates.** `acc 0` costs readout credit 7.4 points and 0.55 bpc, and backprop 7.0
  points and 0.51 bpc (seed 0 against seed 0). The finer accumulator from merge #25 helps both methods, and it helps the LM far
  more than it helped MNIST.
- **Everything is undertrained.** After 4,000 steps both methods are still at the level of a bigram-to-
  trigram count model, and accuracy is still rising at every evaluation. The 12,000-step backprop run
  gained 2.1 points more. Whether the tie holds, or opens either way, near convergence is unverified.

## Cost of readout credit at a wide output

Per hidden layer and step, readout credit needs:
- its own head forward, B·H·C;
- the moves, about 2·B·H·C elementwise terms of the hinge (each move changes one trit, so the moved
  logits are z + Δt·R[j]);
- the head credit, 2·B·C² hinge terms;
- the head's gradient, H·B·C.

Straight-through backprop needs one output head (forward, gradient and transposed product, 3·B·H·C) and a
transposed product per layer. With C = 10 (MNIST), the per-layer head work is small next to the H × H
layers, and in tern readout credit was the cheaper step at depth. With C = 62 it is already a 1.8× (1
layer) to 3.2× (2 layers) slower step in numpy. For a real LM vocabulary (C = 32k, H = 1-2k), one head per
layer would cost more than the layer it trains (32k × H against about 12 H² for a transformer block), in
compute and in parameters. Readout credit would need a cheap head: a low-rank or shared readout, sampled
classes, or credit through a small auxiliary target. None of that is tested.

## Scale caveats

- MLPs only: 1-3 trit layers of 256 units, and a fixed context window of 8 characters. No attention, no
  recurrence, no transformer. The question "does stagewise credit reach through attention" is untouched.
- Seeds: 2 for the main LM and Fashion comparisons, 1 for the rest. Differences under about 0.5 points
  (LM) are inside the seed spread.
- LM runs are short: 4,000 steps, 0.4 epochs, under 1.3 M characters. Neither method is near convergence.
- Timings come from numpy on a heavily shared machine, so the wall-clock comparisons are only indicative.
  The tern step-cost ratio was measured on MNIST only (round 9).
- Settings: round 9's MNIST setting, with a 9-point sweep per method on the LM. Fashion was not retuned
  beyond one rate check.
- The integer backprop baseline is the one from round 9 (0/1 hinge subgradient, straight-through window
  |y| ≤ 3/2, errors shifted below 2²⁰). It sits 2.3-3.7 points below float backprop on MNIST, so a better
  integer straight-through gradient could move every comparison here toward backprop.

## Reproduce (bigger runs on the Mac)

```sh
# Fashion-MNIST (data/fashion/ *.gz), all-integer, test set; method bp for the baseline
OMP_NUM_THREADS=1 uv run python evo/boost_deep.py full --dataset fashion --layers 3 --hidden 256 --batch 128 \
    --eta 10000 --gamma 10 --mshift 3 --wd 30 --acc 5 --max-steps 3279 --seconds 100000 --seed 0 --method boost
# the same at a lower rate, validation split
OMP_NUM_THREADS=1 uv run python evo/boost_deep.py full --dataset fashion --layers 1 --hidden 256 --batch 128 \
    --eta 2500 --gamma 10 --mshift 3 --wd 30 --acc 5 --max-steps 3000 --seconds 100000 --val --method bp
# the LM test (docs corpus by default; --text FILE for any text, e.g. a TinyStories file under data/)
uv run python evo/boost_lm.py --baselines                       # n-gram reference numbers
OMP_NUM_THREADS=1 uv run python evo/boost_lm.py --method boost --layers 2 --max-steps 4000 --seed 0 --acc 5
OMP_NUM_THREADS=1 uv run python evo/boost_lm.py --method bp --eta 5000 --layers 2 --max-steps 4000 --seed 0 --acc 5
# the runs this note lacks: to convergence, more seeds, a real corpus
OMP_NUM_THREADS=1 uv run python evo/boost_lm.py --method boost --layers 2 --max-steps 50000 --eval-every 5000 \
    --text data/tinystories/TinyStories-valid.txt --seed 0          # and --method bp --eta 5000; seeds 0-2
uv run pytest -q tests/test_evo.py -k boost                    # bit-exactness and the many-class credit test
```

Results land in `runs/evo/lm_*.json` (LM) and `runs/evo/int-*-deep_*.json` (Fashion). The next steps that
would settle the question:
1. Find why the integer recipe stalls at about 80% on Fashion, for both methods.
2. Run the LM comparison to convergence, with 3 seeds, in compiled tern for honest step costs.
3. Give readout credit a cheap per-layer head before trying a real vocabulary.
4. Put it in front of attention: per-block credit from a shared readout, the stagewise form Noise uses for
   its GPT.
