# Ternary Golay output codes on MNIST

**Question.** Error-correcting output codes (Dietterich & Bakiri, 1995): give each class a
codeword, train one output per code symbol, and decode to the nearest codeword. Does a
classifier that predicts an 11-trit codeword of the ternary Golay [11,6,5]₃ code hold up better
under noise than a standard 10-way softmax? And if it does, is that because of the Golay code or
just because the codewords are well spaced?

**Answer, in short.** Codes help in one regime: **weight noise**. At σ = 2× each layer's weight
std, every ternary code keeps about 87–88% where one-hot drops to 76%. Under **input noise**
(Gaussian pixels, pixel dropout) and **post-training ternary quantization** they don't help:
one-hot is as good or better, by about 1.5 pp at heavy Gaussian input noise. **Golay never beats
a random unstructured code with the same min distance.** The matched random code (`rand3`) is
equal or slightly better everywhere. So the gains come from ECOC with spaced codewords, not from
the Golay structure. With only 10 of the 729 codewords in use, the linearity and perfectness
that make Golay decoding elegant have nothing to act on. The Golay code also isn't the best
source of 10 ternary codewords: no 10 Golay codewords are pairwise ≥ 7 apart, while random
unstructured codes reach min distance 7 easily (`best3`).

Script: [`ecoc/train_mnist.py`](../ecoc/train_mnist.py) (about 5.5 min for 5 seeds on a shared M-series
machine); codewords from [`ecoc/golay_codewords.tern`](../ecoc/golay_codewords.tern); exact
distance check in [`ecoc/golay_clique.py`](../ecoc/golay_clique.py). Raw results: `runs/ecoc/`
(git-ignored).

## Setup

- **Data**: MNIST from the standard idx files (`data/mnist/*.gz`, git-ignored), pixels scaled to
  [0, 1], with no augmentation and no normalisation. 60k train, 10k test.
- **Model**: an MLP 784 → 512 → 512 → head with ReLU. Every method gets the same body,
  initialisation (`mx.random.seed(seed)` before the layers are built, body first), data order,
  Adam (lr 1e-3), batch 128, 15 epochs and seed. Only the head and the loss differ.
- **Seeds**: 5 (0–4). Each seed also draws a fresh `rand3`, `best3` and `unif3` code, so their
  spread includes variation between codes. The tables give mean ± std over seeds. The difference
  table gives paired differences (same seed, same noise draw) as mean ± standard error.

| method | head | loss | code |
|---|---|---|---|
| `onehot` | 10 logits | softmax CE | — |
| `golay` | 33 logits = 11 three-way softmaxes | CE per trit, summed | 10 Golay codewords, max spacing |
| `rand3` | same | same | random unstructured 11-trit code, min distance matched to golay (6) |
| `best3` | same | same | random unstructured 11-trit code, best spacing found (min distance 7) |
| `unif3` | same | same | 10 uniformly random 11-trit words, no spacing constraint |
| `bin15` | 15 logits | sigmoid BCE per bit, summed | 10 words of the binary [15,4,8] simplex code |

**Decoding.**
- *hard*: argmax per symbol, then the nearest codeword by Hamming distance (the Golay decoder's
  regime). Ties are credited at their expected value under uniform random tie-breaking.
- *soft*: the codeword with the largest summed log-probability, Σⱼ log p(symbol cⱼ).
- For `onehot` both are plain argmax.

Nearest-of-10 decoding is maximum likelihood over the 10 classes. It is at least as good as
running the full 729-word syndrome decoder (which corrects ≤ 2 errors towards any codeword) and
then mapping to a class.

**Noise tests.** Each method sees the same noise draw.
- Gaussian pixel noise: add σ·N(0,1) to the [0,1] pixels, no clipping.
- Pixel dropout: zero each pixel with probability p.
- Weight noise: add σ·std(W)·N(0,1) to each weight matrix, including the head; biases are left
  alone. Accuracy is averaged over 5 draws.
- Ternary quantization: post-training absmean, W → clip(round(W/mean|W|), −1, 1)·mean|W|, per
  matrix. "all" quantizes l1, l2 and the head; "body" quantizes l1 and l2 and keeps the head
  float.
- Symbol flips: each hard-decided output symbol is replaced, with probability p, by a uniformly
  random *other* value. For one-hot the symbol is the predicted class. **This test favours codes
  by construction** (one-hot has no redundancy to absorb a flip), so it only checks that the
  decoders work and isn't evidence for the question. Binary codes have more symbols (15 vs 11),
  so at equal p they see more flips.

## The codewords

**Golay codewords: generated in tern, checked against Python.** `ecoc/golay_codewords.tern` is
the systematic cyclic encoder of `examples/algorithms/golay.tern`, with
g(x) = x⁵ + x⁴ − x³ + x² − 1. It prints all 3⁶ = 729 codewords. The training script runs it
under the interpreter and asserts that the output equals its own Python encoder, codeword for
codeword. The compiled binary gives the same output. The weight distribution is
A₀=1, A₅=132, A₆=132, A₈=330, A₉=110, A₁₁=24. Since the code is linear, the pairwise distances
are these same weights: 5, 6, 8, 9 and 11. **Distance 7 never occurs.**

**How far apart can 10 Golay codewords be?** The Plotkin bound for 10 words of 11 ternary
symbols caps the mean pairwise distance at 363/45 ≈ 8.07, so min distance 8 is the most one
could hope for. `ecoc/golay_clique.py` runs an exact branch-and-bound max-clique search on the
"distance ≥ 8" graph (WLOG through 0, by linearity). It finds that **at most 9 Golay codewords
are pairwise ≥ 8 apart**. Distance 7 is missing, so the best 10 have **min distance 6**. A
hill-climbing search maximises (min distance, −#pairs closer than 8, total distance) and finds a
set with only 3 pairs at distance 6. The other 42 pairs are at 8 or 9, and the total distance of
363 meets the Plotkin limit. Class i gets row i (trit 0 first, `+`/`0`/`-` = +1/0/−1):

```
class  codeword       distances to classes 0..9
  0   +000+-+----    0 8 8 8 9 8 8 6 8 8
  1   0++-0++++--    8 0 8 9 8 9 8 8 9 8
  2   0--+-+0--0-    8 8 0 8 8 8 9 8 8 9
  3   -0++0-00-+0    8 9 8 0 8 6 8 8 9 8
  4   0-0-+00+0+0    9 8 8 8 0 8 8 9 8 8
  5   --+0----++0    8 9 8 6 8 0 8 8 9 8
  6   -+0--0-0--+    8 8 9 8 8 8 0 8 8 6
  7   -0000++-00+    6 8 8 8 9 8 8 0 8 8
  8   ++-++--+00+    8 9 8 9 8 9 8 8 0 8
  9   +0---0+0+++    8 8 9 8 8 8 6 8 8 0
```

Hard decoding to the nearest of these 10 corrects any 2 trit errors, the same as the full Golay
code. On 3 of the 45 pairs, 3 errors can cause a tie.

**Controls** (histograms of the 45 pairwise distances, as distance: count):

| code | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|---|
| golay | 6:3 8:33 9:9 | same | same | same | same |
| rand3 | 6:2 7:3 8:34 9:4 10:2 | 6:4 7:3 8:26 9:11 10:1 | 6:5 7:1 8:30 9:5 10:3 11:1 | 6:3 7:2 8:29 9:11 | 6:3 7:3 8:31 9:7 10:1 |
| best3 | 7:10 8:28 9:4 10:3 | 7:11 8:23 9:11 | 7:10 8:25 9:9 10:1 | 7:8 8:29 9:7 10:1 | 7:8 8:27 9:9 10:1 |
| unif3 | min 4, mean 7.3 | min 3, mean 7.2 | min 3, mean 7.0 | min 3, mean 7.7 | min 3, mean 7.1 |
| bin15 | 8:45 (equidistant) | same | same | same | same |

`rand3` matches golay's min distance and is close on the rest. It has 2–5 pairs at 6 where
golay has 3, but also 1–3 pairs at 7, which golay can't have. `best3` beats golay's min distance.
`bin15` is optimal for binary: Plotkin gives min distance ≤ 8 for 10 words of 15 bits, and the
simplex code is equidistant at 8.

## Results

Accuracy %, mean ± std over 5 seeds.

| condition | onehot | golay hard | golay soft | rand3 hard | rand3 soft | best3 hard | best3 soft | unif3 hard | unif3 soft | bin15 hard | bin15 soft |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 98.05 ±0.23 | 98.25 ±0.21 | 98.25 ±0.23 | 98.28 ±0.06 | 98.29 ±0.06 | 98.22 ±0.24 | 98.21 ±0.24 | 98.05 ±0.14 | 98.11 ±0.11 | 98.19 ±0.16 | 98.21 ±0.12 |
| gauss_in 0.25 | 95.04 ±0.44 | 94.86 ±0.70 | 94.88 ±0.74 | 95.32 ±0.49 | 95.33 ±0.46 | 94.98 ±0.40 | 95.04 ±0.38 | 94.50 ±0.46 | 94.64 ±0.40 | 94.86 ±0.51 | 94.97 ±0.51 |
| gauss_in 0.5 | 80.41 ±1.45 | 79.52 ±0.87 | 79.59 ±0.94 | 80.27 ±0.95 | 80.39 ±0.99 | 79.63 ±1.07 | 79.72 ±1.00 | 78.65 ±1.45 | 78.95 ±1.46 | 79.18 ±0.67 | 79.32 ±0.70 |
| gauss_in 0.75 | 63.31 ±1.50 | 61.61 ±0.41 | 61.74 ±0.47 | 62.46 ±0.73 | 62.60 ±0.69 | 61.82 ±1.19 | 61.91 ±1.26 | 60.47 ±1.39 | 60.88 ±1.38 | 61.27 ±0.98 | 61.50 ±1.04 |
| gauss_in 1.0 | 49.58 ±1.16 | 48.01 ±0.76 | 48.10 ±0.82 | 48.77 ±0.43 | 48.86 ±0.45 | 48.06 ±1.55 | 48.18 ±1.54 | 47.29 ±1.96 | 47.52 ±1.85 | 47.41 ±1.17 | 47.61 ±1.23 |
| gauss_in 1.5 | 33.63 ±1.13 | 32.03 ±0.73 | 32.12 ±0.78 | 32.86 ±0.69 | 32.92 ±0.67 | 32.45 ±1.30 | 32.58 ±1.30 | 32.10 ±1.40 | 32.30 ±1.34 | 31.79 ±0.75 | 31.91 ±0.72 |
| drop_in 0.2 | 97.12 ±0.38 | 97.36 ±0.36 | 97.42 ±0.37 | 97.46 ±0.10 | 97.47 ±0.10 | 97.20 ±0.36 | 97.20 ±0.37 | 97.12 ±0.23 | 97.20 ±0.22 | 97.31 ±0.28 | 97.38 ±0.26 |
| drop_in 0.4 | 94.69 ±0.62 | 94.83 ±0.57 | 94.83 ±0.56 | 95.03 ±0.54 | 95.04 ±0.59 | 94.87 ±0.35 | 94.90 ±0.33 | 94.53 ±0.19 | 94.66 ±0.16 | 94.84 ±0.55 | 94.87 ±0.58 |
| drop_in 0.6 | 87.97 ±0.73 | 87.62 ±0.91 | 87.65 ±0.91 | 88.13 ±0.81 | 88.22 ±0.85 | 87.55 ±0.51 | 87.59 ±0.57 | 87.17 ±0.88 | 87.38 ±0.80 | 87.67 ±0.85 | 87.80 ±0.91 |
| drop_in 0.7 | 80.55 ±1.21 | 79.54 ±0.84 | 79.68 ±0.85 | 80.40 ±1.25 | 80.60 ±1.25 | 79.57 ±0.58 | 79.55 ±0.61 | 79.08 ±1.05 | 79.36 ±1.02 | 79.52 ±1.22 | 79.80 ±1.27 |
| drop_in 0.8 | 66.78 ±1.38 | 65.00 ±1.17 | 65.12 ±1.10 | 66.27 ±1.02 | 66.39 ±1.07 | 64.96 ±1.11 | 65.06 ±1.16 | 64.43 ±1.31 | 64.90 ±1.16 | 64.71 ±1.63 | 64.98 ±1.67 |
| weight 0.25 | 98.01 ±0.23 | 98.19 ±0.27 | 98.21 ±0.27 | 98.24 ±0.10 | 98.26 ±0.10 | 98.14 ±0.24 | 98.14 ±0.23 | 98.03 ±0.10 | 98.07 ±0.09 | 98.16 ±0.14 | 98.19 ±0.14 |
| weight 0.5 | 97.75 ±0.34 | 98.01 ±0.31 | 98.03 ±0.32 | 98.08 ±0.09 | 98.11 ±0.08 | 97.95 ±0.27 | 97.96 ±0.27 | 97.86 ±0.12 | 97.91 ±0.12 | 97.99 ±0.14 | 98.03 ±0.15 |
| weight 1.0 | 96.24 ±0.45 | 97.11 ±0.41 | 97.17 ±0.39 | 97.11 ±0.16 | 97.20 ±0.14 | 97.03 ±0.24 | 97.11 ±0.24 | 96.84 ±0.27 | 97.03 ±0.25 | 97.09 ±0.20 | 97.19 ±0.21 |
| weight 1.5 | 90.95 ±1.17 | 93.79 ±0.59 | 94.21 ±0.58 | 94.40 ±0.76 | 94.84 ±0.73 | 94.13 ±0.40 | 94.63 ±0.41 | 93.88 ±0.81 | 94.55 ±0.68 | 94.06 ±0.77 | 94.70 ±0.75 |
| weight 2.0 | 75.61 ±2.17 | 85.20 ±1.53 | 87.27 ±1.36 | 86.01 ±2.16 | 88.17 ±1.85 | 86.17 ±0.79 | 88.02 ±0.55 | 83.20 ±3.96 | 85.91 ±3.32 | 81.58 ±1.43 | 85.54 ±0.89 |
| weight 3.0 | 40.43 ±2.08 | 50.83 ±3.93 | 57.62 ±4.48 | 52.12 ±4.26 | 58.89 ±5.16 | 51.32 ±2.59 | 58.22 ±2.92 | 48.81 ±5.47 | 55.11 ±6.37 | 40.88 ±3.30 | 47.86 ±3.40 |
| ternary all | 90.82 ±3.08 | 88.61 ±3.28 | 88.58 ±3.25 | 90.31 ±0.68 | 90.27 ±0.71 | 89.32 ±1.80 | 89.42 ±1.81 | 89.05 ±1.45 | 89.46 ±1.44 | 89.10 ±1.87 | 89.22 ±1.78 |
| ternary body | 90.99 ±3.42 | 88.96 ±2.97 | 89.00 ±2.89 | 90.62 ±0.74 | 90.66 ±0.76 | 89.82 ±1.75 | 89.90 ±1.67 | 90.02 ±1.75 | 90.38 ±1.64 | 89.89 ±1.93 | 90.19 ±1.88 |
| flip 0.05 † | 93.06 ±0.16 | 98.22 ±0.23 | – | 98.26 ±0.06 | – | 98.19 ±0.24 | – | 97.86 ±0.09 | – | 98.01 ±0.15 | – |
| flip 0.1 † | 88.34 ±0.24 | 98.00 ±0.21 | – | 97.99 ±0.13 | – | 97.96 ±0.27 | – | 97.02 ±0.24 | – | 96.42 ±0.21 | – |
| flip 0.2 † | 78.51 ±0.36 | 94.65 ±0.25 | – | 94.51 ±0.18 | – | 94.69 ±0.32 | – | 91.42 ±0.49 | – | 82.14 ±0.36 | – |
| flip 0.3 † | 68.38 ±0.32 | 83.92 ±0.40 | – | 83.84 ±0.31 | – | 84.03 ±0.57 | – | 78.53 ±0.99 | – | 54.81 ±0.18 | – |

† Output-symbol flips favour codes by construction (see above). These rows only check that the
decoders work; they aren't evidence for the question.

**Paired differences**: golay soft (hard for flips) minus the other method (soft; hard for
flips), in percentage points, mean ± standard error over 5 seeds. Positive means Golay is better.

| condition | vs onehot | vs rand3 | vs best3 | vs unif3 | vs bin15 |
|---|---|---|---|---|---|
| clean | +0.20 ±0.07 | −0.04 ±0.11 | +0.05 ±0.19 | +0.14 ±0.14 | +0.04 ±0.13 |
| gauss_in 0.5 | −0.82 ±0.68 | −0.80 ±0.53 | −0.13 ±0.28 | +0.64 ±0.43 | +0.27 ±0.49 |
| gauss_in 1.0 | −1.48 ±0.52 | −0.76 ±0.29 | −0.08 ±0.53 | +0.57 ±0.53 | +0.49 ±0.62 |
| gauss_in 1.5 | −1.50 ±0.47 | −0.80 ±0.12 | −0.46 ±0.30 | −0.18 ±0.36 | +0.21 ±0.31 |
| drop_in 0.6 | −0.32 ±0.52 | −0.58 ±0.36 | +0.06 ±0.29 | +0.27 ±0.12 | −0.15 ±0.63 |
| drop_in 0.8 | −1.66 ±0.72 | −1.27 ±0.26 | +0.05 ±0.47 | +0.21 ±0.29 | +0.13 ±0.65 |
| weight 1.0 | +0.92 ±0.18 | −0.03 ±0.17 | +0.06 ±0.21 | +0.14 ±0.23 | −0.03 ±0.18 |
| weight 1.5 | +3.26 ±0.36 | −0.63 ±0.46 | −0.41 ±0.27 | −0.33 ±0.39 | −0.49 ±0.16 |
| weight 2.0 | **+11.66 ±0.99** | −0.90 ±0.88 | −0.75 ±0.67 | +1.36 ±1.66 | +1.73 ±0.84 |
| weight 3.0 | **+17.19 ±1.96** | −1.26 ±1.21 | −0.60 ±2.44 | +2.51 ±2.54 | +9.76 ±2.53 |
| ternary all | −2.24 ±1.88 | −1.69 ±1.31 | −0.84 ±1.64 | −0.88 ±1.67 | −0.64 ±1.32 |
| ternary body | −1.99 ±1.79 | −1.66 ±1.11 | −0.90 ±1.46 | −1.38 ±1.44 | −1.19 ±1.05 |
| flip 0.2 † | +16.15 ±0.21 | +0.14 ±0.06 | −0.04 ±0.24 | +3.23 ±0.13 | +12.51 ±0.19 |

The full difference table, with every level, is printed at the end of `runs/ecoc/log.txt`.

## Reading the results

- **Clean accuracy.** All methods are within 0.25 pp of each other (98.05–98.29%).
  Golay is 0.2 pp above one-hot (paired +0.20 ± 0.07): a small, consistent gain of the kind
  ECOC often gives. It matches `rand3`, so it isn't specific to Golay.
- **Weight noise.** This is the one clear win for ECOC. At σ = 2× the weight std, one-hot falls
  to 75.6%, while golay/rand3/best3 with soft decoding hold 87–88%. At 3×, it is 40% vs 57–59%.
  The binary code gets the same benefit up to 2× but collapses at 3× to one-hot's level (soft
  47.9%). Golay vs rand3 is −0.9 ± 0.9 and −1.3 ± 1.2 pp: no Golay advantage. Even the unspaced
  `unif3` gets most of the gain, so most of it comes from spreading each class over 11
  redundant three-way outputs, with codeword spacing a smaller second factor.
- **Input noise** (Gaussian, dropout). Codes don't help, and at heavy noise they hurt
  slightly: one-hot leads golay by about 1.5 pp at σ ≥ 0.75 and at 80% dropout. Input noise
  shifts the shared features, so every output symbol moves the same way. The symbol errors are
  correlated, which breaks the independent-errors assumption that makes error correction work.
  `rand3` is consistently a little better than golay here (−0.8 pp, 1.5–6 s.e.). That is likely
  code-specific variation (which digit pairs get the distance-6 slots), not structure; `best3`
  ties golay.
- **Ternary quantization (post-training absmean).** No method is reliably better. Seed-to-seed
  variance is 1–3 pp, and every paired difference is within about 1.5 s.e. If anything, one-hot
  and `rand3` lead golay slightly. Keeping the head in float ("body") changes little.
- **Hard vs soft decoding.** Soft is never worse. The gap is 0.0–0.2 pp on clean and input-noise
  conditions, and it grows under heavy weight noise (golay 85.2 → 87.3 at 2×, 50.8 → 57.6 at 3×;
  bin15 81.6 → 85.5 at 2×). In the hard-decision regime the Golay decoder works in, the code
  loses information that soft decoding keeps.
- **Symbol flips** (†, favours codes by construction). This behaves as coding theory predicts.
  Golay, rand3 and best3 are identical: the nearest of 10 codewords, at min distance 6–7,
  corrects 2 trit errors either way. `unif3` (min distance 3–4) is worse, and bin15 suffers
  from having 15 symbols to flip.

## Conclusion

- **Does Golay beat one-hot?** Under weight noise, clearly: +3 pp at 1.5×, +12 pp at 2×, +17 pp
  at 3× std, at equal clean accuracy (+0.2 pp). Under input noise and post-training ternary
  quantization, no: one-hot is equal or slightly better (by up to ~1.5 pp at heavy input noise).
- **Does Golay beat random codes with the same spacing?** No. A random unstructured code with
  the same min distance (6) is equal or slightly better in every condition, and the
  best-spaced random code (min distance 7) ties it.
- **What drives the effect?** Any ECOC head with well-spaced ternary codewords and soft
  decoding gives the weight-noise robustness. Golay structure adds nothing: with 10 classes,
  decoding is nearest-of-10, which uses only the pairwise distances, and the Golay code's
  linearity and perfect syndrome table go unused.
- **Is Golay even a good source of 10 codewords?** Not especially. Because distance 7 is
  missing from the code, its best 10-subset has min distance 6, while unstructured codes reach 7.
  Golay codewords would only be an advantage with many classes (hundreds, up to 729), where
  algebraic syndrome decoding replaces an infeasible nearest-codeword search.

**Caveats.** This is a small MLP on MNIST, with one budget (15 epochs) and 5 seeds. The code
heads have more output units (33 or 15 vs 10), so part of the weight-noise robustness may come
from a wider, redundant head rather than from coding; `unif3` getting most of the gain points
that way. Weight noise is scaled per matrix and includes the head. No calibration or temperature
tuning was done for any method.
