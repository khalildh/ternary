# Triadic memory with sparse ternary hypervectors

Numpy simulations of Peter Overmann's Triadic Memory
(https://github.com/PeterOvermann/TriadicMemory, MIT), asking whether sparse **ternary**
hypervectors (p active positions, each ±1) work in place of binary SDRs, and whether the
memory can generalize. Python only, no tern code yet. Every run is capped (`perl -e 'alarm N'`)
and fits in a few hundred MB.

```sh
uv run --no-project --with numpy python triadic/sim.py 300 10 60000 10000,27000,45000,60000
uv run --no-project --with numpy python triadic/structured.py 0,2,4,6,8 10 50     # countries, relations
uv run --no-project --with numpy python triadic/structured_clip.py 0,2,4,6,8 10 50
uv run --no-project --with numpy python triadic/delta.py 2,4,6 4 plain,delta,qdelta
uv run --no-project --with numpy python triadic/delta.py 2,4,6 4 sr,trit 3
uv run --no-project --with numpy python triadic/delta.py 2,4,6 4 delta,plain+delta
uv run --no-project --with numpy python triadic/delta.py 2,4,6 4 trit-s,trit9,trit9-s,srq,srsparse
uv run --no-project --with numpy python triadic/stream.py 2,4 3 plain     # or delta; a 4th arg = tiny smoke run
uv run --no-project --with numpy python triadic/twohop.py 400,800,1600,3200 10 2,3 30 0   # multi-hop, 20 s
uv run --no-project --with jax --with optax --with numpy python triadic/reason.py --arch attn-tri --cot   # two-hop task
uv run python triadic/lm_trigram.py 1e6          # needs data/ (symlink) and MLX for the checkpoint
uv run python -m triadic.train_memory --mixer delta --tokens 1e5   # attn | delta | delta-tern
```

Logs of the runs below: `results/`. Everything is one seed, 300 queries per cell: treat
differences under ~0.05 as noise.

## The memory

A cube C of n³ cells. Writing a triple (x, y, z) touches the p³ cells (i, j, k) with i, j, k
active in x, y, z. Reading z from (x, y) sums the p² rows C[i, j, :] (weighted by the signs of
x and y for ternary codes) and keeps the p positions of largest magnitude (for ternary, with
their signs). Variants:

| name | cell | write |
|---|---|---|
| binary | 1 bit | OR (the C reference) |
| ternary counter | int | C += x⊗y⊗z (sign product) |
| ternary trit cell | (p, n) bit pair | set the p or n bit; (1,1) = conflict, reads as 0 |

## 1. Capacity with random codes (`sim.py`)

Exact recall (positions and signs), clean queries and queries with 2 of the p bits of x
replaced:

| n, p | triples | noise | binary | counter | trit cell |
|---|---|---|---|---|---|
| 300, 10 | 45k | 0 | 1.00 | 1.00 | 1.00 |
| 300, 10 | 45k | 2 | 0.59 | 0.98 | 0.84 |
| 300, 10 | 60k | 2 | 0.03 | 0.87 | 0.23 |
| 200, 5 | 64k | 0 | 1.00 | 0.87 | 0.78 |
| 200, 5 | 100k | 0 | 0.50 | 0.38 | 0.14 |

**At equal memory, binary wins.** The trit cube costs 2 bits/cell; binary with n = 378 has the
memory of trits with n = 300 and scored 1.00 / 0.997 (noisy, 45k / 60k) against 0.84 / 0.23.
More dimensions beat the p extra sign bits per vector. Counters (8+ bits/cell) are the most
noise-robust per dimension but far worse per byte.

What ternary does give: counters make the memory **linear** (C = Σ x⊗y⊗z), so a triple is
deleted exactly by writing it with z negated. OR-based binary cannot forget. (That needs
counters, not ternary; signs only make forgetting the same operation as writing and keep the
cells centered on 0.)

## 2. Generalization with structured codes (`structured.py`, `structured_clip.py`)

City codes: s bits (positions and signs) shared by all cities of a country + p − s identity
bits. n = 300, p = 10, 10 countries × 20 cities, 5 per country held out (no facts stored).
50 country-level relations (value shared by the country) and 50 city-level ones (unique
value per city); 15,000 triples. Exact recall:

| s | held-out city → country fact: counter / clipped / binary | stored city → own fact: counter / clipped / binary |
|---|---|---|
| 0 | 0.00 / 0.00 / 0.00 | 0.77 / 0.93 / 1.00 |
| 2 | 0.98 / 0.02 / 0.00 | 0.00 / 0.65 / 1.00 |
| 4 | 1.00 / 0.26 / 0.06 | 0.00 / 0.13 / 0.99 |
| 6 | 1.00 / 0.60 / 0.16 | 0.00 / 0.00 / 0.97 |
| 8 | 1.00 / 0.88 / 0.56 | 0.00 / 0.00 / 0.69 |

("clipped" = counter cells reduced to their sign, i.e. trit cells.)

- Counters **generalize** (2 shared bits of 10 → 98% of unseen cities answered exactly), because
  a read is a vote Σₘ (x·xₘ)(y·yₘ) zₘ weighted by code overlap. The similarity is in the codes
  (hand-built here); the memory only propagates it.
- But each country fact is written 15× and its coherent leakage (up to ~140) drowns a city's
  own fact (signal p² = 100): own-fact recall goes to 0. Binary is the opposite (OR does not
  count repetitions): facts survive, no generalization. Clipping is a dial between the two.
- **Relation reuse caps capacity.** All facts of one relation write into the same p planes, an
  n×n memory with capacity ~(n/p)² ≈ 900. With 50 countries and 10 + 10 relations (750 facts
  per relation) even random codes (s = 0) recalled only 1% of own facts exactly (counter).

## 3. Delta-rule writes (`delta.py`)

C += x⊗y⊗(z − r/p²): write only the error of the memory's current estimate. This is SGD
on the squared read error (the correction is the negative gradient w.r.t. C), the rule of
DeltaNet-style linear attention. Same setup as section 2.

| s | rule, passes | held-out → country | stored → country | stored → own |
|---|---|---|---|---|
| 2 | plain | 0.84 | 0.93 | 0.00 |
| 2 | delta, 1 | 0.88 | 0.99 | 0.61 |
| 2 | delta, 4 | 0.86 | 1.00 | **1.00** |
| 4 | plain | 1.00 | 1.00 | 0.00 |
| 4 | delta, 1 | 1.00 | 1.00 | 0.21 |
| 4 | delta, 4 | **1.00** | 1.00 | **1.00** |
| 6 | delta, 4 | 1.00 | 1.00 | 0.79 |

Four passes give generalization and exact memorization in one memory. The integer variant
with a round-to-nearest estimate (`qdelta`) writes little for facts the memory already
predicts (country-fact write mass 30k at s = 2, 10k at s = 6, vs 75k for plain), confirming
the mechanism, but stagnates (0.77 / 0.37 / 0.13 own facts at s = 2 / 4 / 6 after 4 passes),
as `docs/rounding.md` found for round-to-nearest in the trainers.

## 4. The repo's integer rules as the memory's optimizer (`delta.py sr,trit`)

4 passes, exact recall:

| s | rule | held-out → country | stored → own |
|---|---|---|---|
| 2 | float delta | 0.86 | 1.00 |
| 2 | sr | 0.12 | 0.83 |
| 2 | trit (η = 3) | 0.02 | 0.99 |
| 4 | float delta | 1.00 | 1.00 |
| 4 | sr | 0.58 | 0.67 |
| 4 | trit | 0.52 | 0.91 |
| 6 | float delta | 1.00 | 0.79 |
| 6 | sr | 0.82 | 0.29 |
| 6 | trit | 1.00 | 0.36 |

- **trit** (trit cells + the latent-free 2-trit accumulator of `docs/integer_update.md`):
  memorizes well, generalizes only with large overlap. A ±1 cell cannot record that 15 siblings
  pushed it the same way; the numbers track the "clipped" column of section 2. It also has not
  settled (~4M flips in the last pass; no γ decay or η schedule was used).
- **sr** (integer cells, stochastic rounding of the correction at lr = 1): every write rounds
  tiny corrections at all p²·n cells into random ±1 kicks (~28M per pass), noise that buries the
  generalization signal. Not a fair test of the repo's rule, which uses small normalized steps.

## 5. Store now, consolidate later (`delta.py plain+delta`)

Pass 1 plain writes, passes 2–4 delta, against delta from scratch (same codes, 4 passes):

| s | rule | held-out → country | stored → country | stored → own |
|---|---|---|---|---|
| 2 | delta | 0.88 | 1.00 | 1.00 |
| 2 | plain+delta | 0.86 | 1.00 | 1.00 |
| 4 | delta | 0.98 | 1.00 | 0.99 |
| 4 | plain+delta | 0.96 | 0.95 | 0.99 |
| 6 | delta | 1.00 | 1.00 | 0.63 |
| 6 | plain+delta | 1.00 | 0.90 | 0.67 |

Equivalent within noise, so a one-shot plain write costs nothing once consolidated (stored → country
at s = 4–6 is slightly behind: one delta pass fewer). Float delta at s = 6 gave 0.79 in section 3
and 0.63 here: run-to-run noise at s = 6 is large.

## 6. Streaming (`stream.py`)

Half the facts are written plainly and consolidated with 3 delta replay passes (A); the other
half then arrives and is written online without replay (B); then everything is replayed (C).
Own-fact exact recall:

| s | phase | old facts | new facts | held-out |
|---|---|---|---|---|
| 2 | A: after replay | 1.00 | — | 0.80 |
| 2 | B: new written plainly | 0.25 | 0.12 | 0.84 |
| 2 | B: new written with one delta write each | 0.76 | 0.81 | 0.88 |
| 2 | C: replay all | 1.00 | 1.00 | 0.88 |
| 4 | A: after replay | 1.00 | — | 0.98 |
| 4 | B: new written plainly | 0.00 | 0.00 | 0.98 |
| 4 | B: new written with one delta write each | 0.33 | 0.31 | 0.98 |
| 4 | C: replay all | 1.00 | 1.00 | 1.00 |

- Plain online writes **damage the consolidated facts** (1.00 → 0.25 at s = 2, → 0.00 at s = 4):
  a plain write adds the full x⊗y⊗z, including the parts the memory already predicts, which
  re-creates the interference that replay removed.
- Online delta writes are much gentler and make the new facts partly available at once.
- Replay of everything restores both halves to 1.00. Generalization is unaffected throughout.
- So the design is: delta writes online, a log of the facts, periodic replay.

## 7. Fixing the integer rules

4 passes, exact recall. Float delta for reference (section 3 / 5): 0.86–0.88 / 1.00 at s = 2,
0.98–1.00 / 0.99–1.00 at s = 4, 1.00 / 0.63–0.79 at s = 6.

| s | rule | held-out → country | stored → own | last-pass write mass country/own |
|---|---|---|---|---|
| 2 | trit (section 4) | 0.02 | 0.99 | |
| 2 | trit-s | 0.02 | 0.98 | 30k / 30k flips |
| 2 | trit9 | 0.44 | 1.00 | 10.1M / 10.8M |
| 2 | **trit9-s** | **0.82** | **0.99** | 4k / 80k |
| 2 | srq | 0.84 | 1.00 | 74M / 119M |
| 2 | srsparse | 0.72 | 1.00 | 29k / 30k |
| 4 | trit-s | 0.82 | 0.96 | |
| 4 | trit9 | 1.00 | 0.93 | |
| 4 | **trit9-s** | **1.00** | **0.98** | 2k / 117k |
| 4 | srq | 1.00 | 1.00 | |
| 4 | srsparse | 1.00 | 0.97 | 17k / 162k |
| 6 | trit-s | 1.00 | 0.80 | |
| 6 | trit9 | 1.00 | 0.41 | |
| 6 | **trit9-s** | **1.00** | **0.87** | 1k / 145k |
| 6 | srq | 1.00 | 0.72 | |
| 6 | srsparse | 1.00 | 0.50 | |

(stored → country ≥ 0.99 for all.)

- **trit9-s matches float delta**, and at s = 6 beats it (0.87 vs 0.63–0.79). It needs both fixes:
  range alone (trit9) still fails at s = 2 and s = 6 and keeps churning (~10M steps in the last
  pass); the schedule alone (trit-s) fixes s = 4 but not s = 2, where a ±1 cell cannot hold the
  prototype. With both, the last pass makes only ~0.1M steps: it has settled.
  State per cell: a 9-level cell and a 9-level accumulator, 2 × log2 9 ≈ 6.3 bits (one byte with
  two 2-trit fields), all-integer except the random numbers of SR.
- **srq** (fixed point, 8 steps per unit) also matches float delta, but it is just a finer
  counter: every write kicks most of its p²·n cells (~100M steps per pass).
- **srsparse** (correct only |error| > 0.5) is nearly as good with ~1000× fewer cell updates
  in the last pass, but weaker at s = 2 (0.72) and s = 6 (0.50).

## 8. A trigram language model on TinyStories (`lm_trigram.py`)

x = token t−2, y = token t−1, z = token t, plain counter writes, n = 256, p = 8. Prediction:
score_v = code_v · read(x, y), P_mem = softmax(β·score/|r| + α·log P_unigram), mixed with the
count bigram and unigram the same way the count trigram is (weights fit on 5k valid tokens).
Test: 50k valid tokens, split by whether the (t−2, t−1) context occurred in training. "Learned"
codes: the float embedding of `runs/lf-best-5m` (val 2.72), randomly projected to 256 dims,
standardized, top-8 magnitudes with signs (all 8192 distinct). Test loss:

| model | 100k tokens: all / unseen ctx | 1M tokens: all / unseen ctx |
|---|---|---|
| unigram counts | 5.88 / 5.67 | 5.82 / 5.75 |
| bigram counts | 4.30 / 4.98 | 3.85 / 4.75 |
| trigram counts | **4.17** / 5.14 | **3.54** / 5.15 |
| memory, random codes + bi/uni | 4.22 / 4.98 | 3.79 / 4.73 |
| memory, learned codes + bi/uni | 4.25 / 5.01 | 3.83 / 4.67 |
| memory, learned in / random out + bi/uni | 4.27 / **4.94** | 3.83 / **4.64** |

(Unseen contexts are 20% of the test tokens at 100k, 7% at 1M. Memory alone + unigram: top-1
0.19–0.23 vs 0.08 for unigram.)

- The memory carries real trigram information but loses to counts, and more so with data
  (0.05 behind at 100k, 0.25 at 1M; its mixture weight falls 0.20 → 0.10). 1M tokens is ~30×
  the rated (n/p)³ ≈ 33k random triples: it is saturated.
- Learned context codes give the best unseen-context loss (4.64 vs 4.75 bigram, 5.15 trigram):
  a small sign of generalization, but worse overall. Learned output codes blur the prediction.
- Decoding is a bottleneck: a 256-number read has to separate 8192 tokens. P ∝ max(score, 0)
  failed outright (mixture weight 0); a softmax over the scores works.

## 9. A trained delta-memory layer in place of attention (`train_memory.py`)

phase0's block (RMSNorm, SwiGLU MLP, tied embedding) with the attention layer replaced.
dim 192, 4 layers, 4 heads of 48, 3.3M params, float weights, AdamW lr 3e-3, batch 8 × 256,
**100k training tokens (49 steps)**, val loss on 16k valid tokens.

| mixer | seed 0 | seed 1 |
|---|---|---|
| attn (softmax attention, RoPE) | 5.82 | 5.75 |
| delta (DeltaNet-style: S ← S + β k (v − Sᵀk)ᵀ, o = Sᵀq) | **5.31** | **5.15** |
| delta-tern, p = 8 of 48 (sparse ternary q, k; STE) | 6.11 | 6.47 |
| delta-tern, p = 16 | 5.77 | 9.45 |
| delta-tern, p = 24 | 6.01 | 5.65 |

- At this tiny budget every model is barely past unigram (5.88 on the section 8 test slice;
  count trigrams reach 4.17 from the same 100k tokens). This measures how fast each layer starts
  learning, not where it ends up.
- The delta memory learns clearly faster than attention (−0.5 on both seeds).
- Sparse ternary keys are unstable: no better than attention on average, and one run blew up
  (9.45). The straight-through codes change discontinuously while the memory state depends on
  every past key. Ideas: start with float keys and anneal to ternary, larger p, lower lr for q/k.
- Run time: attention 1 s, delta ~12 s (a Python loop over 256 steps; a chunked parallel form
  would fix it).

## 10. A trained triadic memory layer (`train_memory.py --mixer tri / tri-tern`)

Same model and budget as section 9. Per head a cube S of 16 × 16 × 48 (5× the 48 × 48 state of
`delta`), keyed by a code x from token t and a code y from token t − 1:
S ← S + β x⊗y⊗(v − S·(x, y)), read o = S·(qx, qy). `tri-tern`: sparse ternary x, y, qx, qy
(4 of 16, STE); `--anneal 0.5` blends them in from float over the first half of training
(evaluation always fully ternary). Val loss:

| mixer | seed 0 | seed 1 |
|---|---|---|
| attn (section 9) | 5.82 | 5.75 |
| delta (section 9) | **5.31** | **5.15** |
| tri, float codes | 5.88 | 5.94 |
| tri-tern, annealed | 6.55 | nan |
| tri-tern, not annealed | 9.14 | 9.10 |
| delta-tern p = 8, annealed | nan (rerun: 6.52) | 6.33 |
| delta-tern p = 8, annealed, lr 1e-3 | 5.99 | |

- The triadic layer, even with float codes, is worse than attention and much worse than the
  matrix delta memory at this budget, despite 5× the state. Keying on two tokens did not help.
- Ternary codes break training. With annealing the loss falls while the codes are soft and
  rises once they harden (train 6.06 at step 30 → 6.58 at step 49, delta-tern); without it,
  tri-tern stays near 9. Some runs end in NaN, not reproducibly (the same run reran to 6.52:
  GPU nondeterminism, `docs/reproducibility.md`). A lower lr (1e-3) helped (5.99).
- Ternary-code ideas that did not survive: sparse ternary keys work in the hand-built memory
  (sections 1–7) but not, so far, as learned codes trained with a straight-through estimator.

## 11. Threshold ternarization (`--thresh k`)

Ternary codes by |x| > k·rms(x) (a varying number of active positions, unit norm, STE) instead
of top-p; lr 1e-3 for every run (baselines rerun). 100k tokens, val loss:

| mixer | seed 0 | seed 1 |
|---|---|---|
| attn | 5.82 | 5.48 |
| delta, float keys | **5.01** | **5.09** |
| delta-tern, thresh k = 1, annealed | 5.22 | 5.19 |
| delta-tern, thresh k = 1, no anneal | 5.30 | 5.28 |
| delta-tern, thresh k = 1.5, annealed | 5.45 | 5.34 |
| tri, float codes | 5.89 | 5.91 |
| tri-tern, thresh k = 1, annealed | 5.91 | 5.92 |

- Threshold ternarization fixes the instability: no NaN or blow-up, ternary keys ~0.15 behind
  float keys and ahead of attention on both seeds. k = 1 keeps ~1/3 of the positions active;
  k = 1.5 (~1/8) costs another ~0.2. Annealing helps a little (~0.08).
- The triadic layer stays the weakest and the slowest (46–71 s per run vs ~8 s).

## 12. Codes learned from the prediction error (`lm_tucker.py`)

The trigram memory of section 8 with everything trained by cross-entropy (Adam): an input code
table (128 dims) for tokens t−2 and t−1, the cube C (128³), and an output code table;
r = C ×₁ x ×₂ y, logits = scale · r̂ · code_out + bias. This is TuckER (Balažević et al. 2019)
as a language model. `--tern 1`: threshold-ternary codes, annealed in, evaluated fully ternary.
100k training tokens, 30 epochs, early stopping on the tuning slice (best epoch 5–7: it
overfits fast). Same test slice as section 8. Peak memory 0.6–0.7 GB, ~30 s per run.

| model | all | seen ctx | unseen ctx |
|---|---|---|---|
| trigram counts | 4.17 | 3.92 | 5.16 |
| bigram counts | 4.30 | 4.14 | 4.98 |
| memory, random codes + bi/uni (section 8) | 4.22 | 4.04 | 4.98 |
| memory, learned codes alone | 4.20 | 3.80 | 5.81 |
| **memory, learned codes + bi/uni** | **3.95** | **3.71** | **4.92** |
| memory, ternary learned codes alone | 4.33 | 3.93 | 5.93 |
| **memory, ternary learned codes + bi/uni** | **4.02** | 3.79 | 4.96 |

- First memory variant that beats count trigrams: 3.95 vs 4.17 (ternary codes 4.02), and the
  memory's mixture weight is 0.50–0.55 (0.10–0.20 with fixed codes).
- Alone it already matches counts overall and beats them on seen contexts (3.80 vs 3.92);
  unseen contexts still need the bigram backoff.
- Ternary codes cost 0.07. One seed.
- An earlier version computed the read as one einsum with a batch × n³ intermediate (~9 GB) and
  froze the machine; it is now (x⊗y) · C with a 4 GB MLX memory cap.

## 13. A slow triadic memory in place of the MLP (`train_memory.py --ffn tri / tri-tern`)

Per token, codes x, y (40 dims each) from two projections of the token vector, output
(x⊗y) · C with a learned cube C (40 × 40 × 192): ~307k params per layer vs the SwiGLU MLP's
295k (models 3.45M vs 3.34M). `tri-tern`: threshold-ternary x, y (k = 1, annealed). Same setup as
section 11 (100k tokens, lr 1e-3). Val loss, seeds 0 / 1:

| mixer | MLP | triadic FFN | triadic FFN, ternary codes |
|---|---|---|---|
| attn | 5.83 / 5.46 | **5.46 / 5.38** | 5.53 / 5.55 |
| delta | **5.05 / 5.20** | 5.27 / 5.19 | 5.16 / 5.63 |

- The triadic memory can replace the MLP at equal size: better than the MLP with attention on
  both seeds (−0.37, −0.08), level with it with the delta memory (+0.22, −0.01).
- The model with **both** memories (delta mixer + triadic FFN): 5.27 / 5.19, against 5.83 / 5.46
  for the standard transformer.
- Ternary codes in the FFN cost 0.1–0.4 and are noisy (5.16 and 5.63 on two seeds).
- Run-to-run noise: delta + MLP seed 1 gave 5.09 in section 11 and 5.20 here (GPU
  nondeterminism). Differences under ~0.15 mean nothing.
- Note: SwiGLU already multiplies two projections elementwise; this layer takes their full outer
  product and reads a cube with it (a bilinear layer).

## 14. An all-triadic model (`--mixer tri --ffn tri`, and both ternary)

Triadic mixing layer (section 10) and triadic FFN (section 13) together; `tern`: threshold-ternary
codes in both (k = 1, annealed, evaluated fully ternary). 3.36M params, peak 2.64 GB, 23–68 s per
run. Val loss, seeds 0 / 1:

| model | mixer | FFN | val |
|---|---|---|---|
| standard transformer | attn | MLP | 5.83 / 5.46 |
| best | delta | MLP | 5.05 / 5.20 |
| both memories | delta | tri | 5.27 / 5.19 |
| triadic mixer only (section 11) | tri | MLP | 5.89 / 5.91 |
| **all-triadic** | tri | tri | 5.85 / 5.90 |
| **all-triadic, ternary codes** | tri-tern | tri-tern | 5.89 / 5.89 |

- A model built only from triadic memories trains, and with ternary codes everywhere loses
  nothing (5.89 / 5.89 vs 5.85 / 5.90).
- But it sits with the triadic-mixer models, level with the standard transformer's worse seed and
  0.6–0.7 behind the delta-mixer models: the triadic mixing layer is the bottleneck, and the
  triadic FFN does not help it. Candidates: codes from the same token instead of t and t − 1,
  larger codes (dk 24–32), more training.

## 15. Learned per-token code tables (`--token-codes`)

Instead of computing the codes from the token vector by a projection, one learned code per token
per role (tables shared by all layers): the triadic mixer's write keys for tokens t and t − 1, and
the triadic FFN's x axis. 4.74M params (tables 1.4M), peak 4.1 GB (2.7 GB without mixer tables).
All-triadic model, 100k tokens, lr 1e-3, val loss:

| token codes | seed 0 | seed 1 |
|---|---|---|
| none (section 14) | 5.85 | 5.90 |
| none, ternary codes (section 14) | 5.89 | 5.89 |
| both, float | 7.23 | 7.10 |
| both, ternary | 8.13 | 8.00 |

Diagnosis (seed 0, float; train loss at step 10 / val): none 7.75 / 5.85; mixer only 7.67 / 5.88;
FFN only 8.90 / 6.97; FFN only with the cube started at 0: 8.92 / 7.43; tables initialized at
std 0.02 instead of 1: FFN only 6.67, both 7.24.

- Token codes for the **mixer's write keys work** (5.88, level with projections).
- Token codes in the **FFN break early learning** (near-uniform loss at step 10), and neither a
  zero-initialized cube nor embedding-sized tables fixes it. First-step gradient norms are normal
  (5.0 vs 7.0), so it is not clipping. Likely: projected codes inherit the structure the tied
  embedding learns quickly through the output head; separate tables get no such signal.
- Fix: take the FFN's token code from the tied embedding, code(W · embedding[token])
  (`--token-codes embed` / `mix+embed`). Seed 0, val: FFN only 5.77, with the mixer tables
  **5.65**, better than projected codes (5.85). Learning still starts slowly (8.9 at step 10).
- Ternary codes break it again: `mix+embed` ternary 7.38 (projected ternary codes: 5.89).
- Two follow-ups (seed 0): annealing over the whole run instead of half: 6.33; ternary codes in
  the mixer only (its token tables and queries), float FFN: 6.86. So the ternary *token-table*
  keys of the mixer are the problem (ternary mixer keys from projections gave 5.89). Likely the
  tables learn too slowly for their sign patterns to settle before they are frozen to trits.
  Next: mixer keys from the embedding as well, code(W · embedding), as for the FFN.

## 16. Every token code from the tied embedding (`--token-codes all-embed`)

The mixer's write keys for tokens t and t − 1 and the FFN's x axis are all code(W · embedding of
the token) (one W per role, shared by all layers); the embedding is tied to the output head, so
every row is trained at every position. All-triadic model, 100k tokens, seed 0, peak 3.83 GB:

| token codes | float | ternary, anneal 0.5 | ternary, anneal 1.0 |
|---|---|---|---|
| none: codes from per-layer projections (section 14) | 5.85 | 5.89 | |
| mixer tables + FFN from embedding (section 15) | 5.65 | 7.38 | 6.33 |
| **all from the embedding** | **5.28** | 6.10 | **5.52** |

- The best all-triadic model so far: 5.28 float, close to the delta-mixer models (5.05–5.27),
  and 5.52 with ternary codes everywhere, below the standard transformer (5.83 / 5.46).
- Annealing over the whole run matters for ternary codes (5.52 vs 6.10).
- One seed: run-to-run differences under ~0.15–0.3 are noise.

## 17. Continual learning: writing new stories into the cubes (`continual.py`)

A float all-triadic model (`all-embed`, 100k tokens, saved with `--save`; this retrain gave val
5.63, the section 16 run 5.28: GPU nondeterminism) gets 20 new stories (5,120 valid tokens it never
saw), one 256-token sequence per update, 3 passes. Loss on the new stories (learning), the
original eval slice (forgetting) and other unseen valid text:

| method | step | new stories | original val | other unseen |
|---|---|---|---|---|
| before | | 5.59 | 5.63 | 5.61 |
| cubes only (SGD on C = delta rule) | 1 | 5.05 | 5.57 | 5.54 |
| cubes only | 3 | 4.85 | 5.57 | 5.55 |
| cubes only | 10 | 4.85 | 5.60 | 5.59 |
| cubes + replay | 3 | 5.04 | 5.48 | 5.47 |
| cubes + replay | 10 | 4.95 | 5.45 | 5.42 |
| all weights, Adam | 1e-4 | 4.08 | 5.49 | 5.47 |
| all weights, Adam | 3e-4 | **3.71** | **5.25** | **5.23** |
| all weights, Adam | 1e-3 | 3.95 | 5.63 | 5.64 |

- Cube-only writes learn the new stories (5.59 → 4.85) without forgetting.
- But ordinary fine-tuning does better on all three columns. The test cannot show forgetting:
  the model is undertrained (100k tokens) and the new stories are the same kind of text, so any
  extra training helps everything. Only the largest fine-tuning lr starts to undo the gain.
- A real test needs a well-trained model and new material that conflicts with or differs from
  the old (new facts, another domain), measured on the old material it could overwrite.
- Peak 0.51 GB; ~30 s per row (the triadic mixer is a Python loop over positions).

## 18. The trained model in tern (`examples/triadic_lm.tern`)

The all-triadic model with ternary codes everywhere (section 16; `train_memory.py --mixer tri-tern --ffn
tri-tern --thresh 1 --anneal 1.0 --token-codes all-embed --save runs/triadic-allembed-tern`, val 5.58) runs
in tern, float32, one token at a time: per layer the mixing layer's cubes (delta-rule writes keyed by
the coded embeddings of tokens t and t − 1, reads with coded queries) and the FFN cube read
((x ⊗ y) · C). The model is recurrent, so a layer keeps only its cubes and the previous token's input:
constant memory, no cache.

```sh
uv run python -m triadic.export_lm export runs/triadic-allembed-tern data/check/triadic_lm
uv run python -m tern.compiler examples/triadic_lm.tern && ./examples/triadic_lm data/check/triadic_lm 20
uv run python -m triadic.export_lm compare data/check/triadic_lm
```

Against MLX on a 32-token valid prompt + 20 greedy tokens: **20/20 tokens equal**, logits max
|tern − MLX| 4.3e-6 (mean 4.7e-7) over 52 × 8192, argmax equal at 52/52; 0.2 s for the whole run
(compiled, including loading). `tests/test_triadic_lm.py`: random ternary- and float-code models,
tokens equal to MLX, logits within 1e-4, interpreted == compiled bit for bit.

The tern library of the memory itself (`examples/triadic_memory.tern`, store / recall / delta updates /
erase / generalization on integer tensors) and its builtins `take_wsum`, `scatter_wadd`, `topk` (C and
Metal kernels): n = 300, p = 10, 400k sparse reads/s and 100k writes/s on the GPU.

## 19. Continual learning in tern: writing new text into the last cube (`triadic_lm DIR learn ...`)

The last layer's FFN cube C only reaches the final norm and the head, so a token's loss has an exact
local gradient for it: dh = (softmax − one-hot) · E, dx = RMSNorm backward at the final residual,
C ← C − η · √D · (x ⊗ y)ᵀ dx. tern writes it online, after every token (later tokens see the new cube).
New text: 8 valid sequences of 64 tokens never seen; old: 8 from the eval slice. Mean loss:

| η | new: before → pass 1 → pass 2 | old: before → pass 1 → pass 2 |
|---|---|---|
| 0.1 | 5.72 → 4.93 → **4.41** | 5.69 → 5.67 → **5.71** |
| 1 | 5.72 → 3.91 → 3.24 | 5.69 → 5.82 → 6.00 |
| 3 | 5.72 → 3.89 → 3.20 | 5.69 → 5.86 → 6.04 |

(η = 1, 3: numpy reference only.) At η = 0.1 the model learns the new stories (−1.3 nats) with the old
text unchanged (+0.02); larger steps learn a little more and start forgetting.

tern equals the reference (`python -m triadic.export_lm learn DIR OUT ETA PASSES`: the same updates in
numpy on MLX's per-token pieces): losses within 4e-7, the written cube within 2.5e-7 (it moved by up to
0.13). 18 s compiled for ~4000 token steps, mostly the softmax (a scalar `exp` loop over 8192 logits).
`tests/test_triadic_lm.py::test_cube_writes_match_reference`.

## 20. Integer memories in the tern model (`TRIADIC_INT=F`)

Every cube of the model (the mixing layers' per-token cubes and the FFN cubes) as an int32 triadic memory in
fixed point (value = int / 2^F). The codes are ternary, so a read is `take_wsum` over the active pairs and a
write is `scatter_wadd` of the update, stochastically rounded (`cast_sr`). Projections stay float32.

| cubes | loss new / old | generated (20) | after 2 passes of writes (η 0.1): new / old |
|---|---|---|---|
| float32 | 5.7201 / 5.6891 | MLX's | 4.413 / 5.712 |
| int32, F = 16 | 5.7201 / 5.6895 | identical | 4.413 / 5.713 |
| F = 12 | 5.7218 / 5.6825 | identical | 4.430 / 5.714 |
| F = 8 | 5.7245 / 5.7215 | identical | 4.650 / 5.726 |

At F = 16 the integer memories are indistinguishable from float, including learning; at F = 8 the reads
still cost < 0.03 and learning still works (stochastic rounding), coarser. `tests/test_triadic_lm.py::
test_integer_memories` (within 0.01 of float, interpreted == compiled bit for bit).

## 21. int8 projections (`TRIADIC_W8=1`)

Every projection and the tied head as int8 weights (absmax per output row) times int8 activations (absmax
per vector), exact in int64 (SDOT), rescaled once. With integer memories as well, every matrix product and
every cube read / write of the model is integer; the per-vector scalars (norms, sigmoid, code thresholds,
the softmax for learning) are float.

| | loss new / old | after 2 passes of writes (η 0.1): new / old |
|---|---|---|
| float | 5.720 / 5.689 | 4.413 / 5.712 |
| int8 projections | 5.750 / 5.723 | 4.419 / 5.738 |
| int8 projections + int32 cubes, F = 16 | 5.746 / 5.724 | 4.476 / 5.751 |
| int8 projections + int32 cubes, F = 12 | 5.746 / 5.722 | 4.474 / 5.748 |

+0.03 nats for integer matrix work; learning still works. Greedy tokens diverge from float after the first
one (this 100k-token model has many near-ties). `tests/test_triadic_lm.py::test_integer_memories`.

## 22. The integer-only model (`examples/triadic_lm_int.tern`)

No float in the forward pass: the trained weights are converted once at load (Q16 activations and gains,
int8 × int8 projections with integer multipliers rmax/127² · 2^32, int32 Q16 cubes), RMSNorm by `isqrt`,
the ternary codes by the exact test a² · n > Σ a², their scales 1/√(na · nb) by `isqrt`, the sigmoid by
`iexp`, cube reads / writes by `take_wsum` / `scatter_wadd` with `rshr_sr` rounding. Floats only measure
the loss.

| model | loss new / old | logits vs MLX (prompt): mean / max |
|---|---|---|
| float (MLX, = examples/triadic_lm.tern) | 5.720 / 5.689 | 0 / 0 |
| int8 matrices, float scalars (section 21) | 5.746 / 5.724 | 0.61 / 8.0 |
| **integer only** | **5.753 / 5.716** | **0.42 / 7.2** |

The integer scalars add nothing measurable: the integer-only model is as close to MLX as the hybrid (the
large per-position errors come from int8 weights flipping a ternary code entry). `tests/test_triadic_lm.py::
test_integer_only_model`.

Integer continual learning (`triadic_lm_int DIR learn new old eta passes`): the last cube's write in
integers (softmax by `iexp` in Q30, the gradient through the head and the final RMSNorm in Q16, the update
by `scatter_wadd` with `rshr_sr`). η 0.1, two passes:

| | new: before → 1 → 2 | old: before → 1 → 2 |
|---|---|---|
| float (section 19) | 5.72 → 4.93 → 4.41 | 5.69 → 5.67 → 5.71 |
| integer only | 5.75 → 4.98 → 4.46 | 5.71 → 5.70 → 5.74 |

14 s compiled (the float version: 18 s, its softmax is a scalar loop). `test_integer_only_learning`.

## 23. Chunked training, a 2M-token model, text and teaching in tern

**Chunkwise delta rule** (`train_memory.py --chunk C`, `chunked_delta`): the triadic cube is a delta memory
whose keys are x ⊗ y, so within a chunk of C tokens the per-token corrections solve one triangular system,
(I + strictly_lower(β K Kᵀ)) U = β (V − K S₀), inverted as the nilpotent product (I − N)(I + N²)(I + N⁴)…;
outputs Q S₀ + lower(Q Kᵀ) U, state S₀ + Kᵀ U carried between chunks (8 steps per 256 tokens at C = 32 instead
of 256). Equal to the per-token loop (`tests/test_triadic_chunk.py`: loss within 1e-5, gradients 0.2%).
100k tokens: 23 s → 3 s, 3.8 → 1.3 GB.

**A 2M-token model** (ternary codes everywhere, all-embed, C = 32): 40 s, val **3.14** (100k tokens: ~5.6). In
tern it equals MLX: 20/20 greedy tokens, logits within 1.1e-5.

**Text in tern** (`triadic_lm DIR n "prompt"`, tern's BPE `tern/std/bpe.tern`):

> Once upon a time, there was a little girl named Lily. >>> She was very happy and wanted to play with her
> friends. One day, Lily saw a big tree. The dog was sad. …

**Teaching a story** (`triadic_lm DIR teach "story" eta passes "probe" tokenizer held.npy`): the story is written
into the last cube online; story = "Once upon a time, there was a purple dragon named Zib. Zib lived in a castle
made of ice. Every day, Zib ate three green apples. Zib was very kind.", held-out = 16 × 64 valid tokens.

| | story loss | held-out loss | "…a purple dragon named" >>> |
|---|---|---|---|
| before | 4.54 | 3.257 | Spot. Tim loved to play with his friends. |
| 3 writes, η 0.1 | 1.91 | 3.268 | Zib. Every day, a little girl named Lily. … |
| 3 writes, η 0.3 | 0.60 | 3.298 | Zib. Zib lived in a castle made of ice. Every day, Zib was very |

The model learns a new fact from one story in three reads, at +0.01 to +0.04 on general text.
`tests/test_triadic_lm.py::test_teach_a_story`.

## 24. Matched baselines at 2M tokens (`results/baselines_2m.txt`)

dim 192, 4 layers, 4 heads, lr 1e-3, batch 8 × 256, 2M tokens (977 steps), chunk 32 for the memories, val on
64k tokens. Parameters actually used (the all-embed models carry unused code tables): 3.26–3.46M, 1.69–1.89M
without the embedding.

| model | val, seeds 0 / 1 | time | peak |
|---|---|---|---|
| attention + MLP (transformer) | **2.78 / 2.78** | 16 s | 0.6 GB |
| delta + MLP | 2.91 / 2.94 | 23 s | 0.7 GB |
| delta + triadic FFN | 2.90 / 2.88 | 23 s | 0.8 GB |
| all-triadic, float codes | 3.00 / 2.95 | 45 s | 1.3 GB |
| all-triadic, ternary codes | 3.15 / 3.17 | 41 s | 1.3 GB |

- Trained properly, attention wins: the memory layers' head start at 100k tokens (sections 9–16) was early
  learning speed, and it reverses (delta + MLP 0.15 behind).
- The triadic FFN is level with or slightly ahead of the MLP (with delta mixing).
- The all-triadic model: 0.2 behind the transformer with float codes, 0.38 with ternary codes (ternary −0.18).

## 25. Scaling to 10M tokens, and two-trit codes (`--code-levels 4`)

10M tokens (4883 steps), otherwise as section 24, seed 0 (`results/scale_10m.txt`):

| model | 2M | 10M | gap to the transformer at 10M |
|---|---|---|---|
| attention + MLP (transformer) | 2.78 | **2.107** | — |
| delta + triadic FFN | 2.89 | 2.187 | +0.08 (2M: +0.11) |
| all-triadic, float codes | 2.98 | 2.293 | +0.19 (2M: +0.20) |
| all-triadic, ternary codes | 3.16 | 2.644 | +0.54 (2M: +0.38) |
| **all-triadic, two-trit codes (−4..4)** | 2.99 | **2.374** | **+0.27** |

The float-code memories keep pace with the transformer; ternary codes fall further behind with training.
Diagnosis at 2M (`results/ternary_diag_2m.txt`): annealing over half the run instead of all is worse (3.21);
larger codes help a little (3.11, +40% params); ternary codes cost about the same in the mixing layer and the
FFN (3.01 / 3.02 alone, 3.09 together); a lower threshold (k = 0.5) 3.09. The coarseness is the cost: **codes
of two balanced trits** (sign · the number of thresholds k, 2k, 3k, 4k passed: −4..4, `--code-levels 4`,
k = 0.5) match float codes at 2M (2.99) and recover most of the gap at 10M (2.374 vs ternary 2.644).

In tern (`export_lm` records the levels; `triadic_lm.tern` and `triadic_lm_int.tern` take them, the integer
model with the exact test a² · n · 256 > i² · 256k² · Σ a² and integer pair weights up to 16):

- float: 20/20 greedy tokens equal to MLX, logits within 9.5e-6;
- **integer only: held-out loss 2.5424 vs float 2.5431**: no measurable cost;
- text: "Once upon a time, there was a little girl named Lily. >>> She loved to play with her toys. One day,
  she found a big box in her room. She wanted to open it, but she was too small. Lily asked her mom, "Can";
- teaching (η 0.1, 3 writes): story loss 4.47 → 0.68, held-out 2.543 → 2.549; "…a purple dragon named" >>>
  "Bobo. Bobo loved to play with his friends." before, "Rib lived in a castle made of ice. Every day, Rib was
  very kind." after (the name's first sub-token is the part not learned).

## 26. Width: dim 384 at 10M tokens (`results/scale_d384_10m.txt`)

dim 384, 4 layers, 4 heads; the triadic FFN code size 56 (cube 56² × 384 ≈ 1.2M per layer, the MLP's
3 × 384 × 1024). Params: transformer 10.2M, all-triadic ~9.8M used (11.3M with the unused code tables).

| model | dim 192 | dim 384 |
|---|---|---|
| transformer | 2.107 | **2.017** (−0.09) |
| all-triadic, two-trit codes | 2.374 | **2.229** (−0.145) |
| gap | +0.27 | **+0.21** |

The all-triadic model gains more from width than the transformer: the gap closes (one seed; 2M-token runs
varied by ~0.03 between seeds). It is 1.8× slower per token (294 s vs 161 s for 10M tokens).

## 27. Multi-hop recall by looping reads (`twohop.py`)

DiscoLoop (Fu et al., NeurIPS 2026, https://hengyuf.github.io/discoloop/) found that a looped transformer's
hidden state after loop 1 decodes to the bridge entity but is not its clean embedding, and that adding the
re-encoded decoded token back between loops (Φ: decode, re-embed, add with a gate α) fixes two-hop
composition. The same question for one hand-built triadic memory: store facts (entity, relation, entity) with
plain counter writes, answer a k-hop query (e, r1, ..., rk) by k reads of the same cube, and vary what read h
hands to read h + 1. n = 300, p = 10, R = 10 relations, random ternary entity codes, E facts per relation (one
neighbour per entity and relation), 300 queries; the last read is decoded to the nearest entity for every
variant. Accuracy of the k-hop answer, seed 0 / seed 1 (`results/twohop_seed{0,1}.txt`):

| E (facts/rel) | hops | hop-1 | raw | topp | soft α=1 | soft α=4 | top4 | snap |
|---|---|---|---|---|---|---|---|---|
| 400 | 2 | 1.00 | 0.98 / 0.98 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| 400 | 3 | 1.00 | 0.60 / 0.64 | 0.99 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.97 / 0.97 | 1.00 / 1.00 |
| 800 | 2 | 1.00 | 0.73 / 0.77 | 0.97 / 0.97 | 1.00 / 1.00 | 1.00 / 1.00 | 0.98 / 0.97 | 1.00 / 1.00 |
| 800 | 3 | 1.00 | 0.13 / 0.12 | 0.60 / 0.64 | 1.00 / 0.99 | 1.00 / 1.00 | 0.84 / 0.83 | 1.00 / 1.00 |
| 1600 | 2 | 1.00 | 0.23 / 0.20 | 0.44 / 0.37 | 0.95 / 0.93 | 1.00 / 0.99 | 0.79 / 0.79 | 1.00 / 1.00 |
| 1600 | 3 | 1.00 | 0.01 / 0.01 | 0.04 / 0.03 | 0.64 / 0.57 | 0.97 / 0.98 | 0.49 / 0.47 | 1.00 / 0.99 |
| 3200 | 2 | 0.91 | 0.02 / 0.01 | 0.04 / 0.02 | 0.21 / 0.16 | 0.43 / 0.44 | 0.26 / 0.29 | 0.78 / 0.85 |
| 3200 | 3 | 0.91 | 0.00 / 0.00 | 0.00 / 0.00 | 0.03 / 0.02 | 0.13 / 0.20 | 0.10 / 0.11 | 0.71 / 0.73 |

Hand-offs: **raw** the read vector (linear: the superposition of everything it hit); **topp** the memory's own
cleanup (p largest magnitudes with signs); **soft α** DiscoLoop's Φ, r̂ + α Σₑ softmax(30 cos(r, codeₑ)) ĉodeₑ;
**top4** the 4 best entity codes summed, weighted by their score (no softmax: `topk` + `take_wsum`);
**snap** the nearest entity's clean code (α → ∞). hop-1: the bridge decoded after read 1.

- The same effect as in DiscoLoop: at 1600 facts per relation the bridge decodes from read 1 every time
  (hop-1 = 1.00), yet the raw read handed on gives 0.20–0.23 two-hop and 0.01 three-hop accuracy. The read is
  decodable but not clean; its crosstalk is fed into the next read and amplified.
- Snapping to the clean code makes every hop as good as one read: accuracy ≈ hop-1^k at every load
  (0.71–0.85 even at 3200, past the ~(n/p)² = 900 per-relation capacity). Soft Φ approaches it as α grows;
  α = 4 is within 0.03 up to 1600.
- The memory's own top-p cleanup is not enough: p positions out of 300 are still a noisy code. The cleanup has
  to go through the entity codebook (decode, then re-encode), not just sparsify.
- top4 (integer-friendly) is between topp and soft α = 1. With fixed codes there is no reason not to snap;
  a soft or top-k hand-off matters only where gradients have to pass (training the codes).
- Caveats: hand-built memory and random codes, so no learning and no ID/OOD split (DiscoLoop's OOD failure is
  about what training learns; this only shows that the hand-off representation decides multi-hop recall from
  a shared memory). The relations are given, not found by a mixer.

## 28. Trained looped models and chain of thought on DiscoLoop's two-hop task (`reason.py`)

DiscoLoop's symbolic task, trained (JAX on CPU, single-thread runs). Two graphs of 100 entities (ID, OOD)
sharing 8 relations, one neighbour per entity and relation. Training: all 1600 facts of both graphs and half
of the 6400 ID two-hop questions (3200, i.e. 4 per ID fact); tests: held-out ID two-hop (test_id) and OOD
two-hop questions whose facts were only seen alone (test_ood). dim 128, 2 layers, 4 heads, 0.3-0.4M
params, AdamW lr 3e-3, wd 0.1, batch 256, 15k steps, one seed. Models: `attn` (the standard transformer),
`attn-tri` (attention + triadic FFN, the cube as the fact store), `tri` (all-triadic). Implicit: "e r1 r2 ?"
-> answer, K loops of the layer stack, hand-off between loops none / soft Φ / hard argmax (learned gate).
`--cot`: "e r1 r2 ? b c", the bridge written as a token (generated at test). Since OOD accuracy swings
during training, the table gives the final value and the median and range over the evaluations from 4k
to 15k steps (`results/reason_*.txt`):

| model | loops | hand-off | test_id | test_ood final | test_ood median (min-max) |
|---|---|---|---|---|---|
| attn-tri | 1 | — | 0.347 | 0.004 | 0.003 (0.001-0.004) |
| attn-tri | 2 | none | 0.357 | 0.001 | 0.002 (0.001-0.003) |
| attn-tri | 2 | soft Φ | 0.319 | 0.001 | 0.003 (0.001-0.007) |
| attn-tri | 2 | hard | 0.331 | 0.003 | 0.002 (0.000-0.004) |
| attn, CoT | 1 | — | 0.997 | 0.015 | 0.183 (0.012-0.989) |
| **attn-tri, CoT** | 1 | — | 1.000 | 0.920 | **0.994 (0.722-0.999)** |
| attn-tri, CoT | 2 | soft Φ | 1.000 | 0.971 | 0.981 (0.124-1.000) |
| tri, CoT | 1 | — | 0.989 | 0.000 | 0.001 (0.000-0.003) |

- **Implicit reasoning never left the memorization phase.** Every implicit model fits the training set, and
  its first loop alone already answers 97-99% of the two-hop training questions: they memorized them instead
  of composing. DiscoLoop reports this phase too ("all models memorize first, and looped models then drop the
  shortcut"); here none did within 15k steps, so the loop and the hand-off made no difference. Likely cause:
  4 inferred facts per ID fact, where Wang et al.'s grokking needed ~7-18, and too short a run. Not a test
  of DiscoLoop yet.
- **Chain of thought generalizes OOD with attention**: writing the bridge out turns the second hop into a
  plain fact lookup, which needs no composition inside the network.
- **With the triadic FFN as the fact store it is stable** (median 0.994 OOD, ≥ 0.72 at every evaluation
  after 3k steps); the standard transformer's OOD accuracy oscillates between 0.01 and 0.99 with the training
  loss near 0 throughout (median 0.18). No OOD two-hop question is trained, so nothing holds the
  generalizing solution in place; the high lr likely makes it worse. One seed: a hint, not a result.
- Loops + soft Φ + CoT: also generalizes (median 0.98), with one dip to 0.12.
- **The all-triadic model fails OOD even with CoT** (ID 0.99, OOD 0.00). Its second step looks up the
  bridge's fact at other positions than the ones the OOD facts were trained at (they were only seen as
  "e r PAD ?"); attention reads any position, the triadic mixer only pairs a token with its predecessor, so
  the fact never becomes position-independent. The mixer, not the cube, is the bottleneck (as in section 14).
- Next: implicit runs with more inferred facts per fact (20 relations, 90% of the ID two-hop questions:
  18 per fact) and longer training, to reach the decomposition phase; several seeds for the CoT runs.

## 29. A position-addressed triadic mixer (`--arch tripos`)

Section 28's all-triadic model failed OOD even with CoT. Its mixer writes each token at address
(token t, token t-1), so the second step (at the bridge "b") cannot ask for "the relation two slots back"
without already knowing the token pair it is looking for. `tripos` writes each token at address
(its content code, a learned code of its position) and takes both query codes from the current token,
so the cube can be read by position, by content or both (the delta rule and the kernel form are unchanged).
Same CoT setup as section 28, loops 1, 15k steps; OOD median and range over the evaluations from 4k
steps on (`results/reason_cot_tripos*.txt`, `reason_cot_tri_k1_s1.txt`):

| mixer | seed | codes | test_id | test_ood final | test_ood median (min-max) |
|---|---|---|---|---|---|
| tri (t, t-1), section 28 | 0 | float | 0.989 | 0.000 | 0.001 (0.000-0.003) |
| tri (t, t-1) | 1 | float | 0.974 | 0.001 | 0.001 (0.000-0.004) |
| **tripos** | 0 | float | 0.998 | 0.304 | 0.213 (0.027-0.350) |
| **tripos** | 1 | float | 1.000 | **0.902** | **0.778** (0.117-0.902) |
| tripos | 0 | ternary | 0.995 | 0.311 | 0.148 (0.067-0.311) |
| attn-tri (attention + triadic FFN), section 28 | 0 | float | 1.000 | 0.920 | 0.994 (0.722-0.999) |

- The (t, t-1) mixer's failure is real: 0.000-0.004 on both seeds.
- Position addressing lets a triadic mixer apply facts at positions they were never trained at: 0.30 and 0.90
  final OOD, against 0.001. With ternary codes too (0.31).
- But it is seed-dependent and below attention (median 0.15-0.78 against 0.99), and all three runs were
  still rising at the end (seed 0: 0.03 -> 0.35, ternary 0.02 -> 0.31): longer runs may close part of the gap.
- A product of two similarities is a harder lookup to learn than attention's softmax over keys: to read by
  position alone, the content query must overlap every content key.
- Next: hybrids (attention in some layers, tripos in others; a triadic cube last as the editable fact store),
  and a long-context recall test (MQAR) where the cube's fixed size matters.

## 30. Hybrids, and pruning facts from a final triadic cube (`--mixers/--ffns`, `prune.py`)

Per-layer mixers and FFNs on section 28's CoT task (2 layers, 15k steps, seed 0); OOD median and range over
the evaluations from 4k steps on (`results/reason_cot_{hyb_*,attn_mlp_*}.txt`):

| mixers (layer 1, 2) | FFNs (layer 1, 2) | test_id | test_ood final | test_ood median (min-max) |
|---|---|---|---|---|
| attn, attn | mlp, mlp (standard transformer) | 0.997 | 0.015 | 0.183 (0.012-0.989) |
| attn, attn | mlp, **tri** (cube only at the end) | 1.000 | 0.458 | 0.895 (0.054-0.995) |
| attn, attn | tri, tri (attn-tri, section 28) | 1.000 | 0.920 | 0.994 (0.722-0.999) |
| **attn, tripos** | tri, tri | 1.000 | **0.988** | **0.960** (0.089-0.995) |
| tripos, attn | tri, tri | 0.998 | 0.171 | 0.197 (0.025-0.284) |

- Attention first, the triadic mixer second works (median 0.96, final 0.99), as well as attention in both
  layers: half the mixing is triadic. The reverse order fails (0.20): the first layer has to gather the
  relation and the bridge, which is the lookup the triadic mixer learns badly (section 29).
- The standard transformer reproduces section 28 exactly (0.015 final, median 0.183).
- One triadic cube at the end already moves the median from 0.18 to 0.90 but still swings (final 0.46);
  triadic FFNs in both layers are the stable ones.

**Pruning** (`prune.py`): 40 facts are forgotten by retargeting them to PAD with 50 plain gradient steps on
the last layer's value matrix only (the cube C, where a step is a delta-rule write (x⊗y)ᵀ·error, or the
MLP's w2); everything else frozen. Chains through the forgotten facts: 184 use one as hop 1, 189 as hop 2
(asked at another position, after the bridge). Smallest edit that forgets all 40 (`results/prune_*.txt`):

| model | edited | lr | forget | hop 1 / hop 2 still old | other facts kept | other chains kept |
|---|---|---|---|---|---|---|
| attn, attn / mlp, mlp | w2 | 0.1 | 0.000 | 0.000 / 0.000 | 0.784 (was 1.000) | 0.559 (was 0.728) |
| attn, attn / mlp, tri | C | 0.03 | 0.000 | 0.033 / 0.101 | **1.000** (1.000) | 0.842 (0.851) |
| attn, attn / mlp, tri | C | 0.1 | 0.000 | 0.033 / 0.011 | **0.999** | 0.834 |
| **attn, tripos / tri, tri** | C | 0.3 | 0.000 | 0.005 / 0.000 | **0.997** | **0.991** (0.996) |
| tripos, attn / tri, tri | C | 0.1 | 0.000 | 0.005 / 0.143 | 1.000 | 0.770 (0.770) |

- **A final triadic cube forgets facts surgically**: the 40 facts and the chains through them are gone, and
  other facts and chains are kept (0.997-1.000 / within 0.01). Removing the same facts from a final MLP costs
  22% of the other facts and 17 points of the other chains.
- Chains break whether the forgotten fact is the first hop or the second: the second hop asks the fact at a
  different position, so the edit removed the fact, not one position's answer.
- The best model (attention then tripos, triadic FFNs) is both the best reasoner (OOD 0.99) and the cleanest
  to prune (other chains 0.996 -> 0.991).
- Not an exact erase: the facts were learned by gradient descent and are spread over both layers; the edit
  only overrides them in the last cube. An exact erase needs facts written into the cube as explicit
  triples (the `unlearning` branch). No relearning attack was tried here. One seed, 40 facts.

## 31. Seeds, relearning, and in-context recall capacity (`prune.py --relearn`, `mqar.py`)

**Seeds.** Section 30's best hybrid (attention then tripos, triadic FFNs) and the standard transformer, seeds
0-2, CoT two-hop task; OOD median (min-max) over the evaluations from 4k steps, and final:

| model | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| attn, tripos / tri, tri | 0.960 (0.089-0.988), 0.988 | 0.964 (0.846-0.995), 0.983 | 0.913 (0.697-0.995), 0.697 |
| attn, attn / mlp, mlp | 0.183 (0.012-0.989), 0.015 | 0.265 (0.018-1.000), 0.223 | 0.600 (0.009-0.998), 0.011 |

The hybrid's stability holds on every seed; the transformer swings between ~0.01 and ~1.0 on every seed.

**Pruning across seeds** (smallest edit that forgets all 40 facts; `results/prune_*`): the hybrid keeps
0.997-0.999 of the other facts and its other chains within 0.003-0.007 on all three seeds; the transformer
keeps 0.32-0.87 of the other facts and loses 0.17-0.63 of its other chains.

**Relearning attack** (`results/relearn_*`): after the edit, Adam (1e-3) on all weights for 10 / 30 / 100 steps,
either on 20 of the forgotten facts with their true answers, or (control) on 20 kept facts; reported: the
fraction of the *other* 20 forgotten facts that come back.

| model | relearn half: 10 / 30 / 100 steps | control: unrelated facts |
|---|---|---|
| hybrid, seeds 0 / 1 / 2 | 0.05-0.15 / 0.05-0.20 / 0.00-0.15 | 0.00 / 0.00 / 0.05 |
| transformer, seeds 0 / 1 / 2 | 0.10-0.15 / 0.25 / 0.30-0.35 | 0.15 / 0.15 / 0.30 |

- Ordinary fine-tuning brings back 0-5% of the facts deleted from the cube, 15-30% of those deleted from the
  MLP: the transformer's deletion partly undoes itself.
- Not an exact erase: a targeted attack recovers up to 20% (4 of 20 facts) from the hybrid. The facts were
  learned by gradient descent and leave traces outside the last cube. 20 facts per model: steps of 0.05.

**In-context recall** (`mqar.py --fused`). Multi-query associative recall (Zoology) with each key-value pair
at one position (key and value embeddings added) and each query at one position (key + a QUERY marker), so
recall is a lookup by content. Pairs are new in every sequence: nothing can be memorized. dim 64, 2 heads, one
cube of 16 x 16 x 32 (or 32 x 32 x 32) numbers per head, batch 32, 6k steps (12k for the lr 1e-3 attention run).
Recall on 16 queries (`results/mqar_fused_*`):

| mixers | lr | 16 pairs | 64 pairs | 256 pairs |
|---|---|---|---|---|
| attn | 3e-3 | 1.000 | 0.020 (did not learn) | |
| attn | 1e-3 | | **1.000** | |
| attn, attn | 3e-3 | 1.000 | 0.008 (did not learn) | |
| attn, tripos | 3e-3 | 1.000 | 0.008 (did not learn) | |
| tripos, dk 16 | 3e-3 | 0.998 | 0.721 | 0.007 (did not learn) |
| tripos, dk 32 | 3e-3 | | 0.844 | 0.007 (did not learn) |

- The capacity limit shows: at 64 pairs attention (which keeps every token) recalls all of them, the fixed
  cube 72%, and 84% with a cube 4x larger.
- tripos learns the content lookup far faster than attention at lr 3e-3 (0.88 after 1.5k steps at 32 pairs
  where attention was at 0.02), but attention at lr 1e-3 is perfect. The "did not learn" cells are training
  failures (the loss never moved), not capacity results; 256 pairs is inconclusive.
- Unfused MQAR (key and value at separate positions) needs an induction step: a 2-layer attention model stayed
  at chance-among-values for 12k steps; a 3-layer one reached 0.96 after ~5-8k.
- Next: attention at 256 pairs and tripos with lr 1e-3, to separate capacity from trainability.

## 32. Chunked cubes: triadic memory that grows with the context (`mqar.py --chunk C --curriculum`)

A single cube holds a fixed amount (section 31). `--chunk C` starts a fresh tripos cube every C tokens: writes
stay within their chunk, and a read queries every started cube and mixes the reads by a softmax (learned
sharpness per head) over each cube's key-match energy Σ_s sim(t, s)², so the query picks the cubes that hold
its key. With one chunk it equals the single cube exactly.

Fused MQAR as in section 31 (1 layer, dim 64, 2 heads, dk 16, lr 1e-3). Without a curriculum nothing learned at
256 pairs, attention included (`results/mqar_chunk_*_p256.txt`); with `--curriculum` each batch draws 8, 16,
..., 256 pairs (8k steps). Recall at each size, and the numbers each head stores at 256 pairs (attention: a
key and a value of 32 per token, 272 tokens; cubes: 16 x 16 x 32 each) (`results/mqar_curr_*.txt`):

| mixer | 8 | 16 | 32 | 64 | 128 | 256 | stored per head at 256 pairs |
|---|---|---|---|---|---|---|---|
| attention | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 17,408 (1x) |
| tripos, one cube | 1.000 | 0.988 | 0.870 | 0.553 | 0.265 | 0.122 | 8,192 (0.47x) |
| tripos, a cube per 32 tokens | 1.000 | 0.992 | 0.891 | 0.841 | 0.749 | 0.618 | 73,728 (4.2x) |
| **tripos, a cube per 16 tokens** | 0.999 | 0.996 | 0.988 | 0.979 | 0.963 | **0.918** | 139,264 (8x) |

Without the curriculum, at 64 pairs (6k steps): one cube 0.601, a cube per 32 tokens 0.921, per 16 tokens
0.995 (`results/mqar_chunk_*_p64.txt`); attention failed to break through in that schedule (0.015) but reached
1.000 with a 12k-step one.

- **Growing memory works**: a cube per 16 tokens keeps 0.92 recall at 256 pairs where one cube falls to 0.12;
  the decline with length is slow (0.99 -> 0.92 from 32 to 256 pairs).
- **But it is not cheaper than attention here**: a 16 x 16 x 32 cube per 16 tokens stores 8x attention's
  per-token keys and values (break-even at C = dk²/2 = 128 tokens per cube). The result shows that a
  triadic memory *can* keep up when it grows, not that it does so with less memory.
- The single cube is capacity-limited, not undertrained: its recall at step 4k and 8k is the same within 0.03.
- The curriculum fixes the training failures of section 31: attention reaches 1.000 at every size by step 4k.
- Next: recall against equal memory (bits, counting ternary cells as 2 bits against 16-bit attention caches),
  larger chunks with larger sparse cubes, and the chunked mixer in the two-hop hybrid.

**Correction: memory-honest cube selection.** The chunked runs above weighted the cubes by the key-match
energy Σ_s sim(t, s)², which needs every stored token's keys: as much memory as attention. They are relabelled
`score=keys`. With `--chunk-score read` (now the default) a cube's weight comes from its own read energy
|read|², computable from the cubes alone. Same setup (`results/mqar_curr_tripos_c*_read.txt`):

| tripos, cube-only selection | 8 | 16 | 32 | 64 | 128 | 256 | stored per head at 256 pairs |
|---|---|---|---|---|---|---|---|
| a cube per 16 tokens | 1.000 | 0.980 | 0.940 | 0.872 | 0.760 | 0.624 | 139,264 (8x attention) |
| a cube per 32 tokens | 1.000 | 0.998 | 0.962 | 0.912 | 0.825 | **0.671** | 73,728 (4.2x) |
| a cube per 64 tokens | 1.000 | 0.991 | 0.884 | 0.606 | 0.413 | 0.256 | 40,960 (2.4x) |
| a cube per 128 tokens | 1.000 | 0.989 | 0.878 | 0.565 | 0.269 | 0.139 | 24,576 (1.4x) |

- With selection from the cubes alone, a cube per 32 tokens does as well as with key selection (0.671 vs 0.618
  at 256 pairs); a cube per 16 tokens loses (0.624 vs 0.918): with many small cubes, telling the right one
  from its read energy is harder. Recall keeps growing with the number of cubes up to 32-token chunks.
- **At memory comparable to attention's (128-token chunks, 1.4x) the cubes are no better than one cube**
  (0.139 at 256 pairs vs attention's 1.000). These dense, learned cubes do not compress associations better
  than attention's keys and values; growing them helps recall only at several times attention's memory.
- What could change that: cells stored in fewer bits (ternary cells are 2 bits against 16-bit caches: a cube
  per 16 tokens at 2 bits stores as many bits as attention), and larger sparse cubes (section 1's hand-built
  memory holds ~1,200 bits per association). Both untested here.


## 33. Chunk cubes stored in fewer bits (`mqar.py --eval-bits`)

Section 32's memory-honest chunked models (cube-only selection, curriculum to 256 pairs) retrained, then
evaluated with every completed chunk's cube materialized and stored in fewer bits per cell (per cube: 2 bits =
ternary cells times the mean |cell|; 3-8 bits = symmetric uniform levels times max |cell|); the current chunk is
read exactly. No quantization-aware training. Recall at 64 / 128 / 256 pairs, and the bits each head stores at
256 pairs against attention's 16-bit keys and values (17,408 numbers = 278,528 bits = 1x)
(`results/mqar_quant_*.txt`):

| chunk | exact | 8 bits | 4 bits | 3 bits | 2 bits (ternary) | bits stored at 4 / 2 bits per cell |
|---|---|---|---|---|---|---|
| 16 tokens | .872 / .760 / .624 | .872 / .761 / .624 | .866 / .751 / .612 | .819 / .703 / .554 | .633 / .428 / .249 | 2.0x / 1.0x |
| 32 tokens | .912 / .825 / .671 | .912 / .825 / .672 | .901 / .819 / .640 | .864 / .758 / .583 | .749 / .539 / .297 | 1.06x / 0.53x |
| 64 tokens | .606 / .413 / .256 | .607 / .414 / .256 | .573 / .380 / .227 | .484 / .307 / .181 | .519 / .299 / .163 | 0.59x / 0.29x |

(Attention: 1.000 at every size, section 32.)

- 8-bit cells are lossless and 4-bit cells nearly (-0.01 to -0.03); ternary cells cost a lot (0.62 -> 0.25 at
  256 pairs for 16-token chunks) without training for them.
- **At equal bits the cubes still lose to attention**: a cube per 32 tokens at 4 bits stores about as many
  bits as attention's 16-bit cache and recalls 0.64 against 1.00; a cube per 16 tokens in ternary cells stores
  exactly as many bits and recalls 0.25. And attention's cache itself quantizes to 4 bits in practice.
- Conclusion for exact in-context recall: these dense learned cubes do not store associations more compactly
  than attention, even with low-bit cells. Their strengths in this work are elsewhere (stable reasoning and
  clean, durable fact deletion, sections 28-31); long-context recall is a job for attention layers in a
  hybrid, or for a different memory (large sparse cubes, explicit writes), not for growing these cubes.
- Untested: training with ternary cells (quantization-aware), which could recover part of the 2-bit loss.

## 34. Training with ternary cube cells (`mqar.py --train-bits`)

Section 33 quantized cubes trained in full precision. Here the completed chunk cubes are read from their
quantized version during training as well (straight-through gradients, as BitNet trains ternary weights):
2 bits = ternary cells times the cube's mean |cell|. Same task (fused MQAR, curriculum to 256 pairs, cube-only
selection, 8k steps). Recall at 256 pairs, read with exact / 4-bit / ternary cubes (`results/mqar_qat_*.txt`):

| chunk | trained with | exact | 4 bits | ternary | bits stored (vs attention's 16-bit cache) at the trained precision |
|---|---|---|---|---|---|
| 16 | full precision (s. 33) | 0.624 | 0.612 | 0.249 | |
| 16 | **ternary** | 0.495 | 0.490 | **0.525** | 1.0x |
| 32 | full precision (s. 33) | 0.671 | 0.640 | 0.297 | |
| 32 | 4-bit | 0.699 | **0.675** | 0.310 | 1.06x |
| 32 | **ternary** | 0.379 | 0.335 | **0.468** | 0.53x |
| 64 | full precision (s. 33) | 0.256 | 0.227 | 0.163 | |
| 64 | **ternary** | 0.387 | 0.372 | **0.359** | 0.29x |

(Attention: 1.000 at 256 pairs, 1.0x. One full-precision cube: 0.122 at 0.47x.)

- **Training for ternary cells recovers about half of the ternary loss**: 0.25 -> 0.53 (16-token chunks),
  0.30 -> 0.47 (32), 0.16 -> 0.36 (64). The models adapt to ternary storage: read in ternary they do better
  than read exactly.
- For 64-token chunks ternary training beats full-precision training outright (0.36-0.39 vs 0.26): the
  ternary cells seem to act as a regularizer when each cube holds many pairs.
- **4-bit training is free** (0.675 at 4 bits vs 0.671 full precision).
- **Per bit, cubes still lose to a full attention cache** (0.53 vs 1.00 at equal bits). But at small budgets
  they hold more than a single cube: ternary cubes per 64 tokens recall 0.36 at 0.29x attention's bits, where
  one full-precision cube recalls 0.12 at 0.47x. A fair low-budget baseline is attention restricted to the same
  bits (a sliding window, or a 4-bit cache over fewer tokens): untested.
- One seed per cell.

## 35. Cubes against attention at the same memory budget (`mqar.py --window / --kv-bits`)

Attention given the same bits as the ternary-trained cubes of section 34, spent two ways: a sliding window of
the last W tokens at 16 bits, or the full context with keys and values stored in fewer bits (trained
straight-through, like the cubes). Same task (fused MQAR, curriculum to 256 pairs, 8k steps); recall at 256
pairs; budget = bits per head relative to a full 16-bit attention cache (`results/mqar_budget_*.txt`):

| budget | ternary-trained cubes (s. 34) | attention, 16-bit sliding window | attention, quantized cache, full context |
|---|---|---|---|
| 0.125x | | | **1.000** (2-bit / ternary keys and values) |
| 0.25-0.29x | 0.359 (a cube per 64 tokens) | 0.278 (79 tokens) | **1.000** (4-bit, 0.25x) |
| 0.53x | 0.468 (a cube per 32 tokens) | 0.530 (144 tokens) | |
| 1.0x | 0.525 (a cube per 16 tokens) | 1.000 (full) | |

- Against a 16-bit sliding window the cubes win at the smallest budget (0.36 vs 0.28) and lose above it:
  the window sees a fraction of the pairs perfectly, the cubes all of them blurrily.
- **But attention with a quantized cache beats everything**: with ternary keys and values it recalls 1.000 at
  every size up to 256 pairs at 0.125x the bits, less memory than any cube setup tested (best 0.36-0.53).
  Ternary storage helps attention's cache far more than it helps the cubes.
- Conclusion of sections 31-35: for exact in-context recall, a ternary attention cache is the efficient memory;
  learned triadic cubes, fixed, chunked or low-bit, do not compete. The triadic memory's demonstrated value in
  this work is as a fact store (sections 28-31: stable generalization in reasoning, surgical and durable
  deletion), next to attention, not as a replacement for its cache. Long context for a ternary model: attention
  with ternary keys and values (cf. 2-bit KV-cache methods such as KIVI).
- One seed per cell.

## 36. The recommended architecture: a ternary attention cache next to triadic fact stores (`reason.py --kv-bits 2`)

Section 35's conclusion as a model: attention whose keys and values are ternary (2 bits, trained
straight-through), with triadic FFNs as the fact store, on the CoT two-hop task (section 28's setup, seed 0),
then pruning and the relearning attack (sections 30-31). OOD over the evaluations from 4k steps on
(`results/reason_cot_kv2_*.txt`, `prune_kv2_*.txt`, `relearn_kv2_*.txt`):

| mixers / FFNs (all with ternary keys and values) | OOD median (min) | final | other facts kept after pruning | deleted facts back: unrelated fine-tuning / relearning half |
|---|---|---|---|---|
| attn, attn / mlp, mlp (standard transformer) | 0.887 (0.015) | 0.020 | 0.858 | 0.20-0.25 / 0.15-0.20 |
| **attn, attn / tri, tri** | **0.990** (0.117) | 0.990 | **0.999** | **0.00-0.05 / 0.00-0.10** |
| attn, tripos / tri, tri | 0.958 (0.122) | 0.995 | 0.998 | 0.00 / 0.05-0.25 |
| attn, tripos / tri, tri, ternary triadic codes (`--tern`) | 0.948 (**0.724**) | 0.955 | 0.999 | **0.60-0.70 / 0.65-0.85** |

- **A ternary attention cache costs nothing**: the hybrids reason as well as with full-precision caches
  (median 0.96-0.99, final 0.99-0.995; section 30-31: 0.91-0.96), and it does not fix the standard
  transformer's collapse (final 0.020).
- **Attention + ternary cache + triadic FFNs is the best model of this work**: OOD median 0.990, pruning keeps
  99.9% of other facts, and deleted facts stay deleted (0-5% back under unrelated fine-tuning, 0-10% under a
  relearning attack).
- **Ternary triadic codes make generalization the most stable (never below 0.72) but deletion shallow**: the
  edit forgets the facts at '?' but chains using a deleted fact as the second hop still answer it (0.51 at the
  edit strength that forgets every fact), and any further fine-tuning brings 60-85% back. With thresholded codes
  the facts are spread over cells the edit does not reach; the edit hides them rather than removes them.

**Seeds 1-2 of the recommended model** (attn, attn / tri, tri, ternary keys and values):

| seed | OOD median (min) | final | other facts kept after pruning (lr 0.3) | deleted facts back: unrelated fine-tuning / relearning half |
|---|---|---|---|---|
| 0 | 0.990 (0.117) | 0.990 | 0.999 | 0.00-0.05 / 0.00-0.10 |
| 1 | 0.978 (0.169) | 0.931 | 0.999 | 0.00-0.05 / 0.10-0.15 |
| 2 | 0.972 (0.795) | 0.970 | 0.999 | 0.05 / 0.05-0.15 |

All three seeds: OOD median 0.97-0.99, pruning keeps 99.9% of other facts, deleted facts mostly stay deleted
(0-5% back under unrelated fine-tuning, up to 15% under a targeted relearning attack). Real-text run:
`uv run python -m triadic.train_memory --mixer attn --ffn tri --kv-bits 2 --tokens 1e6 --lr 1e-3` (MLX, Apple
Silicon; `--kv-bits` is not yet run).

## 37. Implicit two-hop reasoning with enough inferred facts (DiscoLoop rerun)

Section 28's implicit runs never left the memorization phase (4 trained two-hop questions per ID fact). Rerun
with 20 relations and 90% of the ID two-hop questions trained: 36,000 two-hop questions, 18 per ID fact
(Wang et al.'s grokking regime), 4,000 facts, 30k steps at lr 1e-3, on section 36's model (attention with
ternary keys and values + triadic FFNs), answering directly (no CoT). Accuracy per loop readout at 30k steps
(`results/reason_implicit_r18_*.txt`):

| loops, hand-off | facts (loop 1 / 2) | train two-hop (1 / 2) | held-out ID two-hop (1 / 2) | OOD two-hop (1 / 2) |
|---|---|---|---|---|
| 1 | 0.984 | 0.970 | 0.938 | 0.012 |
| 2, none | 0.189 / 0.981 | 0.176 / 0.979 | 0.147 / 0.943 | 0.016 / 0.018 |
| 2, soft Φ (learned gate) | 0.234 / 0.995 | 0.164 / 0.977 | 0.163 / 0.948 | 0.007 / 0.006 |
| 2, hard (argmax, straight-through) | 0.191 / 0.987 | 0.155 / 0.977 | 0.153 / 0.947 | 0.000 / 0.004 |

- **With enough inferred facts the model composes in distribution**: held-out ID two-hop 0.94-0.95 (section 28:
  0.32-0.36), reached by 10k steps.
- **But nothing generalizes OOD** (0.4-1.8%, chance ~0.5%), loops or not, with or without DiscoLoop's hand-off:
  composing facts only seen alone is not learned implicitly here. DiscoLoop's OOD result does not reproduce in
  this setup (2-layer block, 0.32M parameters, 30k steps, one seed).
- The loops are not used one hop per loop: after loop 1 the model knows only ~20% of the single facts (DiscoLoop's
  loop 1 answers every fact), so the two loops act as one deeper network, and one loop already composes ID
  questions as well as two.
- Chain of thought remains the way to OOD composition (section 36: 0.97-0.99).

## 38. Implicit two-hop that generalizes OOD: aligned facts, a supervised first hop, and a re-asked second hop

Section 37's setup (attention with ternary keys and values + triadic FFNs, 18 trained two-hop questions per ID
fact, 2 loops, 30k steps, no generated tokens). Three changes, tested step by step; `loop-1 bridge` = how often
loop 1's readout at '?' is the bridge of a two-hop question (`results/reason_implicit_r18_*`):

- `--bridge-loss W`: loop 1's readout is also trained to give the first hop (the bridge; a fact's answer).
- `--aligned-atoms`: facts written "e r PAD ?", like two-hop questions "e r1 r2 ?" (sections 28-37 wrote
  "PAD e r ?", so an OOD entity's first hop used a layout its facts were never trained in).
- `--phi requery`: loop 2 restarts from "b r2 PAD ?" with b loop 1's answer (argmax, straight-through): the
  second hop asked as a fact. (`reset`: loop 2 restarts from the question with '?' replaced by b.)

| facts | hand-off | bridge loss | held-out ID | OOD | loop-1 bridge, OOD |
|---|---|---|---|---|---|
| "PAD e r ?" | none / soft / hard (s. 37) | 0 | 0.94-0.95 | 0.004-0.018 | |
| "PAD e r ?" | none | 1 | 0.965 | 0.015 | |
| "PAD e r ?" | soft | 1 | 0.997 | 0.005 | |
| "PAD e r ?" | hard | 1 | 0.993 | 0.010 | 0.556 |
| "PAD e r ?" | reset | 1 / 0.3 / 0 | 1.000 / 1.000 / 0.915 | 0.008 / 0.019 / 0.011 | 0.16 / 0.05 at 20k |
| "e r PAD ?" | none (1 / 2 loops) | 0 | 0.921 / 0.959 | 0.004 / 0.001 | |
| "e r PAD ?" | soft | 1 | 0.993 | 0.010 | 0.949 |
| "e r PAD ?" | reset | 1 | 1.000 | 0.008 | 0.98 at 20k |
| "PAD e r ?" | requery | 1 | 0.986 | 0.012 | 0.071 |
| "e r PAD ?" | requery | 0 | 0.976 | 0.000 | |
| "e r PAD ?" | requery | 0.3 | 1.000 | 0.864 | 0.922 |
| **"e r PAD ?"** | **requery** | **1** | **1.000** | **0.979** | **0.988** |

(Section 38's first commit message swapped the soft and hard rows; the table above is right.)

- **Each change fixes one step.** Supervising loop 1 makes in-distribution composition perfect (0.99-1.00) but
  nothing else. Aligning the fact format makes the first hop generalize: loop 1 finds the OOD bridge 88-98% of the
  time (unaligned: 5-56%, and falling during training as it specializes to ID entities). Re-asking the second hop
  in the fact layout makes the second hop generalize: OOD accuracy then follows loop 1's bridge accuracy
  (0.979 of 0.988).
- **With all three, implicit reasoning matches written CoT on OOD questions** (0.979; CoT 0.97-0.99, section 36)
  without generating a token: the intermediate answer lives in the hand-off between loops.
- Each piece is necessary: no bridge loss -> 0.000 OOD (the model decomposes on its own in distribution, 0.976,
  but not in a way that transfers); unaligned facts -> 0.012; additive (soft/hard) or reset hand-offs -> 0.005-0.019.
  The OOD failure of every earlier implicit model came from asking a hop in a layout its facts were never
  trained in.
- What this is: a structured internal CoT. The hand-off is designed (it knows the question layout), and the
  first hop is supervised, as CoT supervises its written steps. It is not DiscoLoop's learned, unsupervised
  composition, which this work did not reproduce. One seed per row.

## 39. Seeds and pruning for the implicit requery model (`prune.py --readout first`)

Section 38's best configuration (aligned facts, bridge loss 1, `--phi requery`) on seeds 0-2, saved, then pruned
(`results/reason_implicit_r18_requery_aligned_bridge_s*.txt`, `prune_requery*_s*.txt`). OOD two-hop over the
evaluations from 4k steps:

| seed | OOD median (min-max) | final | loop-1 OOD bridge, final | held-out ID, final |
|---|---|---|---|---|
| 0 | 0.908 (0.651-0.979) | 0.979 | 0.988 | 1.000 |
| 1 | 0.940 (0.568-1.000) | 0.568 | 0.752 | 1.000 |
| 2 | 0.900 (0.337-1.000) | 0.848 | 0.934 | 1.000 |

Implicit OOD generalization holds on every seed (median 0.90-0.94; seed 0 reproduces section 38 exactly), but
it is not stable: seed 1 ends on a dip (0.568), seed 2 dipped to 0.337 mid-training. The written-CoT model is
steadier (section 36).

**Pruning.** 40 facts retargeted to PAD by plain gradient steps on the last triadic cube only:

- At the last loop's readout (as for CoT models) the edit goes wrong: forgetting the 40 facts at lr 0.03 leaves
  only 0.07-0.27 of the other facts, while chains through the forgotten facts still give the old answer
  (0.97-1.00). In this model a fact's final readout passes through loop 2's degenerate re-query "ans PAD PAD ?",
  so the edit breaks that pass-through for every fact instead of the 40 lookups.
- **At loop 1's readout** (`--readout first`), where the model looks facts up, at lr 0.1:

| seed | forgotten facts | chains through them, hop 1 / hop 2 | other facts kept | other chains kept |
|---|---|---|---|---|
| 0 | 0.000 | **0.000 / 0.000** | 0.992 (0.995 before) | 0.997 (0.999) |
| 1 | 0.000 | 0.003 / 0.000 | 0.840 (0.866) | 0.963 (0.978) |
| 2 | 0.000 | **0.000 / 0.000** | 0.937 (0.955) | 0.981 (0.992) |

- Deleting a fact breaks every implicit chain that uses it, as the first or the second hop: both hops go
  through the same fact lookup, the second via the re-query. Cleaner than the CoT model (0.005-0.03 of chains
  kept their old answer, section 36), at a cost of 0.3-2.6 points of other facts.
- Pruning must target the lookup: the same edit at the wrong readout destroys the model and removes nothing.

## 40. Chain of thought and loops together on the recommended model

Section 36's model (attention with ternary keys and values + triadic FFNs) with written CoT as before, plus 2 loops
of the layer stack and DiscoLoop's hand-off between them (soft, learned gate; or hard argmax), same setup and seeds
(`results/reason_cot_kv2_loop_*.txt`). OOD two-hop median / worst / final over the evaluations from 4k steps:

| seed | CoT alone (s. 36) | CoT + 2 loops, soft | CoT + 2 loops, hard |
|---|---|---|---|
| 0 | 0.990 / 0.117 / 0.990 | 0.989 / **0.792** / 0.992 | **0.996** / 0.599 / 0.992 |
| 1 | 0.978 / 0.169 / 0.931 | 0.974 / 0.051 / **0.997** | |
| 2 | 0.972 / 0.795 / 0.970 | **1.000** / 0.476 / **1.000** | |

- Loops on top of CoT keep the medians (0.97-1.00) and end higher on every seed (final 0.992-1.000 vs
  0.931-0.990), but do not remove the dips (worst 0.05-0.79, as with CoT alone 0.12-0.80).
- The gain is small: CoT already turns each hop into a fact lookup, so the loops have little left to do on a
  two-hop task. Combining them should matter for longer chains, where loops could do the lookups inside each
  written step (untested; needs 3-hop data).
- Held-out ID 1.000 everywhere. One seed for the hard hand-off.

## Open

  writes into the deeper cubes (needs the backward pass through the layers above); a vectorized float exp.

- Learned-code memory: regularize (it overfits by epoch 5), more data, trit-rule training of
  the ternary codes instead of STE + Adam, compare to a small neural trigram model of equal size.

- Trained memory layer: ternary codes break training (section 10). Try a lower lr, a softer
  ternarization (e.g. ternarize by threshold rather than top-p), or ternary codes only at
  inference. Longer runs; chunked delta rule for speed.

- LM: a bigger memory (n = 384–512), delta / trit9-s passes instead of plain counts,
  learned output decoding.

- One seed per cell so far; replicate trit9-s and float delta at s = 6.
- Per-plane scale instead of 9-level cells.
- trit9-s in the streaming setup (online writes with its accumulator, then replay).
- Port trit9-s to tern: the trit rule already exists as `trit_update` (`tern/rt_train.c`).
