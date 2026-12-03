# Triadic memory with sparse ternary hypervectors

Numpy simulations of Peter Overmann's Triadic Memory
(https://github.com/PeterOvermann/TriadicMemory, MIT), asking whether sparse **ternary**
hypervectors (p active positions, each ±1) work in place of binary SDRs, and whether the
memory can generalize. Python only, no tern code yet. Every run is capped (`perl -e 'alarm N'`)
and fits in a few hundred MB.

For the separate transformer experiment, see the
[integer looped triadic FFN comparison](../docs/looped_triadic_ffn.md): shared
1/2/4-iteration FFNs versus wider single-pass controls, trained and measured on CPU.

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
uv run --no-project --with numpy python triadic/creating.py edit 300 10 10000,20000 0.1   # Overmann's TAM, ~3 min
uv run --no-project --with numpy python triadic/creating_gen.py 2,4,6,8 4 bin,tcount,tdelta,ttrit9s  # generalization, ~3 min/s
uv run --no-project --with numpy python triadic/creating_shr.py predict 300 10 64 6000 0.2  # SHRs: bundle | record | predict
uv run --no-project --with numpy python triadic/creating_shr.py schedule 300 10 64 6000 0.2 0,1,2   # trit predictor step rules
uv run python -m tern examples/triadic_predict.tern 300 10 64 6000 200 0 confirm   # the trit predictor in tern
uv run --no-project --with numpy python triadic/creating_shr.py prob 300 10 64 8000 0.7 1 0,1,2   # probabilistic successors
uv run --no-project --with numpy python triadic/creating_shr.py prob 300 10 64 8000 0.9 1 0,1,2 swap   # change to the former alternative
uv run python -m tern examples/triadic_predict.tern 300 10 64 8000 0 0 novel3 900 1 swap
uv run --no-project --with numpy python triadic/creating_shr.py prob2 300 10 64 8000 0.9:1:swap 0,1,2   # rule frontier
uv run --no-project --with numpy python triadic/creating_text.py run <corpus> eta05 2 1000 120000 0 300 soft   # real text, section 50
uv run python triadic/lm_trigram.py 1e6          # needs data/ (symlink) and MLX for the checkpoint
uv run python -m triadic.train_memory --mixer delta --tokens 1e5   # attn | delta | delta-tern
uv run python -m tern.compiler examples/hybrid_train.tern && ./examples/hybrid_train train runs/h tokens=2000000  # section 52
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

**Status: provisional** — the recommendation rests on the synthetic CoT two-hop task (seed 0). On real text it has not shown the advantage: at 10M TinyStories tokens the hybrid is 0.19-0.21 nats/token worse than the matched transformer (docs/modelbench.md), and its pruning / relearning benefits (sections 30-31) were not measured on the d768 models (fact writing was: docs/fact_editing.md, with mixed results). See docs/research_status.md.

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
(0-5% back under unrelated fine-tuning, up to 15% under a targeted relearning attack).

**On real text (TinyStories) it costs 0.19 nats/token against a matched transformer** (`results/hybrid_10m.txt`;
section 25/26's setup: 4 layers, 4 heads, lr 1e-3, batch 8 × 256, val on 64k tokens, seed 0; the triadic FFN's
code size 40, 56 at dim 384; MLX on the Apple GPU, wall time without checkpoints):

| model (`train_memory.py --mixer attn ...`) | params | val 2M | val 10M | time 10M |
|---|---|---|---|---|
| transformer (`--ffn mlp`), dim 192 | 3.34M | **2.773** | **2.106** | 75 s |
| **hybrid** (`--ffn tri --kv-bits 2`), dim 192 | 3.45M | 2.909 | 2.297 | 82 s |
| ternary KV only (`--ffn mlp --kv-bits 2`), dim 192 | 3.34M | | 2.250 | 138 s |
| triadic FFN only (`--ffn tri`), dim 192 | 3.45M | | 2.166 | 93 s |
| transformer, dim 384 | 10.2M | | **2.018** | 166 s |
| **hybrid**, dim 384 | 10.5M | | 2.227 | 179 s |

- The gap: +0.14 at 2M, +0.19 at 10M (dim 192), +0.21 at dim 384. It does not close with training or width
  (val at every 10% in the results file: in the 10M runs the hybrid is behind at every checkpoint).
- **Most of it is the ternary cache**: ternary keys and values alone cost 0.144, the triadic FFN alone 0.060, both
  0.191 (about additive). The two-hop task of sections 28-36 needed exact lookups that a 2-bit cache keeps; language
  modelling uses the fine values of the cache, which absmean ternarization (one scale per head vector) loses.
- The triadic FFN in place of the MLP costs 0.06 here (section 24 found it level with delta mixing at 2M).
- The transformer reproduces sections 25-26 (2.106 / 2.018 vs 2.107 / 2.017).

Checkpoints (every 10% and the final weights, with `--resume` state: weights, AdamW state, sampler):
`runs/{hybrid,transformer}-d192-{2m,10m}`, `runs/{hybrid,transformer}-d384-10m`, `runs/attn-kv2-mlp-d192-10m`,
`runs/attn-tri-d192-10m` (in the main checkout, not committed). The tern GPU evaluation of these models with
modelbench, next to the bigram baseline, is in docs/modelbench.md ("Results: the recommended hybrid").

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

## 41. Ternary cells in Overmann's Topological Associative Memory (`creating.py`)

Overmann's "Creating Intelligence" (arXiv:2606.31819, 2026; code: the `creating-intelligence` package, MIT) builds
its circuits (auto-associative, temporal, predictor, associator nodes) on one kernel, a **dyadic** memory: each
pair of active bits of A addresses a hidden node whose bit row over B is OR-ed with B on a write. A read sums the
query's pair rows, applies kWTA (k = p, threshold Tq(Tq-1)/2), then repeatedly drops the query bits that do not
support the result until the bits form a clique that agrees on it. Learning only switches bits on. The circuit
layer already sends signed sets (positive elements excite, negative ones inhibit; `resolve_normal`), but they are
resolved before they reach the memory, which stores only excitation. `creating.py` ports his read
(`check`: 400/400 reads identical to his Python backend, clean and noisy) and changes only the cell. n = 300,
p = 10 (his capacity formula: 20,725 associations; default T = 7), 300 queries per cell, one seed.

**Capacity** (`results/creating_capacity.txt`). With positive-only writes a trit or 2-bit-counter cell holds exactly
what a bit holds, so the comparison at equal memory is binary with n = 378:

| load | noise (bits of 10 replaced) | bin, n 300 (1.7 MB) | bin, n 378 (3.4 MB) | int8 counter, n 300 (13.5 MB) |
|---|---|---|---|---|
| 20k | 0 / 2 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 0.880 |
| 30k | 0 / 2 | 1.000 / 0.990 | 1.000 / 1.000 | 0.890 / 0.040 |
| 40k | 0 / 2 | 0.997 / 0.820 | 1.000 / 1.000 | 0.640 / 0.013 |

(4 replaced bits: 0.000 everywhere, as designed: 6 correct bits are below T = 7.) As in section 1, binary wins at
equal bits. Counters are worse here even at 8x the memory: his refinement test (each kept bit contributes at least
|Y|(h-1)) assumes 0/1 cells, and counts from collisions break it.

**Editing** (`results/creating_edit.txt`). Store K facts, then revise 10% to a new value; the old value is removed
by bit_clear (the `Memory_delete` his C source mentions), by decrementing a counter, or by writing -1 (inhibition)
into trit cells. Exact recall, revised -> new / revised -> old / untouched:

| cell | memory | K = 10k | K = 20k |
|---|---|---|---|
| bin, OR only (his write) | 1.7 MB | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 |
| bin, bit_clear | 1.7 MB | 0.853 / 0.000 / 0.663 | 0.677 / 0.000 / 0.473 |
| bin n 378, bit_clear | 3.4 MB | 0.937 / 0.000 / 0.827 | 0.850 / 0.000 / 0.647 |
| **2-bit counter (0..3), binary read** | 3.4 MB | **1.000 / 0.000 / 1.000** | **1.000 / 0.000 / 1.000** |
| trit, old value -1 (clipped add) | 3.4 MB | 0.807 / 0.000 / 0.637 | 0.767 / 0.000 / 0.430 |
| trit, old value set to -1 (inhibit) | 3.4 MB | 0.337 / 0.000 / 0.400 | 0.110 / 0.000 / 0.063 |
| int8 counter | 13.5 MB | 1.000 / 0.000 / 1.000 | 0.987 / 0.000 / 0.993 |

- His memory cannot revise a fact: OR writes leave the old value, and the read of a revised fact fails (the old
  and new values tie). bit_clear removes it but also clears bits that other facts share: a third to a half of
  the untouched facts are lost.
- A **2-bit saturating counter with his binary read** (cell > 0) revises perfectly at both loads: it counts
  how many facts set a bit, so deleting one leaves the others. Same memory as a trit cell, and the read, the
  refinement and the capacity table above are unchanged (cnt2 reads exactly as bin until a
  delete).
- Trit cells are no better than bit_clear (a ±1 cell cannot record that two facts share it), and inhibition is
  worse: a -1 written into a shared cell actively votes against the other facts, and the refinement drops their
  bits.

**Exceptions** (`results/creating_except.txt`). Defaults with overrides: A -> B for 5000 facts, and A plus c context
bits C -> B' for each, written only on the pairs that touch C (the pairs inside A keep the default). Signed cells can
also write -B on those pairs. Exact recall, default (query A) / exception (query A + C):

| c | read | bin | trit, no inhibition | trit, inhibit B | int8, inhibit B |
|---|---|---|---|---|---|
| 2 | single pass | 1.000 / 0.000 | 1.000 / 0.000 | 1.000 / 0.000 | 1.000 / 0.000 |
| 4 | single pass | 1.000 / 0.000 | 1.000 / 0.000 | **0.997 / 0.910** | 1.000 / 0.897 |
| 6 | single pass | 1.000 / 0.897 | 1.000 / 0.913 | 0.970 / 0.907 | 0.997 / 0.887 |
| 4 | his refinement | 1.000 / 0.000 | 1.000 / 0.000 | 0.033 / 0.000 | 0.997 / 0.010 |
| 6 | his refinement | 1.000 / 0.140 | 1.000 / 0.167 | 0.000 / 0.000 | 0.987 / 0.610 |

- The vote is pair counting: 45 pairs inside A for B against 10c + c(c-1)/2 pairs touching C for B' (21 / 46 / 75
  at c = 2 / 4 / 6). Without inhibition the exception needs c = 6 (75 > 45). Inhibition subtracts its pairs from B
  as well, so **c = 4 suffices** (46 against 45 - 46): the one place where the third cell state does something a
  bit cannot.
- His refinement rejects such exceptions for every cell type: it keeps only query bits that all support the result,
  and the A bits support B' only through their pairs with C. In trit cells it also breaks the defaults
  (inhibition zeroes cells that other facts' refinements need). The refinement belongs to clique writes (every
  pair of the pattern written); exceptions written on a subset of pairs need a single-pass read.

Conclusion: in this architecture the useful upgrade is a 2-bit **counter**, not a ternary cell: equal memory,
unchanged reads, exact forgetting and revision (what the integer delta rules of sections 3-7 need as well).
Ternary belongs where his design is already signed: the excitatory/inhibitory element sets of the circuit layer
(a sparse trit vector per signal), and inhibitory writes for exceptions, which need a single-pass read. Untested:
a refinement that tolerates partial cliques, the trit9-s delta rule (section 7) on pair rows, and his circuits
(temporal / predictor) with counter cells on a sequence task.

## 42. Generalization in Overmann's memory (`creating_gen.py`)

Section 2's test (structured city codes, s shared country bits of p = 10; 10 countries x 20 cities, 5 held out per
country; 50 country-level + 50 city-level relations; 15,000 facts) on the dyadic memory of section 41. A is the city
code block-joined with the relation code (Overmann's `multiset_block_join`: 2 x 300 dims, 20 bits), B the value; every
pair of A's 20 bits addresses a row over B (179,700 rows). Binary rules use his read (`bin`: with refinement, `bin1`:
single pass); the others a single-pass top-p of |read| with signs. Delta rules: 4 passes, as in delta.py. Exact recall
held-out city -> country fact / stored city -> country fact / stored city -> own fact (`results/creating_gen.txt`):

| rule | s = 2 | s = 4 | s = 6 | s = 8 |
|---|---|---|---|---|
| bin, his read (OR writes, refinement) | 0.04 / 0.92 / 1.00 | 0.18 / 0.98 / 0.99 | 0.70 / 0.99 / 0.96 | 0.84 / 0.99 / 0.70 |
| bin, single pass | 0.00 / 0.92 / 1.00 | 0.04 / 0.98 / 0.99 | 0.20 / 0.99 / 0.96 | 0.64 / 0.99 / 0.70 |
| counters, binary codes, plain | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.01 / 0.00 |
| counters, ternary codes, plain | 0.00 / 0.00 / 0.00 | 0.02 / 0.00 / 0.00 | 0.00 / 0.02 / 0.00 | 0.02 / 0.01 / 0.00 |
| trit cells (sign of the above) | 0.04 / 0.04 / 0.00 | 0.08 / 0.02 / 0.00 | 0.04 / 0.09 / 0.00 | 0.04 / 0.10 / 0.00 |
| counters, ternary codes, cross pairs only (= the triadic cube) | 0.84 / 0.97 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 |
| delta, binary codes, float | **0.92** / 1.00 / 0.86 | **1.00** / 1.00 / 0.69 | **1.00** / 1.00 / 0.21 | **1.00** / 1.00 / 0.06 |
| delta, ternary codes, float | **0.92** / 1.00 / 0.93 | **1.00** / 1.00 / 0.65 | **1.00** / 1.00 / 0.23 | **1.00** / 1.00 / 0.09 |
| trit9-s, ternary codes, integer | 0.70 / 1.00 / **0.95** | **1.00** / 1.00 / **0.82** | **1.00** / 1.00 / **0.45** | **1.00** / 1.00 / 0.09 |

- **His binary memory generalizes somewhat, more than the binary triadic cube** (section 2: 0.00 / 0.06 / 0.16 / 0.56)
  and keeps the own facts. The refinement is what does it (0.70 against 0.20 at s = 6): it drops the held-out city's
  identity bits, which match nothing, and answers from the country and relation bits that agree. That is
  generalization by partial match. It needs large overlap (s >= 6 of 10).
- **Plain counting fails outright here**, ternary codes and trit cells included, even on stored facts. The block
  join also creates pairs inside a block: relation x relation pairs, written by all 150 facts of a relation, and
  city x city pairs, written by all 100 facts of a city. Counters pile up on those hub pairs and drown the answer;
  OR saturates them into a uniform background, which is why his memory is binary. Keeping only the cross pairs
  (city bit x relation bit) turns the dyadic memory into the triadic cube and gives back section 2's counter
  results exactly (0.84 / 1.00 / 1.00 / 1.00 held out, own facts 0.00).
- **The delta rule gives his memory the triadic generalization** (0.92-1.00 held out at every s): its writes only
  correct the error, so it learns to discount the hub pairs instead of piling onto them. But own facts suffer
  more than in the triadic cube as overlap grows (s = 4: 0.65-0.82 against section 3's 1.00; s = 6: 0.21-0.45
  against 0.79): the hub pairs cost capacity.
- **Ternary codes add nothing over binary codes** under the float delta rule (within noise everywhere). The
  ternary contribution is the integer rule: **trit9-s** (9-level cells, 2-trit accumulator, about one byte per
  cell) is the best memorizer at s = 2-6 (0.95 / 0.82 / 0.45 against float's 0.86-0.93 / 0.65-0.69 / 0.21-0.23)
  and generalizes like float at s >= 4 (0.70 at s = 2), as in section 7.
- So yes, it can generalize like the triadic memory, but it needs the triadic memory's ingredients: counting
  cells trained with a delta rule (or cross-block pairs only). Binary OR plus refinement trades generalization
  for exact one-shot storage. One seed, 300 queries per cell: differences under ~0.05 are noise. The delta rules
  were read single-pass; his refinement assumes 0/1 cells (section 41).

## 43. Sparse holographic representations, binary and ternary (`creating_shr.py`)

Overmann's SHR (`codec` in his `circuits.py`): a random p-of-n set per symbol; bundling is the union; a role is bound
by a fixed random permutation per pathway (`permute` tag, which keeps signs); decoding returns every lexicon symbol
whose overlap reaches T. Inhibitory pathways negate elements and merges cancel them, so the signals between his nodes
are already signed sets, until `resolve_normal` drops the negatives at a memory. The ternary SHR gives each element a
random sign; bundling is the signed sum, decoding the signed dot product. One seed throughout.

**Bundle capacity** (`results/creating_shr_bundle.txt`; n = 1000, p = 10, lexicon of 1000, 200 bundles per k). Members
recovered among the top k by overlap / dot product (in brackets: bundles with all k recovered):

| k | his decode (overlap >= T = 7), exact set | bin union, n | bin union, 2n | signed sum | sign of the sum (trits) |
|---|---|---|---|---|---|
| 20 | 0.685 | 1.000 (1.00) | 1.000 (1.00) | 0.998 (0.97) | 0.999 (0.98) |
| 40 | 0.000 | 1.000 (1.00) | 1.000 (1.00) | 0.968 (0.18) | 0.973 (0.23) |
| 80 | 0.000 | 0.972 (0.10) | 1.000 (0.98) | 0.885 (0.00) | 0.884 (0.00) |
| 160 | 0.000 | 0.645 (0.00) | 0.985 (0.12) | 0.782 (0.00) | 0.756 (0.00) |

- **The binary union is the better bundle.** A member keeps its full overlap p in a union; in a signed sum the
  other members add noise of either sign at its positions, so it can fall below a distractor. The signed bundle
  wins only at k = 160 and only against binary of the same width; binary with the bits of a ternary vector (2n)
  wins everywhere. Clipping the sum to trits costs nothing.
- His fixed-threshold decode fails from k ~ 20 (exact set 0.69): with a large union, distractors reach overlap T too.
  Decoding the top k needs k to be known.

**Role-filler records in an auto-associative memory** (`results/creating_shr_record_k{2,3}.txt`; n = 500, p = 8,
4 roles bound by permutation and bundled into a 32-bit pattern (records whose bound fillers collide are skipped:
with fewer than 32 bits his kWTA, k = 32, returns nothing), stored auto-associatively (binary: his memory and read;
signed: counter or trit cells, pairs weighted by their sign products). The query gives 2 or 3 roles; the completed
pattern is unbound with the missing role's permutation and decoded against the lexicon. Accuracy of the missing filler:

| records | query | bin, his read (7.8 MB) | bin, single pass | counter, signed (125 MB) | trit cells, signed (15.6 MB) |
|---|---|---|---|---|---|
| 8,000 | 3 roles / 2 roles | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 0.990 | 1.000 / 0.993 |
| 16,000 | 3 roles / 2 roles | **1.000 / 0.993** | 1.000 / 0.993 | 1.000 / 0.810 | 0.927 / 0.610 |
| 32,000 | 3 roles / 2 roles | 0.540 / 0.020 | 0.540 / 0.020 | **0.773 / 0.240** | 0.457 / 0.283 |
| 64,000 | 3 roles / 2 roles | 0.000 / 0.000 | 0.000 / 0.000 | 0.077 / 0.017 | 0.213 / 0.127 |

(Up to 8,000 records every variant is at 1.000 with 3 roles; his capacity formula gives ~2,700 exact 32-bit patterns,
but completing a pattern from 16-24 of its bits is far more tolerant.)

- Below capacity his binary memory is the best and the smallest: 1.000 / 0.993 at 16,000 records where trit cells
  are at 0.93 / 0.61 with twice the bits.
- Past capacity the signed memories degrade more gracefully (32,000: counters 0.77, binary 0.54; 64,000: trit cells
  0.21 / 0.13, binary 0). Counting keeps evidence that OR saturates away. At equal memory binary would have about
  twice the pairs (n ~ 630) and likely keep that lead; not run.
- Holographic binding itself works the same in both: the permutation is lossless, and unbinding a completed pattern
  recovers the filler whenever the completion is right.

**His predictor with a signed residual** (`results/creating_shr_predict.txt`; n = 300, p = 10, 64 symbols; context =
the current symbol, target = the next; at step 3000 half of the successors change; with probability 0.2 the next
symbol is random, which is written but not scored). Variants: his predictor (OR writes); signed counters, plain writes;
counters or trit cells written with his residual multiset(target, -prediction), i.e. unpredicted elements excite,
wrongly predicted ones inhibit, correct ones write nothing; and the delta rule with step 0.25. Accuracy:

| jumps | window | bin (his) | counter | counter, residual | trit cells, residual | delta 0.25 |
|---|---|---|---|---|---|---|
| 0 | before the change | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0 | 100-500 after, changed successors | 0.603 | 0.080 | **1.000** | **1.000** | 0.942 |
| 0 | end, changed successors | 0.604 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.2 | before the change | 0.079 | 1.000 | 0.784 | 0.782 | **1.000** |
| 0.2 | first 100 after, changed | 0.119 | 0.000 | **0.452** | **0.452** | 0.119 |
| 0.2 | 100-500 after, changed / kept | 0.047 / 0.053 | 0.000 / 1.000 | 0.759 / 0.828 | 0.759 / 0.828 | **0.765 / 1.000** |
| 0.2 | end, changed / kept | 0.000 / 0.039 | 0.455 / 1.000 | 0.808 / 0.786 | 0.803 / 0.786 | **1.000 / 1.000** |

(Section 44 adds two integer variants and a 0.4 jump rate to the same runs.)

- **His OR predictor cannot tell a transition seen 40 times from one seen once.** With 20% random transitions every
  context collects ~9 random successors at equal strength and the read fails (0.08 before the change; 1.000 without
  noise). Without noise it half-adapts to a change (0.60: old and new successor tie).
- **The signed residual, written into trit cells, adapts fastest**: 1.000 on changed successors without noise, 0.452
  in the first 100 steps after the change with noise, against 0.12 for everything else. Trit cells do as well as
  counters here. It is his own inhibition, fed into the memory instead of dropped.
- But a full residual write overwrites: it remembers the last successor seen, so with noise it settles at ~0.80
  (one minus the jump rate) on every transition. The delta rule with a small step averages: slower in the first 100
  steps (0.12), then 1.000 on everything. Section 44 does the small step with integer cells.

Summary: the ternary SHR is not a better code (binary unions bundle better; binary memory completes records better
below capacity, at half the bits). Signs pay off where his circuits are already signed: feeding the inhibitory
residual into trit or counter cells turns his predictor into an error-driven learner that tolerates noise and
adapts to change, which OR writes cannot. Section 44 runs the follow-ups (integer small steps, binary at equal memory,
bundles of bundles).

## 44. SHR follow-ups: integer small steps, equal memory, bundles of bundles (`creating_shr.py`)

**The trit rule in his predictor** (`results/creating_shr_predict.txt`, same runs as section 43). The memory's error,
z - estimate (estimate = read / number of pairs), times η = 1 goes into a 2-trit accumulator per cell (-4..4, decay
0.05, stochastic rounding); when it passes ±2 the cell steps by one level and the accumulator resets (delta.py's trit
rule without the pass schedule). `trit9`: 9-level cells; `trit3acc`: plain trit cells (-1, 0, +1) with the accumulator.
Accuracy:

| jumps | window | trit cells, residual (§43) | delta 0.25 (float) | trit3acc | trit9 |
|---|---|---|---|---|---|
| 0 | 100-500 after, changed | **1.000** | 0.942 | 0.938 | 0.938 |
| 0.2 | before the change | 0.782 | **1.000** | **1.000** | **1.000** |
| 0.2 | first 100 after, changed / kept | **0.452** / 0.891 | 0.119 / **1.000** | 0.024 / **1.000** | 0.048 / **1.000** |
| 0.2 | 100-500 after, changed / kept | **0.759** / 0.828 | **0.765 / 1.000** | 0.694 / **1.000** | 0.694 / **1.000** |
| 0.2 | end, changed / kept | 0.803 / 0.786 | **1.000 / 1.000** | **1.000 / 1.000** | **1.000 / 1.000** |
| 0.4 | before the change | 0.613 | 0.974 | **0.993** | 0.974 |
| 0.4 | 100-500 after, changed / kept | 0.525 / 0.589 | **0.689** / 0.938 | 0.549 / **1.000** | 0.566 / 0.973 |
| 0.4 | end, changed / kept | 0.613 / 0.665 | 0.988 / 0.969 | **1.000 / 0.975** | **1.000** / 0.957 |

(His OR predictor at 0.4: 0.05-0.08 overall, 0.000 on changed transitions.)

- **Integer ternary cells with an accumulator match the float delta rule**: 1.000 on everything by the end at 20%
  noise, 0.975-1.000 at 40%, where the full-step residual settles at 0.61-0.67.
- **Three cell levels are enough here**: trit3acc equals trit9 (equal at 0 and 0.2, slightly better at 0.4). The
  averaging lives in the accumulator, not in the cell. With p = 10 a symbol's read sums 45 pair rows, so ±1 cells
  already give a graded estimate. (In the generalization test, section 7, 9 levels were needed: there 15 siblings
  push one cell the same way.)
- The price is speed: the accumulator needs ~3 consistent errors before a cell moves, so the first 100 steps after a
  change are the slowest of all (0.02-0.05 on changed transitions; full-step residual 0.45). A schedule (large η
  on surprise, small when the prediction is stable) would combine the two; not tried.
- State per cell: a trit and a 2-trit accumulator, 3 trits (~5 bits), all integer apart from the random numbers of
  stochastic rounding.

**Binary at equal memory in the record test** (`results/creating_shr_record_bin630.txt`). Section 43's trit cells at
n = 500 use 2 bits per cell (15.6 MB); binary at n = 630 has the same bits. Accuracy of the missing filler, 3 roles /
2 roles known:

| records | bin n 500 (7.8 MB) | **bin n 630 (15.6 MB)** | trit cells n 500 (15.6 MB) | counters n 500 (125 MB) |
|---|---|---|---|---|
| 16,000 | 1.000 / 0.993 | **1.000 / 0.987** | 0.927 / 0.610 | 1.000 / 0.810 |
| 32,000 | 0.540 / 0.020 | **1.000 / 0.970** | 0.457 / 0.283 | 0.773 / 0.240 |
| 64,000 | 0.000 / 0.000 | **0.943** / 0.113 | 0.213 / **0.127** | 0.077 / 0.017 |

At equal memory binary wins clearly (32,000 records: 1.000 / 0.970 against 0.457 / 0.283), and beats counters at
8x the memory. Section 43's graceful degradation of the signed memories was a comparison at unequal memory.

**Bundles of bundles** (`results/creating_shr_nested.txt`; n = 1000, p = 10, lexicon 1000). k2 groups of k1 symbols;
each group is bundled, bound by its own permutation, and the groups are bundled again. Query: unbind one group and
decode its top k1. Members recovered:

| k1 | k2 | bin union, n | bin union, 2n | signed sum | sign of sum (trits) |
|---|---|---|---|---|---|
| 5 | 8 | 0.999 | 1.000 | 0.939 | 0.949 |
| 5 | 16 | 0.693 | **0.999** | 0.683 | 0.710 |
| 10 | 8 | 0.799 | **0.998** | 0.762 | 0.767 |
| 10 | 16 | 0.079 | **0.807** | 0.465 | 0.417 |

- The same as flat bundles (section 43): binary at the bits of a ternary vector wins every cell. A signed sum beats
  binary of the same width only when the union saturates (160 symbols, 80% of the bits set: 0.47 against 0.08).
- Nesting by permutation costs nothing beyond the total number of bundled symbols: unbinding scrambles the other
  groups into noise. (The `flat` column of the results file scores members among the top k1·k2 of the whole bundle,
  where the other groups' members count as hits; it is not comparable and is left out here.)

Overall, for Overmann's architecture: keep binary SHRs and binary cells for storage and bundling (better at equal
memory everywhere tested); use signed cells for learning, where his circuits already produce the sign. A trit cell
with a 2-trit accumulator, written with the prediction error, turns his predictor into a noise-tolerant learner that
adapts to change, matching float.

## 45. A step schedule for the trit predictor: confirm before overwriting (`creating_shr.py schedule`)

Section 44's trit cells with an accumulator learn like the float delta rule but are the slowest right after a change.
On the first visit to a context after a change, a real change and a random jump look the same (one surprising
successor); the earliest a noise-robust rule can switch is the third visit, after the new successor has been seen
twice. Rules for the accumulator step η (a cell flips when |u| > 2): η = 1 (~3 consistent errors), 1.5 and 2 (two),
3 (one: the same as the full residual write of section 43); **confirm**: η = 1, but η = 3 when a context's miss repeats
the successor of its previous miss (one symbol of state per context, cleared on a hit). Trit cells (-1, 0, +1), seeds
0-2, accuracy on the k-th visit to a context after the change (`results/creating_shr_schedule.txt`):

| jumps | rule | before the change | changed: visit 2 / 3 / 4 / 6+ | kept: visit 6+ |
|---|---|---|---|---|
| 0 | η = 1 | 1.000 | 0.00 / 0.00 / 0.97 / 1.00 | 1.00 |
| 0 | η = 1.5, confirm | 1.000 | 0.00 / **1.00** / 1.00 / 1.00 | 1.00 |
| 0 | η = 3 (overwrite) | 1.000 | **1.00** / 1.00 / 1.00 / 1.00 | 1.00 |
| 0.2 | η = 1 | 0.997 | 0.00 / 0.01 / 0.48 / 1.00 | 1.00 |
| 0.2 | η = 1.5 | 0.973 | 0.00 / 0.67 / 0.91 / 0.97 | 0.98 |
| 0.2 | η = 2 | 0.935 | 0.07 / 0.77 / 0.91 / 0.91 | 0.93 |
| 0.2 | η = 3 (overwrite) | 0.795 | 0.82 / 0.79 / 0.83 / 0.79 | 0.81 |
| 0.2 | **confirm** | **0.997** | 0.00 / **0.63** / 0.75 / **0.99** | **1.00** |
| 0.2 | delta 0.25 (float) | 0.996 | 0.00 / 0.30 / 0.81 / 1.00 | 1.00 |
| 0.4 | η = 1 | 0.990 | 0.00 / 0.11 / 0.41 / 0.97 | 0.99 |
| 0.4 | η = 1.5 | 0.878 | 0.08 / 0.60 / 0.70 / 0.87 | 0.91 |
| 0.4 | η = 3 (overwrite) | 0.619 | 0.70 / 0.63 / 0.67 / 0.62 | 0.60 |
| 0.4 | **confirm** | **0.981** | 0.02 / **0.51** / 0.52 / **0.97** | **0.99** |
| 0.4 | delta 0.25 (float) | 0.960 | 0.05 / 0.44 / 0.60 / 0.96 | 0.97 |

(60-80 changed samples per visit and noise level: differences under ~0.1 per visit are noise. Kept transitions below
1.00 on the first visit at 0 jumps are contexts first seen after the change: without jumps the walk stays on one
cycle of the old successor map.)

- One fixed η trades speed for stability: each step toward overwriting adapts a visit earlier and loses accuracy
  under noise everywhere (before the change at 40% noise: 0.990 / 0.878 / 0.619 for η = 1 / 1.5 / 3).
- **confirm** gets both: as stable as η = 1 (0.997 / 0.981 before the change, 0.99-1.00 kept) and adapting on the
  third visit like η = 1.5 at 20% noise (0.63 against 0.01 for η = 1). It is better than the float delta rule
  on both counts at 40% noise. The extra state is one pending-surprise symbol per context, a small memory beside
  the cube; integer throughout.
- The third visit is the floor for any rule that ignores single surprises; confirm reaches it at 0 jumps (1.00) and
  is held back with noise only because the confirming visit itself can be a jump.

## 46. The trit predictor in tern (`examples/triadic_predict.tern`)

Section 45's predictor (trit cells, 2-trit accumulators, the confirm schedule) as a tern program, integer only. The
memory is an int8 table of trit cells over the n output positions, one row per pair of the context code's active
positions (row b + a(a-1)/2, Overmann's layout), with a second int8 table of accumulators. One step:

- read: `take_wsum(C, rows, w)` over the K = p(p-1)/2 pair rows, w the products of the pair's signs; predict the
  p largest |r| with their signs (`topk`), decode to the lexicon symbol with the largest dot product;
- write: gather the K rows of cells and accumulators (`take_wsum` with unit weights), then
  U = 19K·A + 20η·w·(K·z - r), which is 20K · (0.95·A + η·w·(z - r/K)) exactly, so the float rule of section 45
  needs no floats; a cell steps where |U| > 40K and its accumulator resets; otherwise A = floor((U + ρ) / 20K)
  clamped to -4..4, ρ uniform in 0..20K-1 from `rand32` (stochastic rounding); write the differences back
  with `scatter_wadd`;
- confirm: η = 3 when a context's miss repeats its previous miss's successor, else 1.

Every random number (codes, successor maps, the walk, the rounding) comes from `rand32`, so
`tests/test_triadic_predict.py` checks the interpreter against a numpy reference of the same integer algorithm on the
same stream, **bit for bit** (every count and the final cell / accumulator sums, three configurations; a
one-constant change in the reference breaks it), plus a behavioural test; the compiled program is compared with the
interpreter on Apple Silicon (skipped elsewhere; not run for this section: the machine was x86-64 Linux).

n = 300, p = 10, 64 symbols, 6000 steps, seeds 0-2 summed, the interpreter (`results/creating_tern_predict.txt`):

| jumps | rule | before the change | changed: visit 3 / 4 / 6+ | kept: visit 6+ | section 45 (numpy, float estimate): visit 3 / 4 |
|---|---|---|---|---|---|
| 0.2 | η = 1 | 0.998 | 0.01 / 0.58 / 0.996 | 0.999 | 0.01 / 0.48 |
| 0.2 | **confirm** | 0.997 | **0.68 / 0.82** / 0.991 | 0.998 | 0.63 / 0.75 |
| 0.4 | η = 1 | 0.984 | 0.04 / 0.19 / 0.967 | 0.986 | 0.11 / 0.41 |
| 0.4 | **confirm** | 0.977 | **0.31 / 0.45** / 0.963 | 0.985 | 0.51 / 0.52 |

- The integer program reproduces section 45 at 20% noise. At 40% confirm's third-visit accuracy is lower than in
  numpy (0.31 against 0.51, ~50 samples each, different random streams: likely noise, possibly the finer stochastic
  rounding); it still adapts several visits before η = 1 at equal stability.
- Speed: the interpreter's `take_wsum` / `scatter_wadd` (tern/tensor.py) widened the whole table to int64 on every
  call (0.03 s / 0.1 s per call on a 13.5M-cell table); they now gather and write only the touched rows, with
  the same results (`tests/test_tensor_wsum.py`, the docs examples): 100 steps 32.6 s -> 4.3 s, a 6000-step run
  ~3 min. The compiled runtime (rt_tensor.c) was not changed.

## 47. Probabilistic successors: when confirm fails, and a rule that knows its alternatives (`creating_shr.py prob`)

Confirm (section 45) assumes one true successor that can change. Here context s is followed by its main successor with
probability q, else by one of m fixed alternatives; half way, half of the contexts get a new main successor. The best
prediction is always the main successor, so a prediction is scored right when it names it, whatever came. Also
measured: flip-flops, how often a context's prediction switches between visits in the 2000 steps before the change.
n = 300, p = 10, 64 symbols, 8000 steps, seeds 0-2 (`results/creating_shr_prob_<q>_<m>.txt`). Trit cells with
accumulators except the delta rules; rules from section 45 plus:

- **adaptive**: η = 0.5; the one-shot write (η = 3) of a repeated surprise only in a context that was reliable when the
  surprises began: a score 0..16, +1 per hit, -3 per miss (it rises where more than 3/4 of the predictions hit), at
  least 8; new contexts start at 0.
- **novel**: adaptive with new contexts trusted (score 16), and no one-shot write when the repeated surprise is the
  one this context produced before the streak: a familiar alternative is not news. State per context: the score,
  the pending surprise and its count, the last surprise.

Before the change / changed contexts on the third visit after it (flip-flops in brackets):

| q, alternatives | delta 0.1 (float) | η = 0.5 | η = 1 | confirm | adaptive | **novel** |
|---|---|---|---|---|---|---|
| 1.0 | 1.000 / 0.93 | 1.000 / 0.00 | 1.000 / 0.00 | 1.000 / **1.00** | 1.000 / 0.07 | 1.000 / **1.00** |
| 0.8, 60 (≈ 20% random jumps) | 1.000 / 0.00 | 0.997 / 0.00 | 0.997 / 0.00 | 0.997 / **0.57** | 0.994 / 0.31 | 0.996 / 0.47 |
| 0.9, 1 | 0.997 / 0.29 | 0.994 / 0.02 | 0.988 / 0.03 | 0.974 (0.017) / **0.80** | 0.975 / 0.37 | **0.995 (0.001) / 0.78** |
| 0.7, 1 | **0.965** / 0.11 | 0.955 / 0.00 | 0.885 / 0.00 | 0.799 (0.123) / **0.56** | 0.860 / 0.07 | **0.951 (0.018)** / 0.22 |
| 0.6, 1 | **0.815** / 0.14 | 0.794 / 0.00 | 0.719 / 0.00 | 0.660 (0.158) / **0.32** | 0.749 / 0.00 | 0.786 (0.050) / 0.07 |
| 0.6, 3 | **0.984** / 0.01 | 0.964 / 0.00 | 0.860 / 0.01 | 0.796 (0.116) / **0.34** | 0.941 / 0.07 | 0.933 (0.026) / 0.10 |

(q = 1.0: without randomness the walk follows the cycles of the successor map, so most contexts it reaches after the
change were never visited before: that row measures learning new contexts. Rows from separate runs share seeds but
not random streams with sections 45-46; differences under ~0.03 before the change and ~0.1 per visit are noise.)

- **Confirm flip-flops on probabilistic contexts.** Two consecutive alternatives (9% of visit pairs at q = 0.7) make a
  one-shot write, the next two main successors write it back: 0.80 instead of 0.96 at q = 0.7, 0.66 instead of 0.79
  at q = 0.6, and 7-8x the flip-flops of η = 0.5.
- **The best fixed step depends on the context's entropy**: η = 1 for near-deterministic contexts, η = 0.5 (or the
  float delta rule at 0.1) for probabilistic ones; no fixed step is good at both, and no fixed step adapts on the
  third visit.
- **A hit-rate gate alone (adaptive) is not the right signal**: a context that is 80% right with diverse noise (a real
  change should switch it) and one that is 70% right with one recurring alternative (it should not switch) have
  similar hit rates.
- **novel** checks what the surprise is: a successor this context has produced before as a surprise is a familiar
  alternative, a new one twice in a row is news. It is as stable as η = 0.5 wherever one alternative recurs
  (0.995 / 0.951 / 0.786 at q = 0.9 / 0.7 / 0.6, flip-flops 0.001-0.050) and switches as fast as confirm on
  near-deterministic contexts (0.78 at q = 0.9, 1.00 for new contexts at q = 1.0); with diverse noise (0.8 over 60) it
  is a little slower than confirm (0.47 against 0.57).
- Limits: it remembers one alternative per context, so with three alternatives it catches only some familiar
  streaks (0.933 against 0.964 for η = 0.5); a real change to a successor that used to be the alternative is
  learned slowly (not measured). A per-context set of seen successors would cover both; it would itself be an
  associative memory (context -> seen successors), which his architecture already has. Not ported to tern
  (examples/triadic_predict.tern implements confirm).

## 48. A change to the former alternative; novel in tern (`creating_shr.py prob ... swap`, `examples/triadic_predict.tern`)

Section 47's novel refuses the one-shot write when the repeated surprise is the context's familiar alternative. Its
blind spot: a real change *to* that alternative. Test: at the change, the changed contexts swap, so the first
alternative becomes the main successor and the old main the alternative. **novel3**: novel, but a familiar
alternative may still switch, after three misses in a row instead of two. Numpy, seeds 0-2, before the change /
changed contexts on visits 3, 4, 5 after it (`results/creating_shr_prob_<q>_<m>_{swap,new}.txt`):

| change | q, alternatives | η = 0.5 | confirm | novel | **novel3** |
|---|---|---|---|---|---|
| swap | 0.9, 1 | 0.995 / 0.02 0.14 0.20 | 0.975 / **0.88 0.92 0.98** | **0.997** / 0.26 0.31 0.42 | 0.990 / 0.32 **0.90 0.91** |
| swap | 0.7, 1 | **0.956** / 0.09 0.16 0.27 | 0.804 / 0.57 0.75 0.83 | **0.951** / 0.10 0.18 0.23 | 0.905 / 0.18 0.28 0.38 |
| swap | 0.8, 60 | 0.997 / 0.00 0.01 0.17 | 0.996 / 0.56 0.70 0.83 | 0.994 / 0.42 0.51 0.74 | 0.994 / 0.42 0.51 0.75 |
| swap | 0.6, 3 | 0.960 / 0.03 0.14 0.23 | 0.810 / 0.49 0.63 0.73 | 0.943 / 0.12 0.20 0.32 | 0.942 / 0.13 0.22 0.31 |
| new | 0.9, 1 | 0.995 / 0.00 0.21 0.33 | 0.975 / 0.80 0.82 0.92 | **0.997 / 0.77 0.81 0.90** | 0.990 / 0.77 0.81 0.90 |
| new | 0.7, 1 | 0.956 / 0.00 0.07 0.23 | 0.804 / 0.46 0.60 0.68 | **0.951** / 0.17 0.17 0.32 | 0.905 / 0.17 0.17 0.32 |

- **The blind spot is real**: a near-deterministic context (q = 0.9) that swaps to its former alternative is learned
  by novel at the slow rate (0.42 on the fifth visit, confirm 0.98), since every repeated surprise is the familiar one.
- **novel3 recovers it one visit later** (0.90 on the fourth visit) and stays nearly as stable as novel at q = 0.9
  (0.990 against 0.997; confirm 0.975).
- **It pays on stochastic contexts**: at q = 0.7 three alternatives in a row (2.7% of visit triples) now switch, so
  0.905 instead of 0.951 before the change. For a context whose main successor is only 70% likely a swap to a 30%
  alternative is itself a weak signal: novel's slow adaptation there (0.23 by the fifth visit, as η = 0.5) is arguably
  the right answer, and novel3 trades 0.05 of steady-state accuracy for 0.15 faster switching.
- With diverse noise (0.8 over 60) or several alternatives (0.6 over 3) the former alternative is rarely the
  remembered one, and novel = novel3. On a change to a new successor ("new") novel3 switches as novel does.
- No rule dominates; the remaining choice is how much a context's past alternative should count as evidence.
  A per-context count of how often each successor was seen (a small associative memory) would let the threshold
  depend on how rare the alternative was, which neither rule can.

**In tern.** `examples/triadic_predict.tern` now has probabilistic successors (main with probability q/1000, else one of
m alternatives), the swap change, and the rules eta05, novel and novel3 (η in halves: U = 19K·A + 10·η2·w·(K·z − r),
the same integers as before for η = 1 and 3). Old arguments give bit-identical output; `tests/test_triadic_predict.py`
compares seven configurations (confirm, η = 1, 3, 0.5, novel and novel3, swap and new changes, with and without random
jumps) with the numpy reference bit for bit. Full size in the interpreter, n = 300, p = 10, 64 symbols, 8000 steps,
no jumps, swap, seeds 0-2 (`results/creating_tern_predict_swap.txt`):

| q | rule | before the change | changed: visit 3 / 4 / 5 / 6+ | kept: 6+ |
|---|---|---|---|---|
| 0.9 | confirm | 0.975 | **0.81 / 0.96 / 1.00** / 0.98 | 0.99 |
| 0.9 | novel | **1.000** | 0.02 / 0.11 / 0.26 / 0.98 | 1.00 |
| 0.9 | novel3 | 0.997 | 0.07 / **0.76 / 0.86** / 0.99 | 1.00 |
| 0.7 | novel | **0.948** | 0.18 / 0.20 / 0.24 / 0.92 | 0.95 |
| 0.7 | novel3 | 0.912 | 0.26 / 0.35 / 0.39 / 0.89 | 0.91 |

The integer program reproduces the numpy result (80-90 changed samples per visit).

## 49. More step rules: sequential tests and a fast + slow memory pair (`creating_shr.py prob2`)

Section 48 left the question of how much a context's past alternatives should count as evidence. Four more rules,
on the sequences of sections 47-48 (`prob2`: each rule now has its own random stream, so adding a rule does not
change the others' numbers; the sequence and seeds are shared; seeds 0-2):

- **sprt**: each context keeps a leaky count of its successors (decay 1/16 per visit, +256 per observation), an
  estimate f(x) of how often x follows it. A repeated surprise x makes the one-shot write after k repeats, the
  smallest k >= 2 with f(x)^k < 0.02, so a chance run of k is unlikely (never seen or 10%: 2; 30%: 4; 40%: 5; f taken
  when the streak begins). Base η = 0.5.
- **sprt-a**: the same, with a false-alarm budget per visit: the smallest k with Σ f(y)^k < 0.005 over all the
  context's other successors (all but the current prediction), so that *any* alternative running k times by chance
  stays rare (q = 0.9 with one alternative: 3; 0.7: 5; three alternatives at 13%: 4).
- **dual**: a fast memory (η = 3, the last successor) and a slow one (η = 0.5) both learn on every visit; each context
  predicts with the one that was right more often there recently (leaky scores s += 16·hit - s/8; ties: slow). The
  complementary-learning-systems arrangement, at twice the memory.
- **dual-h**: dual with hysteresis: scores over a longer window (decay 1/16), the fast memory chosen only when it is
  ahead by two hits.

Before the change (q = main successor probability; m alternatives), flip-flops at q = 0.7, and changed contexts on
the third / fourth visit after the change (`results/creating_shr_prob2_*.txt`, `creating_shr_prob2b_*.txt`):

| rule | before: q 0.9 / 0.7 / 0.6 / 0.6 m 3 / 0.8 m 60 | flip-flops q 0.7 | 3rd / 4th visit: 0.9 swap, 0.9 new, 0.8 m 60 new |
|---|---|---|---|
| η = 0.5 | 0.997 / **0.959** / **0.808** / **0.959** / 0.999 | **0.014** | 0.04/0.12, 0.02/0.23, 0.00/0.00 |
| η = 1 | 0.989 / 0.880 / 0.708 / 0.856 / 0.999 | 0.047 | 0.13/0.53, 0.02/0.64, 0.00/0.55 |
| confirm | 0.976 / 0.808 / 0.650 / 0.801 / 0.999 | 0.117 | **0.81/0.94, 0.72/0.85, 0.70/0.80** |
| novel | **0.997 / 0.953 / 0.801** / 0.940 / **1.000** | 0.016 | 0.21/0.31, 0.68/0.79, 0.50/0.55 |
| novel3 | 0.990 / 0.903 / 0.778 / 0.942 / 1.000 | 0.027 | 0.33/0.76, 0.68/0.79, 0.50/0.55 |
| sprt | 0.971 / 0.860 / 0.738 / 0.730 / 0.998 | 0.033 | 0.65/0.88, 0.72/0.85, 0.70/0.80 |
| sprt-a | 0.987 / 0.917 / 0.780 / 0.953 / 0.998 | 0.022 | 0.44/0.78, 0.42/0.69, 0.16/0.57 |
| dual | 0.987 / 0.901 / 0.749 / 0.926 / 0.988 | 0.124 | 0.79/0.78, 0.75/0.79, 0.50/0.66 |
| dual-h | 0.996 / 0.954 / 0.794 / 0.959 / 0.999 | 0.032 | 0.15/0.31, 0.09/0.33, 0.02/0.09 |

(~70-90 changed samples per visit: differences under ~0.1 per visit and ~0.01-0.02 before the change are noise.)

- **sprt tests each surprise on its own and is too eager**: with three 13% alternatives each needs only two repeats,
  and over ~60 visits the false switches add up (0.730, worse than everything but confirm). Budgeting false alarms
  over all alternatives (sprt-a) fixes it (0.953) and gives a single knob, α.
- **dual switches as fast as confirm on near-deterministic contexts** (0.79 on the third visit after a swap) and holds
  them (0.987), but its arbitration flips on noisy contexts (flip-flops 0.124 at q = 0.7, like confirm). Hysteresis
  (dual-h) makes it as stable as η = 0.5 and as slow.
- **No rule is best everywhere; the rules sit on one speed-stability frontier.** novel is the most stable
  rule that still switches (0.68 on the third visit to a new successor at q = 0.9) but is blind to swaps; novel3 and
  sprt-a cover swaps by the fourth visit at a cost of 0.01-0.05 in steady state; confirm and dual are the fastest and
  the least stable.
- The frontier is the classic one for change detection in a noisy stream: any rule that switches after k surprises
  pays the chance of k surprises by noise. What moves a rule along it is how well it knows a context's noise: novel
  remembers one alternative, sprt-a a leaky histogram of successors.

Not ported to tern (sprt-a needs a per-context successor histogram, an L x L table here; in Overmann's terms an
associative memory context -> successors, read as counts).

## 50. Real text: next-word prediction on Wikipedia, then news (`creating_text.py`)

Off the toy task. Overmann's predictor on English, word by word, online (each word is predicted, then learned):
120k tokens of Wikipedia prose followed by 66k tokens of news, a domain shift. The text comes with the gensim wheel's
test data (`creating_text.py prep`: the shortened enwiki dump with the markup stripped, and the Lee news corpus;
the machine had no other text source). Tokens: lowercase words and punctuation; the 1000 most frequent Wikipedia
words, everything else one UNK symbol (21% of Wikipedia tokens, 39% of news). Each symbol a random ternary code,
n = 300, p = 10. Context: the last word, or the last two block-joined (Overmann's `multiset_block_join`: 20 bits,
190 pairs over a 600-wide address space). Scored: top-1 accuracy on known targets; no model predicts UNK (it is
still learned and used as context). One seed unless noted (`results/creating_text.txt`). Windows: the last 20k
Wikipedia tokens / news tokens 10k to the end.

| model | 1 word | 2 words |
|---|---|---|
| counts, argmax | **0.200 / 0.180** | 0.184 / 0.187 |
| counts, leaky (decay 1/16 per context visit) | 0.189 / 0.171 | 0.181 / 0.186 |
| counts, backoff (2 words if seen twice, else 1) | | **0.214 / 0.201** |
| his OR memory | 0.018 / 0.013 | 0.063 / 0.048 |
| trit, η = 1 | 0.130 / 0.095 | 0.162 / 0.119 |
| trit, η = 0.5 | 0.129 / 0.097 | 0.160 / 0.116 |
| trit, confirm / novel / sprt-a | 0.131 / 0.092, 0.127 / 0.097, 0.133 / 0.095 | 0.151 / 0.110, 0.150 / 0.108, 0.146 / 0.105 |
| trit, dual | 0.131 / 0.101 | 0.165 / 0.126 |
| trit, η = 1, n = 500 | 0.131 / 0.096 | 0.157 / 0.116 |
| trit, η = 1, two-word memory if confident, else one-word (θ 0.25 / 0.5 / 0.75) | | 0.149 / 0.107, 0.133 / 0.098, 0.130 / 0.095 |
| **soft decode**: his OR memory | | 0.138 / 0.131 |
| soft decode: trit, η = 1 | 0.143 / 0.119 | 0.193 / 0.164 |
| **soft decode: trit, η = 0.5** | 0.171 / 0.163 | **0.201 / 0.184** (seed 1: 0.205 / 0.185) |
| soft decode: trit, dual | | 0.198 / 0.184 |
| soft decode: trit, confirm / novel / sprt-a | | 0.177 / 0.144, 0.184 / 0.169, 0.183 / 0.165 |

(Soft decode: a word's score is its code's dot product with the whole read, argmax over the lexicon, instead of
the top-p signs of the read decoded to the nearest code. Learning is unchanged.)

- **His OR memory fails on text** (0.018): a frequent word is followed by hundreds of different words, its rows fill
  with ones and the read is noise. Trit cells with accumulators learn it (0.13-0.16 with the same decode).
- **The readout was the bottleneck, not the memory.** Decoding only the read's top-p signs, every trit memory was
  0.04-0.07 behind counts, and a wider memory did not help (n = 500: 0.131 against 0.130). Scoring words against the
  whole read (soft decode) lifts the best memory to **0.201 / 0.184, the level of exact two-word counts** and
  0.013-0.017 behind count backoff, in a memory of 179,700 x 300 trits (plus accumulators) that never stores a count.
  The successor distribution was in the read; the top-p code threw it away.
- **With a graded readout the slow step wins**: η = 0.5 over η = 1 (0.201 against 0.193), and every one-shot rule
  costs (confirm 0.177, novel 0.184, sprt-a 0.183). Text is a probabilistic stream, where sections 47-49 found the
  slow step best; the change-detection rules buy nothing on it.
- **Two-word contexts help the memory more than counts** (0.171 -> 0.201 soft, where counts go 0.200 -> 0.184),
  and **the block join is its own backoff**: of the 190 pairs of a two-word context, 45 lie inside the last word's
  block (the one-word context), 45 inside the previous word's and 100 across. A read always mixes one-word and
  two-word evidence, so an explicit fallback to a one-word memory gated by the read's confidence only loses
  (0.130-0.149 against 0.162).
- **The domain shift**: in the first 2k news tokens the soft η = 0.5 memory (0.157) is level with counts (0.151 two
  words, 0.156 one word); the memory adapts to new text as fast as counting does, without a rule for it.
- Limits: one corpus pair, 1000-word vocabulary, one seed for most rows (seed 1 matches seed 0 within 0.004 where
  run); top-1 accuracy only (no perplexity: the memory gives scores, not probabilities); the soft decode multiplies
  the 300-wide read by the 1001 x 300 lexicon (integer, but a dense product per prediction).

## 51. Unlearning: exact for plain writes, and a relearning attack on the approximate ones (`examples/triadic_unlearn.tern`)

Measured the way the LLM unlearning benchmarks (TOFU, MUSE) do: against the memory **retrained** on the
retain set only. m random triples, the first f are forgotten. Plain writes are a sum, so erasing (writing
−Q·z) is exact; delta writes (3 passes) depend on the state, so they can only be unlearned approximately:
`erase` (the plain erase), `to-zero` (2 delta passes towards z = 0, ~ gradient ascent), `to-zero+R` (then one
delta pass over the retain set, ~ GradDiff). Columns: forget / retain exact recall; trace = mean read along
the forgotten z and noise = mean |read| at the forget queries, both as a fraction of a stored triple's;
attack = forget recall after **one weak plain write (Q/4) of the forget set**; control = the same attack on
fresh triples never stored. Interpreter, seed 11, one run; n = 100, p = 5, capacity (n/p)³ = 8000.

m = 2000 (25 %), f = 200:

| storage | memory | forget | retain | trace | noise | = retrained | attack | control |
|---|---|---|---|---|---|---|---|---|
| plain | retrained | 0 | 1000/1000 | 0.00 | 1.47 | | 6/200 | 9/200 |
| plain | erase | 0 | 1000/1000 | 0.00 | 1.47 | **bit for bit** | **6/200** | 9/200 |
| delta | retrained | 0 | 1000/1000 | 0.00 | 1.62 | | 3/200 | 3/200 |
| delta | erase | 0 | 1000/1000 | −0.03 | 0.65 | | **200/200** | 3/200 |
| delta | to-zero | 0 | 1000/1000 | 0.02 | 0.43 | | **200/200** | 3/200 |
| delta | to-zero+R | **199/200** | 1000/1000 | 0.18 | 0.63 | | 200/200 | 2/200 |

m = 6000 (75 %), f = 400 / m = 10000 (125 %), f = 800 (forget recall, retain recall of 1000, attack):

| storage | memory | 75 %: forget / retain / attack | 125 %: forget / retain / attack |
|---|---|---|---|
| plain | trained on all | 393 / 978 / 399 | 605 / 780 / 760 |
| plain | erase = retrained | 0 / 982 / **0** | 0 / 830 / **0** |
| delta | trained on all | 400 / 1000 / 400 | 417 / 701 / 776 |
| delta | retrained | 0 / 1000 / 0 | 0 / 822 / 0 |
| delta | erase | 0 (1 recalled as −z) / 1000 / 0 | 0 (38 as −z) / 539 / 0 |
| delta | to-zero | 0 / 1000 / **400** | 0 / 557 / **800** |
| delta | to-zero+R | **335** / 1000 / 400 | 0 / 893 / 299 |

(Controls 0 everywhere at 75 % and 125 %.)

- **Plain writes unlearn exactly**: the erased memory equals the retrained one bit for bit, at every load, so
  it inherits the retrained memory's resistance to relearning (attack 6 / 0 / 0, the same as never stored).
- **Approximate unlearning looks perfect and is not.** Every method takes forget recall to 0 with retain
  intact (at 25 %), yet one quarter-strength rewrite brings back **every** forgotten triple, while the same
  write of never-stored triples recovers 0–3 %. The trace along z is ~0, so it is not the old content that
  leaks: the forget addresses are **quieter** than in the retrained memory (noise 0.43–0.65 vs 1.62). Delta
  training cancelled the crosstalk at the stored addresses, unlearning removed the content but not that
  cancellation, and a weak write into a quiet spot decodes. A structural trace, invisible to output metrics:
  the cube-level analogue of the LLM relearning and hidden-state findings ("Crossing the Margin Cliff",
  PARS, 2026).
- **Retain replay brings the forgotten facts back** (to-zero+R: 199/200 at 25 %, 335/400 at 75 %): delta
  writes of the retain set undo the to-zero corrections on the shared cells.
- Plain erase on a delta memory over-erases near and past capacity (trace −0.18 / −0.41, 38 triples recalled
  as −z: a sign-flipped leak) and costs retain recall (539 vs 822 at 125 %); to-zero costs it too (557).
- **The price of exactness was small here**: plain vs delta retain recall 978 vs 1000 at 75 %, and past
  capacity plain did *better* (780 vs 701 trained on all). Delta's advantage is consolidation with
  structured codes (sections 3–6), not random triples; the cost there is the next thing to measure.
- One seed, random codes, a one-layer memory. Next: the same protocol on the language model's last cube
  (section 19: plain online writes are exactly erasable; SGD writes are not), structured codes, more seeds.

### 51b. Three seeds, and grouped facts (`triadic_unlearn.tern n p m f seed [s]`)

Seeds 11-13, mean [min-max]. The delta writes now go in a seeded random order (the section 51 tables wrote
batches in storage order), so single numbers moved a little; every conclusion of section 51 holds.

**Random triples** (n = 100, p = 5), attack recall of the forgotten triples (retrained memory in brackets):

| delta writes, unlearned by | 25 % load (200 forgotten) | 75 % load (400 forgotten) |
|---|---|---|
| erase | 197 [3] | 66 [0] |
| to-zero | 200 [3] | 400 [0] |
| to-zero + retain replay | 200 [3], and 197/200 recalled *before* any attack | 400 [0], 320/400 recalled before |

Plain erase equals the retrained memory bit for bit on every seed (attack 8 and 0, as retrained).

**Grouped facts.** 200 cities in 10 groups of 20, codes sharing s of p = 5 positions; each of the first 15
cities of a group stores a group fact and 3 own facts (600 triples), the last 5 store nothing (unseen); 50
cities (5 per group) are forgotten, all 200 of their triples. Recall (own of 300 retained, group of 100
retained, unseen of 50; attack of 200):

| s | memory | retained own | retained group | unseen group | attack |
|---|---|---|---|---|---|
| 0 | plain, erase = retrained | 179 | 48 | 0 | 2 |
| 0 | delta, retrained | **246** | 78 | 1 | 2 |
| 0 | delta, erase | 80 | 31 | 0 | 0 |
| 0 | delta, to-zero | 78 | 28 | 1 | **166** |
| 0 | delta, to-zero + replay | 199 | 64 | 1 | 11 |
| 2 | plain, erase = retrained | 19 | 99 | 47 | 48 |
| 2 | delta, retrained | **135** | 99 | 46 | 49 |
| 2 | delta, erase | 8 | **0** | **0** | 0 |
| 2 | delta, to-zero | 38 | **5** | **1** | **99** |
| 2 | delta, to-zero + replay | 106 | 99 | 46 | 51 |
| 3 | plain, erase = retrained | 1 | 100 | 50 | 50 |
| 3 | delta, retrained | **58** | 100 | 50 | 50 |
| 3 | delta, erase | 1 | **0** | **0** | 0 |
| 3 | delta, to-zero | 18 | **2** | **0** | **70** |
| 3 | delta, to-zero + replay | 47 | 100 | 50 | 50 |

(Forget-set own facts: 0-1 recalled for every unlearned memory. With overlapping codes the retrained memory still
answers the forgotten cities' group fact by generalization, 47-50 of 50, as a model that never saw them would;
so do plain erase and to-zero + replay. The attack's floor is that: ~50 at s = 2-3.)

- **The cost of exactness is real once codes overlap.** Own facts kept by the retrained memories, plain vs delta:
  179 vs 246 at s = 0, **19 vs 135 at s = 2, 1 vs 58 at s = 3**. Plain sums cannot separate an individual's
  facts from its group's (section 2); delta writes can, and they are what cannot be erased exactly. Group facts
  and generalization are the same for both.
- **Approximate unlearning over-forgets shared knowledge.** Erasing or zeroing 50 cities' facts in the delta
  memory wipes the group facts of every other city (0-5 of 100 kept at s = 2-3, retrained: 99-100) and the
  generalization to unseen cities (0-1 of 50, retrained: 46-50): the forgotten cities' group-fact writes
  carried their whole group. Exact erase of plain writes keeps both, since it equals the retrained memory.
- **The relearning leak of to-zero holds with structure**: 166 vs 2 recovered at s = 0, 99 vs 49 at s = 2,
  70 vs 50 at s = 3.
- **Retain replay (~ GradDiff) is the best approximate method here**: close to the retrained memory on every
  column at s = 2-3 (attack 51 vs 49, 50 vs 50), a small leak at s = 0 (11 vs 2). On random triples, though, the
  same replay relearns the forgotten facts outright (197/200, 320/400).
- The control (one weak write of never-stored triples) recovers 130-190 of 200 in this lightly loaded memory:
  read the attack against the retrained row, not the control.

So the trade, in this memory: plain writes give unlearning that is exact, verifiable and leaves shared
knowledge intact, at a large loss of individual facts when codes overlap; delta writes keep those facts, and no
approximate method tried here removes them without either leaving a relearnable trace or destroying shared
knowledge, except retain replay at s >= 2, which needs the whole retain set.

## 52. Training the hybrid in tern (`examples/hybrid_train.tern`)

The recommended model of section 36 (attention whose keys and values are ternary, trained straight-through, and
triadic FFNs; `train_memory.py --mixer attn --ffn tri --kv-bits 2`) trains in tern on the GPU: forward, backward
and AdamW written by hand as tern `gpu kernel`s (docs/LANGUAGE.md §32), one GPU batch per step, checkpoints that
resume bit for bit. From MLX's initialization and on MLX's batches it follows MLX's run; on its own it needs no
Python at all (initialization, data, evaluation, checkpoints in tern).

```sh
uv run python -m tern.compiler examples/hybrid_train.tern
# MLX's init (seed 0) and train_memory.py's window starts, so the run is comparable step for step (optional):
uv run python -m triadic.hybrid_ref init runs/hybrid-tern-init-d192
uv run python -m triadic.hybrid_ref starts runs/hybrid-tern-init-d192/starts_10m.npy --steps 4883
./examples/hybrid_train train runs/hybrid-tern-d192-10m init=runs/hybrid-tern-init-d192 \
    starts=runs/hybrid-tern-init-d192/starts_10m.npy tokens=10000000 lr=0.001
./examples/hybrid_train train runs/my-run dim=192 layers=4 heads=4 ffn_dk=40 tokens=2000000 seed=1   # all in tern
./examples/hybrid_train train runs/my-web corpus=fineweb-edu tokens=2000000 lr=0.002   # another corpus (docs/web_data.md)
./build/chat_attn runs/my-web --text "Once upon a time"         # generate from a run (examples/chat_attn.tern)
uv run python -m triadic.hybrid_ref val runs/hybrid-tern-d192-10m/params.npy runs/hybrid-tern-d192-10m  # in MLX
```

**Design: float32, not integers.** The trainer is a float32 port of `train_memory.py`, not an integer trainer
like `examples/int_tensor_trainer.tern`. Float makes MLX a direct reference: the same initialization and batch give
the same loss and gradient to float32 rounding, and a whole run can be compared step for step, so every piece is
checked against the model the results of sections 24-36 come from. The hybrid's parameters are all float in MLX
(only K and V are ternarized, by the forward pass); an integer version (section 53) needs its own spec (fixed-point
formats for softmax, l2 norms, the cube, a trit or SR rule for every float parameter) and would answer a different
question (can the hybrid train without floats), worth doing next on this base: the integer trainer's pieces (the
`tgpu_*` attention, norms, head; `int_params.tern`'s SR rule for the float parameters; a trit rule for ternary
projections) and the integer triadic reads / writes of `examples/triadic_lm_int.tern` (`take_wsum`,
`scatter_wadd`) cover most of it, with this float trainer as the reference to measure it against.

**What is computed** (`examples/hybrid_model.tern`; N = B·T rows, D = 192, H = 4 heads, F = 40):

- Parameters, gradients and the two AdamW moments are each one flat float32 tensor (3.45M), every parameter a
  range of it, in the order of `hybrid_ref.py names` (MLX's names); q / k / v and the FFN's x / y projections are
  stacked so each pair or triple is one product. Activations are flat buffers too; a matrix operand is an offset
  and strides, so q, k, v inside one (N, 3D) buffer, transposes and attention heads are views.
- Attention: RMSNorm, qkv = h Wᵀ, RoPE on q and k (MLX's non-traditional halves), then K and V to 2 bits as
  `quantize_vec(·, 2)`: s = mean |z| + 1e-12 per head vector, z = s · clip(round(z / s), -1, 1) (|z / s| > 0.5 →
  ±s); causal softmax(q kᵀ / sqrt(dh)) v, the output projection, the residual. **Straight-through**: the
  backward uses the quantized K and V in the products (dQ = dS K̂, dP = dO V̂ᵀ) and passes dK̂, dV̂ unchanged to
  the float k (before RoPE's backward) and v, exactly what `z + stop_gradient(q - z)` does in MLX.
- **Triadic FFN** (float codes, `--ffn tri`): codes x = l2norm(Wx h), y = l2norm(Wy h) (F each), the pair code
  x ⊗ y (F² = 1600) reads the cube C (F², D): out = sqrt(D) (x ⊗ y) C. Backward, as memory operations: the cube's
  gradient dC = sqrt(D) Σ_n (x ⊗ y)_nᵀ dout_n is a write of every token's output error at its pair code (a batch
  of N writes, one product); the codes' gradients are reads of C along one axis: d(x ⊗ y) = sqrt(D) dout Cᵀ, then
  dx_i = Σ_j d(x⊗y)_ij y_j, dy_j = Σ_i d(x⊗y)_ij x_i, then the l2norm's backward (dp = dc / |p| - p (p·dc) / |p|³)
  into the projections. Trained: Wx, Wy, C (and everything else); the cube is a slow memory written only by the
  gradient, as in MLX.
- The tied head and cross-entropy (the gradient of the mean loss written over the logits in place), the
  embedding's gradient from the head plus the gathered rows (added in token order).
- **AdamW** exactly as MLX's (`optim.AdamW(weight_decay=0.1)`, no bias correction; weight decay on every
  parameter) after `clip_grad_norm(1.0)`, and its schedule (linear warmup over 10% from 0, cosine to lr / 10),
  the norm and the update on the GPU: the step never leaves the GPU until the loss is read.

**Kernels** (`examples/hybrid_kernels.tern`, 21 gpu kernels): one general float matrix product (`fmm`: any
offsets and strides, batches over (b, h), an optional residual, causal tile skipping, split-K with an in-order
sum for the weight gradients), RMSNorm forward / backward and its gain's column sums, RoPE + ternary K / V and
RoPE's backward, the causal softmax and its backward, the codes, the pair code and their backward, the
cross-entropy, the embedding gather / scatter, the grad-norm reduction and AdamW (MLX's, and phase0/optim.py's for fine-tuning). exp and log are tern gpu fns
(range reduction and polynomials). Every float operation is IEEE float32 without fused multiply-adds and every
sum has a fixed order (no atomics), so the interpreter's simulation and the GPU give the same bits and a run is
reproducible bit for bit. `launch` now queues inside `gpu_batch_begin` .. `gpu_batch_end` (tern/rt_gpu_lang.m):
the ~150 launches of a step are encoded into the batch's command buffers and the CPU waits once per step (2x
faster than a wait per launch).

**Gradient checks** (`tests/test_hybrid_train.py`; `hybrid_ref.py init / batch / grad / steps / compare`):

| check | result |
|---|---|
| loss and gradient vs MLX, small shapes (V 70, D 32, 2 layers, 2 heads, F 6, T 20) | loss equal to 1e-7, every parameter's gradient within 6e-7 (relative L2) |
| the same, full size (V 8192, D 192, 4 layers, B 8 × T 256), float K / V | loss 9.0438490 vs 9.0438491, all gradients within 2.3e-6 |
| full size, ternary K / V | loss equal to 4e-7; gradients within 4e-6 except q_proj (up to 1e-3: a few K entries at the rounding boundary |z / s| = 0.5 flip between tern and MLX, and dQ = dS K̂ sees the flip) |
| interpreter vs compiled (Metal) | bit for bit |
| finite differences (float K / V), two directions per parameter tensor | within 0.05% of the gradient (h = 0.002), to the float32 noise of the loss |
| 5 AdamW steps vs MLX | losses equal to 1e-6, parameters within 2e-5 |

**Checkpoints.** `RUN/step_NNNNN/params.npy` every 10% of the steps and at the end (kept; flat float32, the layout
above), `RUN/resume/` (params, `adam_m`, `adam_v`, `state.npy` = [step, data PRNG, train ns], the partial train-loss
window; written as `.tmp` and renamed), `RUN/params.npy` at the end, `RUN/cfg.npy` (V D NL H F KVQ B T), `RUN/log.txt`
(`train step tokens loss sec` every 10 steps, `val step tokens loss sec` at every checkpoint). A run that finds
`resume/state.npy` continues from it: stopped at step 12 (`stop=12`) and resumed, it ends with the same parameters,
bit for bit, as without the stop (`test_checkpoint_resume`). `hybrid_ref.py val` evaluates a checkpoint in MLX (the
tern model's own val, 2.89197, is MLX's to 1e-6), `hybrid_ref.py import` brings an MLX checkpoint to tern.

**Runs** (TinyStories, batch 8 × 256, lr 1e-3, MLX's seed-0 initialization and MLX's training windows; val = the
first 64k valid tokens, as `train_memory.py`; MLX: hybrid-mlx's runs, `runs/hybrid-d*`):

| tokens | 0.2M | 0.4M | 0.6M | 0.8M | 1.0M | 1.2M | 1.4M | 1.6M | 1.8M | 2.0M |
|---|---|---|---|---|---|---|---|---|---|---|
| MLX, 2M run | 4.046 | 3.627 | 3.407 | 3.266 | 3.153 | 3.069 | 2.999 | 2.957 | 2.929 | 2.909 |
| tern, 2M run | 4.027 | 3.624 | 3.390 | 3.256 | 3.135 | 3.048 | 2.983 | 2.939 | 2.911 | **2.892** |

| tokens | 1M | 2M | 3M | 4M | 5M | 6M | 7M | 8M | 9M | 10M |
|---|---|---|---|---|---|---|---|---|---|---|
| MLX, 10M run | 3.295 | 2.908 | 2.714 | 2.601 | 2.510 | 2.443 | 2.382 | 2.342 | 2.314 | 2.297 |
| tern, 10M run | 3.299 | 2.902 | 2.720 | 2.598 | 2.510 | 2.445 | 2.381 | 2.339 | 2.308 | **2.293** |
| MLX, d384 (F 56), 10M | 3.264 | 2.927 | 2.737 | 2.601 | 2.495 | 2.415 | 2.337 | 2.290 | 2.248 | 2.227 |
| tern, d384 (F 56), 10M | 3.251 | 2.934 | 2.732 | 2.599 | 2.495 | 2.411 | 2.337 | 2.285 | 2.246 | **2.226** |

(Runs: `runs/hybrid-tern-d192-2m`, `-d192-10m`, `-d384-10m`; MLX's transformers at 10M: 2.106 (d192), 2.018 (d384).)

- The train losses equal MLX's for the first ~40 steps (d192: 8.7001, 7.3082, 5.5794, 4.8038 against 8.7001,
  7.3082, 5.5795, 4.8040; d384 likewise), then the runs drift apart (float rounding, amplified by K / V entries
  flipping at the rounding boundary) and stay within ±0.02 of each other at every checkpoint, ending 0.001-0.017
  apart: the same model and training. One seed; the tern runs ending slightly lower is within run-to-run noise.
- A rerun gives the same parameters bit for bit (fixed sum orders, no atomics).
- Speed (M4 Pro): tern **60k tokens/s** at d192 (2M tokens in 33 s, idle machine; 56k in the 10M run with other
  agents running), 23.5k at d384 (loaded machine); MLX 115-121k at d192 (17.4 s / 82 s), 56k at d384. The 2x is
  the matrix products (~75% of the step at ~2 TFLOPS): tern's gpu kernels keep float32 operations unfused (no
  fused multiply-add) and the simdgroup matrix units integer-only, so that the interpreter defines every bit; MLX
  uses both. The other kernels are ~20%, the CPU waits once per step.

**Fine-tuning (sft) and weighted losses.** `forward_w(X, P, tok, tgt, w, scale)` (`hybrid_model.tern`) makes the
head's gradient that of scale · Σ_n w_n ce_n: per-token weights w (float32, any reals: a 0 / 1 loss mask, or
advantages of either sign for policy-gradient training) and a normalizer chosen by the caller (scale = 1 / max(Σ w, 1)
is `finetune_chat.py`'s masked loss; `forward` is w = 1, scale = 1 / N, the same bits as before). It returns the
unweighted per-token losses; `backward` is unchanged. `hybrid_train sft DIR OUT` runs `finetune_chat.py`'s training
on batches it wrote (`--dump-batches DIR`, docs/chat.md "Fine-tuning in tern"): the masked loss, phase0/optim.py's
AdamW (`adamw_bc`: betas 0.9 / 0.95, bias correction, weight decay 0.1 on matrices only, `decay_of`), clip 1.0, its
cosine (`lr_cos`), rows padded to a multiple of 64 (`with_T`: the buffers of the longest T, used for shorter
batches). `hybrid_ref.py export` writes the result as a train_memory.py run directory.

| check (`tests/test_hybrid_train.py`) | result |
|---|---|
| weighted loss and gradient vs MLX, small shapes, 0 / 1 mask and signed real weights | loss to 1e-7, gradients within 7e-7 (rel L2) |
| weights 1 vs the mean loss | bit for bit |
| 6 sft steps vs MLX (`hybrid_ref.py sftbatch / sft`, two padded lengths) | losses to 1e-6, parameters within 2e-6 |
| interpreter vs compiled, sft | bit for bit |
| `finetune_chat.py --dump-batches` end to end (tiny run): tern's losses vs MLX's; `--dump-only` batches | to 1e-4; identical |
| d384 (`runs/hybrid-d384-10m`), batch 1's weighted gradient | loss 4.6230688 both, gradients within 2.5e-5 |

On `runs/hybrid-d384-10m` with the documented mix (stepwise 0.6 / everyday 0.4, 16 x 256, lr 3.3e-4, 40 steps) the
per-step losses equal MLX's at step 1 (5e-8) and stay within 2e-5 at step 2, 3e-4 by step 4, then drift to at most
7.5e-3 (mean 1.8e-3) over 40 steps. That is MLX's own float noise: MLX compiled (finetune_chat.py) against MLX
uncompiled (`hybrid_ref.py sft`) on the same batches differ by up to 5.5e-3 (mean 1.7e-3). After 2 steps 19 of the
10.5M parameters differ by more than lr / 10 (Adam's first steps move each parameter by ~lr whatever its gradient's
size, so entries with gradients near zero follow rounding). Speed on the same batches (loaded machine): tern 19.0k
tokens/s, MLX 38.6k (compiled; first step excluded).

**Policy gradient (RL on bAbI, `examples/grpo.tern`).** One tern process samples with the parameters it trains:
`grpo.tern net_of` builds `examples/attn_model.tern`'s model on *views* of the flat vector (`embed.weight` reshaped,
q / k / v the three D-row blocks of the stacked projection, x / y of theirs, C as stored; `attn_model.layer_of` /
`net_of` take any tensors), so AdamW's in-place updates are what the next iteration samples, with no copy.
Replies are decoded together: a prompt is prefilled once (`forward`), forked into G KV-cache slots
(`attn_model.slots` / `fork`), and every step feeds one token per running reply as one pass (`step_slots`: RoPE at
per-row positions, rows scattered into the slots, `k_attn_rows` with the same arithmetic as `k_attn`), so each reply's
logits are the bits a single-sequence decode gives. The update is `forward_w` with the advantage on the reply's
tokens and scale = 1 / (reply tokens of the batch), over chunks of `cfg.B` rows (`with_rows`: a partly filled
batch), the gradients summed on the GPU, then `adamw_bc`. Checks (`tests/test_grpo.py`): the gradient against
`hybrid_ref.py pggrad` (MLX) within 1e-5 (rel L2), interpreter vs compiled bit for bit (gradient, and two whole
iterations), the sampled replies equal to chat_attn's and MLX's for each reply's seed. docs/chat.md "RL on bAbI" has
the run. v2 options: dynamic sampling (`dynamic=K`: oversample questions, train on the first B groups whose rewards
differ) and a step reward (`step=λ`: + λ · the share of the reply's step sentences that are bAbI's supporting facts,
byte for byte, when the answer is right; `phase0.babi.step_score` is the reference). From the SFT model retrained
after the task-5 answer fix, 58 minutes each: with the step reward strict accuracy 0.532 / 0.545 (bAbI's / held-out
names; SFT 0.472 / 0.507; 0.517 / 0.538 at 833 iterations) and the steps stay as faithful as SFT's; without it
0.519 / 0.534 at 833 iterations and verbatim steps drop 7-10 points, −log p per reply token rising as in v1.

**Not done yet**: the matrix units for float products (would need a float mode for
`mat_mma` whose rounding the interpreter can define); fusing the pair code x ⊗ y into the cube's products instead of
storing it (N F² floats per layer).

## 53. Training the hybrid with integers only (`examples/hybrid_int_train.tern`)

The hybrid of section 52 trained **float-free**: every value of a step (forward, backward, the update, the optimizer
state) is an integer in a fixed-point format, no float is computed after initialization, and the reference
(`tern/intref_hybrid.py`), the interpreter, the compiled program on the CPU and its gpu kernels on the GPU agree bit
for bit. It reaches the float trainer's loss: **2.890 / 2.297 / 2.200 at 2M / 10M / d384 10M tokens** against float
tern's 2.892 / 2.293 / 2.226 and MLX's 2.909 / 2.297 / 2.227. The spec, format table and bounds:
`docs/integer_hybrid.md`.

```sh
uv run python -m tern.compiler examples/hybrid_int_train.tern
./examples/hybrid_int_train train runs/hybrid-int-d192-10m init=runs/hybrid-tern-init-d192 \
    starts=runs/hybrid-tern-init-d192/starts_10m.npy tokens=10000000        # MLX's init (quantized), MLX's windows
./examples/hybrid_int_train train runs/hybrid-int-d384-10m init=runs/hybrid-tern-init-d384 \
    starts=runs/hybrid-tern-init-d192/starts_10m.npy tokens=10000000
uv run python -m triadic.hybrid_int_compare runs/hybrid-tern-init-d192 --batch 2 --seeds 4     # gradients vs MLX
uv run python -m triadic.hybrid_rule_sim runs/hybrid-tern-init-d192 --rule srm --lr 2e-3        # the rule in float
```

**Formats** (`docs/integer_hybrid.md` has every one with its bounds):

| tensor | format |
|---|---|
| weights (E tied, W_qkv, W_o, W_xy, the cube Cᵀ) | int16 master + Q32 row scale; products read the int8 copy rshr(P, 8) |
| gains | Q16; momentum: int16 Q11 per parameter; normalizer: int128 per row |
| residual stream, attention output, code projections, logits | int32 Q16 |
| norm outputs, attention output, codes (x, y) | int8 per row + unit (Q24, codes Q32: the l2norm is only the unit) |
| q, k, v; ternary k̂, v̂ | int32 Q12 (±256), k̂ / v̂ = ±round(mean \|z\|) where 2·DH·\|z\| > Σ\|z\| |
| scores, probabilities | Q16, Q15 (integer softmax with iexp, exact division) |
| pair code x ⊗ y | int16 (x8·y8, exact), as two int8 limbs on the matrix units |
| activation gradients | int32 Q24; dX through a weight from int8 SR errors per token |
| weight gradients | int32 Q20 (sum loss) from int8 SR errors with **one scale per output channel** |
| loss | Q16 per token, dlogits Q24 |

Products are int8 × int8 on the simdgroup matrix units (partial sums < 2^24, flushed into int32 every 1024 terms),
the rest int64 arithmetic; 32 gpu kernels, one GPU batch per step plus the rule.

**The rule.** Every tensor uses the integer SR rule of `docs/integer_params.md` (per-row normalizer without lag,
global clipping, weight decay lr / 10) with one addition, **momentum** 7/8 on the normalized gradient (int16, SR),
at lr 2e-3 · 192 / D (2e-3 at d192, 1e-3 at d384: the float simulation's best at both widths; at d384 the d192 lr
gives 2.329 in float, 2.377 integer). Without momentum the rule trails AdamW in float as well (MLX, the same model and windows, val @ 2M: AdamW
2.909, the SR rule in float 3.057, + momentum 2.879; at 10M 2.281 vs AdamW's 2.297), and the integer runs trailed
the same way (3.080 at 2M). Ternary weights are not used anywhere: K and V are ternary activations (trained
straight-through), so no trit rule is needed.

**Diagnosis of the gap** (`triadic/hybrid_int_compare.py`: one step in MLX autodiff on the dequantized integer
parameters vs the integer gradients, per tensor): (1) a bug in the codes' backward (the x code's gradient scaled by
x's unit instead of y's) made the cosines fall layer by layer to 0.94; found by comparing every activation
gradient, fixed: with exact products the integer backward matches float autodiff to cos ≥ 0.9996. (2) The
trained integer weights evaluated in the float model give the integer forward's loss (2.3505 vs 2.3511): forward
quantization costs nothing. (3) The rule: momentum, above. (4) The dW errors: with one int8 scale per call (the
integer transformer trainer's `iqerr8w`) a single draw of the q / k gradients (30× smaller than v's in the same
W_qkv) had cos 0.97–0.99 to its expectation and 5100 of 8192 embedding rows got no gradient in a step; one scale per
output channel: cos ≥ 0.998 everywhere, every row (10M: 2.351 → 2.297). No saturations at d192 (a few
activation gradients at d384).

**Runs** (TinyStories, batch 8 × 256, MLX's seed-0 initialization quantized at load, MLX's windows; val = the first
64k valid tokens, as section 52):

| tokens | 0.2M | 0.4M | 0.6M | 0.8M | 1.0M | 1.2M | 1.4M | 1.6M | 1.8M | 2.0M |
|---|---|---|---|---|---|---|---|---|---|---|
| MLX, 2M run | 4.046 | 3.627 | 3.407 | 3.266 | 3.153 | 3.069 | 2.999 | 2.957 | 2.929 | 2.909 |
| tern float, 2M run | 4.027 | 3.624 | 3.390 | 3.256 | 3.135 | 3.048 | 2.983 | 2.939 | 2.911 | 2.892 |
| **tern integer, 2M run** | 4.176 | 3.716 | 3.479 | 3.317 | 3.204 | 3.101 | 3.017 | 2.955 | 2.915 | **2.890** |
| integer, one dW scale per call | 4.212 | 3.752 | 3.511 | 3.352 | 3.222 | 3.119 | 3.042 | 2.977 | 2.940 | 2.916 |
| integer, no momentum (lr 1e-3 / 3e-3; CPU) | 4.728 | 4.039 | 3.765 | 3.541 | 3.408 | 3.283 | 3.207 | 3.142 | 3.102 | 3.080 / 3.041 |

| tokens | 1M | 2M | 3M | 4M | 5M | 6M | 7M | 8M | 9M | 10M |
|---|---|---|---|---|---|---|---|---|---|---|
| MLX, 10M run | 3.295 | 2.908 | 2.714 | 2.601 | 2.510 | 2.443 | 2.382 | 2.342 | 2.314 | 2.297 |
| tern float, 10M run | 3.299 | 2.902 | 2.720 | 2.598 | 2.510 | 2.445 | 2.381 | 2.339 | 2.308 | 2.293 |
| **tern integer, 10M run** | 3.420 | 2.994 | 2.806 | 2.663 | 2.568 | 2.494 | 2.412 | 2.361 | 2.318 | **2.297** |
| integer, one dW scale per call | 3.451 | 3.033 | 2.841 | 2.714 | 2.618 | 2.539 | 2.469 | 2.412 | 2.371 | 2.351 |
| MLX, d384 (F 56), 10M | 3.264 | 2.927 | 2.737 | 2.601 | 2.495 | 2.415 | 2.337 | 2.290 | 2.248 | 2.227 |
| tern float, d384 (F 56), 10M | 3.251 | 2.934 | 2.732 | 2.599 | 2.495 | 2.411 | 2.337 | 2.285 | 2.246 | 2.226 |
| **tern integer, d384 (F 56), 10M** | 3.313 | 2.918 | 2.728 | 2.587 | 2.482 | 2.396 | 2.316 | 2.262 | 2.223 | **2.200** |
| integer, d384, lr 2e-3 (d192's) | 3.386 | 3.100 | 2.928 | 2.814 | 2.709 | 2.601 | 2.517 | 2.450 | 2.401 | 2.377 |

The integer runs start slower (a normalized rule's warmup, not AdamW's early 3-6x steps: MLX's AdamW has no bias
correction) and catch up in the cosine's low-lr phase; at d384 the integer run ends 0.026 below float. Runs: `runs/hybrid-int-d192-2m`, `-d192-10m`, `-d384-10m` (`step_NNNNN/` every 10% and at the
end: every integer of the parameters and the rule; `resume_NNNNN/` + `resume.npy`), the ablations
`runs/hybrid-int-exp-*`. A rerun gives the same integers on any device.

**Speed** (M4 Pro, idle GPU): **39k tokens/s at d192** (2M tokens in 51 s; float tern 60k, MLX 115-121k), 16k at
d384 (float tern 23.5k on a loaded machine, MLX 56k). Per step at d192 the GPU spends ~45% in the int8 GEMMs (1.3-2
TMAC/s: the tiles are loaded element by element), ~20% in attention (int64 tiles), the rest in the quantizers,
cross-entropy and norms; the parameter rule runs on the GPU too, its per-row int128 scalars on the CPU.

**Checks** (`tests/test_hybrid_int.py`): 3 steps on small shapes, reference == interpreter (tensor code) ==
interpreter (the gpu kernels' simulation, which stops on races and inexact matrix sums) == compiled CPU == GPU ==
`auto` (losses, saturation counts, all 79 state arrays); one full-size d192 step, reference == GPU; a run stopped and
resumed == one that was not, byte for byte; the first checkpoint of the d192 10M run reproduced byte for byte by a
later binary (the rule moved onto the GPU) under another `TERN_DEVICE`.

**Not done yet**: the GEMM at the matrix units' speed (the int8 tiles are loaded element by element; ~1.5 TMAC/s
of a possible ~3); the attention kernels on the matrix units (ternary K̂ makes q·k̂ an add-only product); tern
inference of the integer checkpoints (the forward is the integer model's; a generation loop as
`examples/triadic_lm_int.tern`'s).

## 54. Two trits per K / V entry close most of the cache's cost (`--kv-levels 4`, `kvq=4`)

Section 36 measured the ternary cache as most of the hybrid's gap to the transformer. With **two balanced trits
per entry** (K after RoPE and V as integers in -4..4 times one scale per head vector, straight-through as before)
the hybrid comes within 0.01 of float K / V at 2M tokens, in MLX and in the integer trainer (d192, TinyStories, the
2M runs' init, windows and val; one seed each):

| K / V cache (hybrid: attention + triadic FFN) | bits / entry | MLX val @ 2M | integer tern val @ 2M |
|---|---|---|---|
| ternary, absmean scale (the default) | log2 3 = 1.58 | 2.904 (2.909 earlier; 2.930 rerun) | 2.890 |
| **two trits, -4..4, scale max \|z\| / 4** | log2 9 = 3.17 | **2.770** | **2.771** |
| two trits, -4..4, scale mean \|z\| / 2 | 3.17 | 2.788 | |
| full precision (float32 in MLX) | 32 | 2.765 | |
| transformer (MLP FFN, float K / V), for reference | 32 | 2.773 | |

(+ one scale per 48-entry head vector in every quantized row.)

- Two trits recover 0.13 of the ternary cache's 0.14 at 2M; the triadic FFN with a full-precision cache is level
  with the transformer at 2M (it cost 0.06 at 10M, section 36). The max scale needs no clipping (n = round(4 |z| / M)
  is in 0..4) and was 0.018 better than the absmean one, within the noise: the same ternary run gave 2.904 and
  2.930 on two MLX runs (GPU nondeterminism), so differences below ~0.03 at 2M are not resolved.
- MLX: `train_memory.py --mixer attn --ffn tri --kv-levels 4 --kv-scale max` (`--kv-levels 1 --kv-scale-k 1` is
  `--kv-bits 2`). Integer: `hybrid_int_train train RUN ... kvq=4` (cfg's KVQ = L: 1 ternary, the default then (now `kvq=1`; 4 is the default since §55), bit for bit
  unchanged; L > 1: M = max |z| per head vector, ẑ = sign(z) ((2L|z| + M) // 2M) ((2M + L) // 2L); `tern/intref_hybrid.py
  levels`, the gpu kernel `rope_tern`); run `runs/hybrid-int-kv4-d192-2m` (98 s on a loaded machine). Tests:
  `tests/test_hybrid_int.py -k two_trit` (reference == interpreter tensor code == gpu simulation == Metal).
- Not done: 10M / d384, where the ternary cache cost 0.144 / more; the 2M gap may understate it.
  (Done since: d384 10M, val 2.079 two trits vs 2.200 ternary; `kvq=4` is now the trainer's default.)

## 55. Fork and merge the trained hybrid: averaging keeps part of both skills, adding the cube does not help

Can two copies of a trained model, each fine-tuned on its own data, be merged into one that keeps both skills, and
does the triadic FFN merge more easily (by addition, as triadic memories do) than attention? Base: the integer d384
two-trit run at 10M TinyStories tokens (`runs/hybrid-int-kv4-d384-10m/step_04883`). Fork A: 1.5M tokens of
FineWeb-Edu web text; fork B: 1.5M tokens of bAbI question answering; both on TinyStories' 8192-token vocabulary
(`triadic/fork_merge_data.py`), `hybrid_int_train train RUN from=BASE data=... tokens=1500000 lr=1288490` (3e-4
peak, cosine to 3e-5; seeds 1, 2; ~90 s each). Merges (`hybrid_int_train merge OUT BASE A B emb= att= ffn= gain=`):
BASE + w (ΔA + ΔB) per group, w in %, in real values P·e, requantized to the larger row scale (98.3% of rows have
equal scales in all three, where the merge is the int16 masters' own; at w = 100, 94 entries clip). Val loss on
262144 tokens of each domain (`hybrid_int_train eval STATE data=DIR`); single seed, no reruns.

| model | TinyStories | web | bAbI | web gain kept | bAbI gain kept |
|---|---|---|---|---|---|
| base | **2.044** | 6.984 | 5.098 | | |
| fork A (web) | 2.660 | **4.710** | 4.913 | 100% | |
| fork B (bAbI) | 3.364 | 8.832 | **0.977** | | 100% |
| average (all groups w = 50) | 2.470 | 6.043 | 1.881 | 41% | 78% |
| task arithmetic (all w = 100) | 5.340 | 6.850 | 2.187 | 6% | 71% |
| all w = 70 | 3.206 | 6.118 | **1.601** | 38% | **85%** |
| attention averaged, cube + xy added (att 50, ffn 100) | 3.343 | 6.044 | 1.857 | 41% | 79% |
| attention added, FFN averaged (att 100, ffn 50) | 3.134 | 6.344 | 2.074 | 28% | 73% |
| only the FFN deltas averaged (rest = base) | 2.124 | 6.602 | 3.597 | 17% | 36% |
| only the attention deltas averaged | 2.109 | 7.033 | 4.598 | -2% | 12% |
| only E and the gains averaged | 2.113 | 6.993 | 3.804 | 0% | 31% |

- **Plain averaging is the best merge here** and keeps most of the easy skill (bAbI, 78%) but under half of the
  hard one (web, 41%); it forgets TinyStories less than either fork (2.47 vs 2.66 / 3.36). No merge comes close to
  either fork on its own domain: merging costs 1.3 nats on web and 0.9 on bAbI against the forks.
- **Task arithmetic fails** (as TIES merging did in the earlier triadic-memory experiments): adding both full task vectors wrecks
  TinyStories (5.34) and keeps almost none of the web gain.
- **The cube does not merge additively.** Summing the FFN deltas (cube + xy at w = 100) instead of averaging them
  gives the same web and bAbI losses as the plain average and forgets TinyStories more (3.34 vs 2.47). Adding the
  attention deltas is worse still (web 28%). So the FFN tolerates addition a little better than attention, but
  addition buys nothing over averaging: the exact-sum merge of triadic memories (counts of independent writes)
  does not carry over to a trained cube, whose fine-tuning deltas are learned jointly with the rest of the network.
- The task vectors are nearly orthogonal, the cube's most (cosine ΔA·ΔB: cube 0.055, xy 0.12, attention 0.14,
  embedding 0.35; |Δ| / |W| 0.11-0.23), so the merge loss is not sign conflict between the forks; it is that each
  fork's gain needs its whole delta. Each group's averaged delta alone keeps little (FFN 17% / 36%, attention ~0,
  E + gains 0 / 31%), much less than the sum of the parts in the full average: the skills are spread across
  groups and work together.
- Runs: `runs/fork-merge/` (data `web/`, `babi/`, forks `fork-web/`, `fork-babi/`, merges `m-*`). Not done: other
  seeds / lr, smaller fine-tunes (whose deltas would interfere less), merges of the momentum state, TIES / DARE
  sparsified deltas on this model.

## 56. Learning a triadic memory's projections with no weight transport: SAM (`sam_mqar.py`)

Every trained model above learns its code projections (keys, queries, values) by backprop through the cube
reads. Backprop has two parts here:

- **Through the cube, nothing is copied.** Every gradient of a read r_t = C ×₁ qx_t ×₂ qy_t is itself a read of a
  triadic memory. For the queries it is the memory cube read along its other axes: e_qx_t = C ×₂ qy_t ×₃ e_t,
  e_qy_t = C ×₁ qx_t ×₃ e_t. For the writes it is an "error cube" E = Σ_t qx_t ⊗ qy_t ⊗ e_t written by the
  queries' errors: e_x_s = E ×₂ y_s ×₃ v_s, and likewise for y and v. These reads use only activities.
- **The weight transport is in the readout.** The query errors e_t come back through the readout MLP's
  transposed weights.

`sam_mqar.py` replaces that last part with local rules and leaves the cube's reverse reads as they are.

**This is not Overmann's memory.** The cube here is the trained mixers' kind (sections 10 and 31): dense float codes
from learned projections, float cells, and a raw weighted read with no top-p cleanup. Its recall is limited by
crosstalk between dense codes, and that is the only reason there is anything to learn. Overmann's memory instead
uses sparse binary codes (p of n), 1-bit cells, OR writes and top-p reads, and recalls exactly from one write.
On this same task with a fixed random SDR per token (n = 300, p = 10) it needs no training at all: recall 1.000
at 16, 32 and 64 pairs. So the result below is about learning encoders into a soft, dense cube, not about
Overmann's memory, whose recall is already exact. The model
is one triadic layer and an MLP readout, in numpy:

- **Write.** For each pair, x_s = Wx h_s, y_s = Wy h_s, v_s = Wv h_s.
- **Read.** For each query, r_t = Σ_s (x_s·qx_t)(y_s·qy_t) v_s / N.
- **Readout.** a = relu(W1 r), then logits = Wo a.
- **Training.** Adam at 3e-3, batch 32, 16 queries. The embeddings are fixed random vectors.

The task is fused MQAR (mqar.py `--fused`): 64 keys and 64 values, with chance at 1/64. The readout's feedback is
one of four rules:

- **bp:** backprop, Wᵀ.
- **fa:** fixed random feedback matrices.
- **kp:** Kolen–Pollack, feedback learned by the forward weights' rule.
- **sam:** the Self-Assembling Motif (docs/sam.md): a downstream stream with learned W̄ and cross-connections V,
  V̄, plus a third V̄ that delivers the error to the read.

`tests/test_sam.py` checks the bp drives against finite differences, and the matrix form against an explicit cube's
reverse read. Recall at the queries, 6000 steps, 3 seeds:

| readout feedback | 16 pairs | 32 pairs | 64 pairs |
|---|---|---|---|
| bp | 0.998 ± 0.001 | 0.997 ± 0.001 | 0.996 ± 0.001 |
| **sam** | **0.920 ± 0.080** | **0.991 ± 0.001** | **0.971 ± 0.028** |
| kp | 0.565 ± 0.332 | 0.396 ± 0.329 | 0.034 ± 0.007 |
| fa | 0.135 ± 0.088 | 0.038 ± 0.005 | 0.031 ± 0.002 |

At 3000 steps SAM had 0.851 / 0.928 / 0.692: it is slower than bp but gets there (`results/sam_mqar_*.txt`).

- **The triadic model learns without weight transport.** With SAM in the readout and reverse reads through the
  cube, the projections learn to address the memory: 0.97–0.99 recall at 32–64 pairs, within 0.03 of backprop.
- **The usual alternatives fail here.** Feedback alignment stays near chance at every size. Kolen–Pollack works on
  some seeds and not on others. This is the opposite of the HTM autoencoders (docs/htm.md), where kp matched bp
  and SAM trailed.
- **It is not simple alignment.** The error each rule delivers to the read, compared with backprop's (cosine, one
  batch at the end, 32 pairs): sam 0.30–0.43, kp 0.00–0.63, fa 0.12–0.16. kp's error points more nearly along the
  gradient than SAM's, yet it learns far worse. What SAM's circuit adds beyond alignment, for example the learned
  matrix learning rate of its theorem, was not isolated.
- **Weight decay hurts.** Decoupled decay, which should pull kp's feedback toward Woᵀ (Adam is elementwise, so its
  updates match), hurts both local rules. At 32 pairs and 3000 steps, kp scored 0.088 at wd 0.1 and 0.32–0.40 at
  0.01–0.03; sam went 0.89 → 0.53 → 0.36 at wd 0.01 / 0.03 / 0.1. At wd 0.3 and above everything but bp falls to
  chance.

**Recall is not generalization.** Pairs are random and new in every sequence, so nothing above can be memorized:
the models learn how to address the cube, and that procedure is scored on fresh sequences. But those sequences have
the same tokens and length as training. Two generalization tests, trained at 16 pairs for 6000 steps, 3 seeds:

| readout feedback | 16 pairs (as trained) | 32 pairs | 64 pairs | held-out keys (16 pairs) | seen keys, same run |
|---|---|---|---|---|---|
| bp | 0.998 ± 0.001 | 0.990 ± 0.004 | 0.955 ± 0.016 | 0.128 ± 0.069 | 0.999 ± 0.000 |
| **sam** | 0.920 ± 0.080 | 0.850 ± 0.132 | 0.707 ± 0.206 | 0.241 ± 0.124 | 0.989 ± 0.015 |
| kp | 0.565 ± 0.332 | 0.478 ± 0.360 | 0.385 ± 0.359 | 0.087 ± 0.026 | 0.787 ± 0.182 |
| fa | 0.135 ± 0.088 | 0.089 ± 0.061 | 0.058 ± 0.034 | 0.058 ± 0.017 | 0.200 ± 0.132 |

- **Longer contexts: partly.** bp keeps 0.96 at 4× the training length. SAM loses more: 0.85 at 2×, 0.71 at 4×,
  with large seed variation.
- **Unseen tokens: no rule generalizes.** The held-out run trains on 32 of the 64 keys and tests only on the other
  32. With fixed random embeddings, a new key points partly in directions the projections never saw, so how they
  map it is arbitrary: bp reaches 0.13 and SAM 0.24 there, against 0.99+ on the seen keys. Generalizing to new
  tokens needs shared structure between them (like the country blocks of section 2's city codes), which this task
  doesn't have.
- **Holding out values tests nothing.** The readout classifies the 64 value ids, so a value never seen as a target
  scores exactly 0 for every rule (`--holdout-values`). That measures the readout's vocabulary, not the memory.

Where learning would matter for Overmann's memory: inputs that are not symbols with given SDRs (images, noisy or
continuous vectors), whose encoder into sparse codes must be learned so that similar inputs get the same code, with
exact one-shot storage on top. That is also the generalization test this task lacks.

Not done: a structured generalization test (section 2's held-out cities with learned codes); ternary codes or cells;
the chunked and position-addressed mixers; the two-hop hybrid; and a second layer. One task and one model size.

```sh
uv run python -m triadic.sam_mqar --rules bp,fa,kp,sam --pairs 16,32,64 --steps 6000   # ~15 min on 4 cores
```

## 57. Learned ternary codes for the generalizing memory (`sam_codes.py`)

Sections 2-7 generalize with hand-built codes ("the similarity is in the codes"). Here the codes are learned from raw
city features (a country prototype plus individual noise; `share` = how much of a city is its country): an MLP
encoder to sparse ternary codes (top-p with signs), trained through reverse reads of the memory (leave-one-out
country facts: answer a stored city's country facts from its siblings alone), with backprop, feedback alignment,
Kolen-Pollack or SAM (docs/sam.md) for the hidden layer; scored on section 3's delta-rule cube, exact recall, 3
seeds (`results/` via `runs/triadic/codes_*.json`):

| encoder | held-out -> country, share 0.3 / 0.5 | stored -> own, 0.3 / 0.5 | shared entries in a country, 0.5 |
|---|---|---|---|
| random (untrained) | 0.20 / 0.49 | 0.96 / 0.93 | 2.2 |
| linear (one layer: local, no transport) | 0.50 / 0.75 | 1.00 / 0.95 | 2.8 |
| bp | 0.44 / 0.88 | 0.90 / 0.11 | 6.0 |
| fa | 0.46 / 0.81 | 0.99 / 0.38 | 4.5 |
| kp | 0.56 / 0.86 | 0.91 / 0.14 | 5.8 |
| **sam** | **0.58 / 0.92** | 0.75 / 0.13 | 6.0 |
| hand-built, s = 4 | 1.00 / 1.00 | 1.00 / 1.00 | 4.1 |

- SAM is the best learned generalizer, but no learned encoder gets both: trained only to generalize, the codes
  over-share (6 of 10 entries within a country at share 0.5) and drown the own facts. Adding an own-fact read to the
  objective (weight 0.03-0.3) flips them to about one shared entry: own facts 1.00, generalization 0.55-0.69.
- The memory recovers all three directions of a triple when reads are decoded against the lexicon (Overmann's
  nearest stored symbol): z, x and y 0.99-1.00 for hand-built and learned codes under delta writes, though exact
  top-p reads in x and y are poor (the delta rule corrects only the z read). A delta rule for all three directions
  (each correction a local outer product of that direction's read error, at a third of a step, x only where it is a
  function) raises exact y recall 0.68 -> 0.93 and x 0 -> 0.17, but costs exact own-fact z (1.00 -> 0.5), at 4 or 12
  passes alike.

## 58. Two memories: one generalizes, one recalls exactly (`dual_memory.py`)

Section 57's trade-off, split between two memories (complementary learning systems; Overmann's SHR / SDR split):
G with shared codes generalizes, E with a random code per city recalls exactly. Combinations: arbitrate (both
store everything, the more confident read answers), residual (E stores only what G gets wrong), and frame
(Overmann's frames with defaults: the countries recovered from the stored facts, an exact default memory of
(country, relation) -> value, own facts in E, a held-out city's country from its 5 nearest stored cities on an SDR
of its features). Lexicon-decoded recall (exact), 3 seeds (`results/dual_memory.txt`):

| system | share | held-out -> country | stored -> country | stored -> own |
|---|---|---|---|---|
| E alone | 0.3 / 0.5 | 0.09 (0.00) / 0.09 (0.00) | 1.00 / 1.00 | 1.00 (1.00) / 1.00 (1.00) |
| G alone, hand s = 8 | both | 1.00 (1.00) | 1.00 | 0.76 (0.11) |
| arbitrate, hand s = 8 | both | **1.00 (1.00)** | 1.00 | **1.00 (1.00)** |
| G alone, SAM-learned | 0.3 / 0.5 | 0.91 (0.53) / 0.99 (0.90) | 1.00 | 0.98 (0.78) / 0.51 (0.15) |
| arbitrate, SAM-learned | 0.3 / 0.5 | 0.79 (0.53) / 0.99 (0.89) | 1.00 | 1.00 (1.00) / 1.00 (1.00) |
| residual, SAM-learned | 0.3 / 0.5 | 0.91 (0.53) / 0.99 (0.90) | 1.00 | 0.81 (0.66) / 0.99 (0.64) |
| frame, flyhash SDR | 0.3 / 0.5 | 0.56 (0.56) / 0.82 (0.82) | 1.00 | 1.00 (1.00) / 1.00 (1.00) |
| **frame, SAM-learned SDR** | 0.3 / 0.5 | **0.88 (0.88) / 0.99 (0.99)** | 1.00 | **1.00 (1.00) / 1.00 (1.00)** |

- Two memories get both properties: arbitration with hand-built G is 1.00 everywhere, and with SAM-learned G at share
  0.5 it is 0.99 held-out and 1.00 own. At share 0.3 it loses held-out queries to E's confident wrong reads (0.79).
- The frame is the best design with learned codes: own facts exact at both shares, and generalization exact too
  (0.88 / 0.99: the default it retrieves is a stored fact, not a vote), equal to how well the city is placed in its
  country. Learned codes place cities far better than Overmann's fixed flyhash projection (0.90 vs 0.56 at share 0.3).
- The residual store holds 126-3626 of 15,000 facts (G's errors); its fixed confidence threshold misroutes some own
  facts at share 0.3.

## 59. Images and words: which is the symbol? (`examples/vlm_memory.tern`, `vlm_memory_data.py`)

Overmann's split, applied to images and their captions: a symbol is a random SHR (a pointer: exact, no overlap),
a description is an SDR (overlap = similarity). Three mappings, in tern on `examples/triadic_memory.tern`:

- **A, image = SHR**: each image is a random code (a pointer to that one episode), and its words are its
  description: the memory maps the image's code to the bundle of its word codes, and a bundle of words back to the
  image (retrieval by Overmann's subset matching: 3 of the image's 5 words, chosen at random).
- **B, image = SDR**: each image is the ternary flyhash code of its features (Overmann's encoder: a sparse random
  projection, the p largest |values| with signs), so similar images overlap; words are SHRs.
- **C, both**: arbitrate (the more confident of A's and B's reads), or frame (a new image takes the A reads of its 5
  nearest stored images by SDR overlap).

Dyadic memories (the cube addressed by the pairs of one key code), n = 300, p = 10, 2 delta passes with the bundle as
the target (one write per image: writing the K words as separate rows of one batch makes the second delta pass
overshoot to (2 - K) times the bundle). Scores: precision of the top 5 words for stored and for new images (never
written), retrieval top-1 among the stored images.

On synthetic data (`vlm_memory_data.py synthetic`: 20 scene types, each image 3 words of its scene's 6 and 2 rare
words of its own, so a new image's best possible score is 0.6), 600 stored + 200 new images:

| mapping | words: stored | words: new | retrieval |
|---|---|---|---|
| frequency baseline | 0.03 | 0.03 | |
| A, image = SHR | **1.00** | 0.02 | **0.95** |
| B, image = SDR | 1.00 | 0.38 | 0.78 |
| C, arbitrate | 1.00 | 0.37 | |
| **C, frame (5 nearest)** | **1.00** | **0.40** | |

As designed: the pointer is exact and blind to new images, the SDR carries scene words to new images but retrieves
less precisely (similar images share code), and the frame gets both. The real run is on the Mac, from docs/vlm.md's
data (COCO captions, cached SigLIP 2 features: one mean-pooled 768-vector per image, int8):

```sh
uv run python -m triadic.vlm_memory_data real --vlm data/vlm --out runs/vlm_memory --stored 2000 --new 500 --k 5
uv run python -m tern.compiler examples/vlm_memory.tern --run -- runs/vlm_memory   # [n] [p] [passes] [knn] [seed]
```

Not yet: LLaVA-Instruct's question-answer pairs as triples (image, question, answer), a SAM-learned encoder in place
of flyhash, and larger stores (n = 300 holds about 20k dyadic associations; a cube is n^3 int32: 108 MB).

## 60. The triadic memory as an image generator (`examples/tri_gen_digits.tern`, `gen_digits.py`)

Can the memory generate images, the way the triadic language model generates text? On scikit-learn's 8x8 digits,
pixels quantized to three levels (background, mid, ink), every training pixel is a triple (x = label and position,
y = its left, upper and upper-left neighbours' values, z = its value), written as plain counters (equal triples
merged with their count, so a read gives count-weighted value codes). Generation: raster order, each pixel sampled
from its value scores (proportional to max(s, 0)^sharp; greedy: the largest). Scored by a logistic regression trained
on the real training digits (0.946 on real held-out digits; chance 0.10), the Hamming distance to the nearest
training digit (0 would be a copy; real held-out digits: 7.7 of 64 pixels), the spread within a label (real digits:
17.8) and roughness, the fraction of adjacent pixel pairs that differ (speckle raises it; real digits: 0.387). 20
samples per label:

| contexts | decoding | label accuracy | nearest training digit | spread | roughness |
|---|---|---|---|---|---|
| bundles (label + position, the neighbours' role codes) | sharp 2 | 0.095 | 15.7 | 12.8 | 0.184 |
| chunks, (label, position) only | sharp 1 | 0.945 | 11.5 | 19.0 | 0.424 |
| chunks, neighbourhoods, back-off where unseen | sharp 1 | 0.63 | 17.7 | 27.1 | 0.500 |
| chunks, neighbourhoods, back-off | sharp 2 | 0.755 | 14.4 | 20.2 | 0.445 |
| chunks, neighbourhoods x (label, position)^0.5 | sharp 1 | 0.91 | 11.9 | 18.9 | 0.427 |
| chunks, neighbourhoods x (label, position)^1 | sharp 1 | **0.975** | 8.9 | 13.3 | **0.382** |
| chunks, neighbourhoods x (label, position)^1 | sharp 2 | 0.995 | 7.5 | 8.5 | 0.359 |
| chunks, neighbourhoods, back-off | greedy | 0.90 | 10.5 | 0 | 0.408 |

- **Contexts must be chunks, not bundles.** With bundled contexts a read weighs each stored triple by how much of
  its context overlaps, and the partial matches (the same label at the other 63 positions, every label at this
  position) outnumber the exact ones and swamp them: noise at chance. Overmann's binding fixes it: each combination
  (label, position) and each neighbourhood gets its own random code, so a read is an exact lookup of the stored
  counts, and an explicit back-off memory covers contexts never seen.
- **The two memories are a product of experts** (`lam`): P ~ P_neighbourhood P_(label, position)^lam. The
  neighbourhood memory knows strokes (it keeps neighbours consistent) but forgets the label within a few pixels:
  its contexts (label, position, neighbours) are rare, and where it backs off or its counts are thin the chain
  drifts to another digit (0.63-0.755). The (label, position) memory keeps the label but draws each pixel
  independently: speckle (roughness 0.424). Their product gets both: 0.975 of the samples read as the requested
  label and real digits' roughness (0.382 vs 0.387), 8.9 pixels from any training digit (new real digits: 7.7, so
  not copies), less varied than real digits (13.3 vs 17.8); lam 0.5 trades accuracy for variety (0.91, 18.9).
- **A (label, position) memory needs two codes per context.** Written with one fixed y code, all 640 contexts share
  one plane of the cube (p^2 of the n^2 rows each, near-capacity in that plane) and its crosstalk is about as large
  as the counts (scores 900 / -100 / 1600 where one count reads 1000 / 0 / 0); the first version of this table had
  that bug (indep 0.74). Now y is a second random chunk code of (label, position), and the pairs x (x) y barely
  overlap.
- **Learned codes predict pixels better but generate worse** (`gen_learn.py`, numpy): an encoder from (label, row,
  column, neighbours) to the two codes x, y, trained to predict each training pixel from the others through the
  memory, lowers the held-out loss from 0.753 (random chunks, 3 neighbours) to 0.542 (SAM, 3 neighbours) and 0.520
  (backprop, 5 neighbours) nats per pixel, since similar contexts now share code and pool their counts. As
  samplers, with the same (label, position) expert (lam 1, sharp 1), they read as their label less often (SAM 0.920,
  bp 0.925 vs chunks 0.985) and are less varied (12.0-12.2 vs 13.7); alone (lam 0) the label is lost within a few
  pixels (0.20-0.23 vs 0.505). Pooling smooths the conditional toward what all digits share, and the chain then
  wanders between digits; the exact chunk lookups keep them apart. So SAM learns the codes here as well as backprop
  does, but neither beats random chunks for generation.
- **More data by shifting hurts.** With every training digit also shifted one pixel in each direction (9x the
  pixels), held-out loss rises (0.753 -> 0.990 nats per pixel) and samples degrade (0.985 -> 0.435 with lam 1):
  the digits are centred, so a (label, position) context's counts from shifted copies are another distribution.
- Sparse counts: about 120 training digits per label, most neighbourhood contexts seen once or twice. A pixel n-gram, like non-parametric texture synthesis (Efros and Leung 1999),
  read from an associative memory. For COCO the same program would run on patch codewords (a k-means codebook,
  decoded back to pixels by table lookup); not done.

```sh
uv run --with scikit-learn python -m triadic.gen_digits prep --out runs/gen_digits
uv run python -m tern examples/tri_gen_digits.tern runs/gen_digits full 20 0 1 1 0 1   # mode samples greedy seed sharp mix lam
uv run --with scikit-learn python -m triadic.gen_digits score --out runs/gen_digits
uv run --with matplotlib python -m triadic.gen_digits render --out runs/gen_digits     # gen.png: a grid of samples
uv run --with scikit-learn python -m triadic.gen_learn sam 3 0 1500    # mode (chunk, bp, sam) neighbours shifts steps
```


### MNIST at 28 x 28 (`gen_mnist.py`): more memories, patch tokens

Does the generator scale to MNIST, and do more memories help? 10,000 real MNIST digits (the npm package `mnist`
1.1.0, MIT; the full set from `data/mnist`'s idx files works the same), binarized, 8,000 for training and 2,000 held
out (1,000 to fit weights, 1,000 to report). Pixels would make every context unique, so each digit is a 7 x 7 grid of
4 x 4 patch tokens (a k-means codebook of K = 64 patches; decoding the held-out tokens gets 2% of pixels wrong; the
logistic-regression scorer reads 0.878 of real held-out digits, 0.866 of their token reconstructions). Each memory
is an expert on one context, written with chunk codes (x (x) y -> token): (label, position) `lp`, (label, position,
left) x up `nbp`, and five more neighbourhood contexts (diagonals, two back, row; one without the label). The
largest holds 81k distinct triples, well within one n = 300 cube, so sharding the stores across cubes is not needed
at this size. Tokens are sampled from a log-linear product, log P = sum_i lam_i N_i / (N_i + kappa_i) log P_i, N_i
the context's count read from the memory itself:

| memories | weights | held-out nats/token | sharp 1: accuracy / nearest / spread | sharp 2: accuracy / nearest / spread |
|---|---|---|---|---|
| 1 (`lp`) | fitted | 1.709 | 0.56 / 128 / 210 | **0.94** / 52 / 62 |
| 2 (`lp`, `nbp`) | fitted | 1.654 | 0.54 / 127 / 209 | 0.85 / 51 / 64 |
| 3 | fitted | 1.640 | 0.45 / 129 / 212 | 0.78 / 52 / 66 |
| 5 | fitted | 1.614 | 0.39 / 130 / 213 | 0.64 / 52 / 65 |
| 7 | fitted | **1.532** | 0.39 / 130 / 212 | 0.40 / 47 / 53 |
| 2 | lam 1 (plain product) | 2.038 | 0.37 / 119 / 194 | 0.61 / 71 / 90 |
| 7 | lam 1 (plain product) | 4.392 | 0.15 / 25 / 5 | 0.13 / 24 / 2 |

(nearest: Hamming distance to the nearest training digit, of 784 pixels; real held-out digits: 41.6. One sampling
seed, 10 samples per label: differences under about 0.1 in accuracy are noise. Log: `results/gen_mnist.txt`.)

- **More memories make a better model and worse samples.** With fitted weights the held-out loss falls with every
  memory (1.709 -> 1.532 nats per token, 10%); at full weight (a plain product) it rises with every memory (2.04 ->
  4.39) and the samples collapse to a few strokes (spread 5): each expert is overconfident on its own sparse
  contexts, and their errors multiply. But even fitted, sample label accuracy falls with more memories (sharp 2:
  0.94 -> 0.40): the neighbourhood experts know local stroke continuations shared by all digits, and the chain
  follows them away from the label, as on the 8 x 8 digits. Likelihood and sample quality disagree.
- **It reaches MNIST, roughly.** One (label, position) memory at sharp 2 draws recognizable digits (0.94 read as
  their label), 52 pixels from any training digit (new real digits: 42): new, not copies, but broken strokes at
  patch edges. At sharp 1 the samples are noise (128 pixels from any digit). Patches, not pixels, are what make it
  work at all; the label memory, not more memories, is what keeps samples on their digit.

```sh
uv run python -m triadic.gen_mnist prep --npm PATH/package/src/digits --out runs/gen_mnist   # or --idx data/mnist
uv run --with scikit-learn --with scipy python -m triadic.gen_mnist run --out runs/gen_mnist --weights fit --sharp 1 2 \
    --sets "lp;lp,nbp;lp,nbp,diag;lp,nbp,diag,far;lp,nbp,diag,far,rowc;lp,nbp,diag,far,rowc,nbu,nb"
```

## 61. Two follow-ups after RePR: label guidance by PMI, and codes trained to factorize PMI (`gen_sweep.py`, `gen_learn.py pmi`)

RePR (Baade et al., arXiv:2610.20533) suggests two changes to section 60's generator. Both fail here; this section
says why. Seeds: settings chosen on seeds 11-13, reported on 1-3 (mean +- sd); 20 samples per label; section 60's
metrics (real digits: roughness 0.387, spread 17.8; new real digits sit 7.7 pixels from the nearest training digit).

**Label guidance** (`tri_gen_digits.tern`'s 9th argument w). A second pair of memories without the label, (position,
neighbours) and (position) for back-off, gives P_u; each pixel is sampled from log P_c + w (log P_c - log P_u) + lam
log P_lp. The bracket is the information the label adds given the neighbourhood (RePR's eq. 13; the form of
classifier-free guidance). Where the labelled context (label, position, neighbours) has no count, both terms drop
one level, (label, position) against (position), so the bracket always compares contexts that differ by the label
alone. Its reads are rounded to whole counts: cube crosstalk of 0.1-0.2 count would otherwise dominate the small
probabilities in it (a value one memory never saw has 0.1 count of smoothing).

| sampler | sharp | w | label accuracy | nearest | spread | roughness |
|---|---|---|---|---|---|---|
| `lam 1` (section 60) | 1 | - | **0.982 +- 0.008** | 8.6 +- 0.3 | 12.8 +- 0.6 | **0.378 +- 0.006** |
| `lam 1` + guidance | 1 | 0.5 | 0.967 +- 0.028 | 10.9 +- 0.9 | 15.3 +- 1.2 | 0.416 +- 0.011 |
| | 1 | 1 | 0.935 +- 0.033 | 14.4 +- 0.3 | 18.1 +- 0.2 | 0.463 +- 0.006 |
| | 1 | 2 | 0.868 +- 0.025 | 20.7 +- 1.5 | 20.9 +- 0.5 | 0.553 +- 0.015 |
| | 1 | 4 | 0.760 +- 0.017 | 26.9 +- 2.2 | 21.6 +- 1.5 | 0.614 +- 0.017 |
| `lam 1` (section 60) | 2 | - | 0.997 +- 0.003 | 7.2 +- 0.3 | 8.0 +- 0.7 | 0.354 +- 0.005 |
| `lam 1` + guidance | 2 | 1 | 0.952 +- 0.045 | 13.2 +- 0.3 | 12.3 +- 0.1 | 0.443 +- 0.009 |
| guidance alone (lam 0) | 1 | 0 | 0.628 +- 0.037 | 17.5 +- 0.3 | 27.5 +- 0.2 | 0.494 +- 0.005 |
| | 1 | 1 | 0.557 +- 0.025 | 26.2 +- 1.7 | 30.1 +- 0.7 | 0.595 +- 0.011 |
| | 1 | 4 | 0.463 +- 0.130 | 33.4 +- 1.8 | 25.6 +- 0.7 | 0.646 +- 0.015 |
| | 2 | 1 | 0.633 +- 0.049 | 25.3 +- 2.0 | 23.2 +- 0.4 | 0.578 +- 0.007 |

Held-out loss of the guided model, exact counts (teacher forcing on the real held-out digits, nats per pixel):

| w | -0.5 | -0.25 | 0 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|---|
| lam 0 | 0.424 | **0.418** | 0.426 | 0.472 | 0.550 | 0.811 | 2.095 |
| lam 1 | **0.475** | 0.482 | 0.497 | 0.542 | 0.604 | 0.771 | 1.272 |

- **Guidance does not beat `lam 1`.** Every w > 0 lowers label accuracy, raises roughness and moves samples away
  from the training digits, with or without the `lam` expert; the chosen w is 0, which is `lam 1` draw for draw.
  The model itself gets worse, not only the samples, and the best weight is slightly negative: the labelled memory
  is already overconfident, and pooling toward the unlabelled one helps.
- **Why: the smoothing, in the sparse contexts.** A value neither context saw gets the bracket log((N_u + 3 alpha) /
  (N_c + 3 alpha)) > 0 whenever the labelled context is the rarer one, and it always is (it is the unlabelled one
  restricted to one label). So guidance raises values the label never produced, in proportion to how little it saw:
  speckle. The bracket does carry the label on average (+0.05 to +0.13 nats at the true value, by the labelled
  context's count), but not enough to pay for that; and `lam 1` already reads 0.98-0.997 as the label, which leaves
  guidance little to gain. Classifier-free guidance works on smooth learned conditionals, not on smoothed counts.

**Codes trained to factorize PMI** (`gen_learn.py` mode `pmi`). Two encoder MLPs, one per view ((label, position) and
the neighbourhood), trained so that their inner product equals the views' PMI, log p(lp, nb) - log p(lp) - log p(nb),
from the training counts with add-k smoothing over the whole 640 x 64 table (the target fixed, squared error over
every cell; k 0.5 set in advance); then x, y = top-p of the two encoders' vectors in the memory, as the other modes.
3 neighbours, seeds 0-2, sharp 1 (uniform guessing: ln 3 = 1.099 nats):

| codes | held-out nats/pixel | lam 0: accuracy / nearest / spread / roughness | lam 1: accuracy / nearest / spread / roughness |
|---|---|---|---|
| chunk (random) | 0.745 +- 0.015 | 0.447 +- 0.054 / 20.3 / 30.4 / 0.515 | **0.970 +- 0.022** / 9.0 / 13.9 / 0.388 |
| bp | 0.579 +- 0.021 | 0.138 +- 0.041 / 14.4 / 25.1 / 0.394 | 0.895 +- 0.023 / 8.7 / 12.6 / 0.313 |
| sam | **0.548 +- 0.008** | 0.193 +- 0.050 / 13.9 / 24.4 / 0.388 | 0.928 +- 0.014 / 8.5 / 12.2 / 0.311 |
| pmi | 1.128 +- 0.087 | 0.098 +- 0.003 / 21.4 / 30.2 / 0.292 | 0.545 +- 0.113 / 12.6 / 18.1 / 0.322 |

add-k on seed 0 (k 0.01 / 0.1 / 0.5 / 2): held-out 1.343 / 0.991 / 1.152 / 0.973 nats per pixel; `lam 1` accuracy
0.385 / 0.680 / 0.575 / 0.530; the encoders' fit to the target on seen cells, correlation 0.817 / 0.897 / 0.941 /
0.959.

- **The targets are too sparse to be useful.** The encoders fit them well (correlation 0.98 over all cells), but
  87.8% of the 640 x 64 cells have no count and a third of the rest were seen once or twice (counts 1 / 2 / 3+: 2.5%
  / 1.3% / 8.3% of cells): most of the target is the smoothing prior, and which cells rank highest changes with k.
- **And the codes merge the contexts the memory needs apart.** PMI over these views is low-rank, and top-p
  ternarization puts it on a few shared positions: the (label, position) codes overlap 0.43 of their positions on
  average (random codes: 0.03), 617 distinct codes of 640, on 177 of the 300 positions. The memory no longer tells
  labels or positions apart: held-out loss at or above uniform for every k, samples at chance without the label
  expert (0.10) and 0.55 with it. bp and sam, trained on prediction, stay as section 60 found them (better
  likelihood, worse samples, and over-smooth: roughness 0.31 against real digits' 0.39); random chunk codes remain
  the best for generation. A stop-gradient on the target does not stop pooling: PMI rewards exactly the sharing that
  loses the label.

```sh
uv run --with scikit-learn python -m triadic.gen_digits prep --out runs/gen_digits
uv run --with scikit-learn python -m triadic.gen_sweep guidance --out runs/gen_digits --seeds 11,12,13   # choose w
uv run --with scikit-learn python -m triadic.gen_sweep guidance --out runs/gen_digits --seeds 1,2,3      # report
uv run --with scikit-learn python -m triadic.gen_sweep nll                                                # exact counts
uv run python -m tern examples/tri_gen_digits.tern runs/gen_digits full 20 0 1 1 0 1 0.5   # ... sharp mix lam w
uv run --with scikit-learn python -m triadic.gen_learn pmi 3 0 3000 0 0.5                  # mode k shifts steps seed add-k
```

## 62. Is the two-memory generalization real? A fluke check, and compositional generalization (`dual_compose.py`)

Section 58's frame answers a held-out city's country facts at 0.88 / 0.99 (share 0.3 / 0.5). Its default memory is
exact, so that number is just its country classifier's accuracy: kNN-5 over the learned codes. Is that
generalization, or does the task make it easy?

**The fluke check** (`dual_memory.py`, shares 0.1-0.5, 5 seeds, `results/dual_check.txt`): the held-out -> country
score of the frame with each classifier, against a plain nearest-centroid classifier on the raw features (the mean of
each country's stored cities; no memory):

| frame's country classifier | share 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|
| flyhash SDR, kNN-5 | 0.20 | 0.40 | 0.57 | 0.82 |
| SAM-learned SDR, kNN-5 (section 58) | 0.37 | 0.79 | 0.89 | 0.99 |
| SAM-learned SDR, vote (every stored city, weighted by code overlap) | 0.42 | 0.84 | 0.92 | 0.99 |
| raw features, nearest centroid | **0.65** | **0.94** | **0.99** | **1.00** |
| G alone (SAM-learned codes, one cube) | 0.46 | 0.80 | 0.91 | 0.99 |

- **Not a fluke, but not more than a classifier either.** The result reproduces (0.89 +- 0.07 at share 0.3 over 5
  seeds), and the frame keeps own facts exact at every share (1.00). But its generalization is the classifier's,
  and the learned SDR is worse than the raw features it came from: top-p ternary codes (10 of 300) lose information
  the nearest centroid keeps. A vote over all stored cities beats kNN-5 (+0.03 to +0.05), but the gap to the raw
  features stays (0.23 at share 0.1). At share 0.5 the task is too easy to show anything. What the two memories add
  is the split itself: exact own facts (1.00) next to generalized country facts, where one cube trades them (G
  alone: 0.45 own at share 0.5).

**Compositional generalization** (`dual_compose.py`): a test a classifier on one label cannot pass. Cities have
two independent attributes, country (10) and climate (4): features sqrt(a) mu_country + sqrt(a) nu_climate + noise; 30
country-level, 30 climate-level and 30 city-level relations; 5 cities per (country, climate), one combination per
country never stored (10 unseen combinations, 50 cities), one city of every other combination held out, 120 cities
(10,800 facts) stored. The question: a city from a combination never seen. 5 seeds, lexicon-decoded recall:

| system | share | new combination -> country | new combination -> climate | held-out, seen combination: country / climate | own facts |
|---|---|---|---|---|---|
| E alone (random codes) | 0.25 | 0.10 | 0.25 | 0.09 / 0.23 | 1.00 |
| G alone (one cube, flyhash codes) | 0.25 | 0.43 +- 0.11 | 0.71 +- 0.05 | 0.70 / 0.84 | 1.00 |
| nearest stored city, copied | 0.25 | 0.28 +- 0.13 | 0.67 +- 0.16 | 0.94 / 0.98 | 1.00 |
| flat frame (a group per seen combination) | 0.25 | 0.34 +- 0.13 | 0.64 +- 0.15 | 1.00 / 1.00 | 1.00 |
| factored frame (a frame per attribute) | 0.25 | 0.74 +- 0.10 | 0.99 +- 0.02 | 0.99 / 1.00 | 1.00 |
| **factored frame, explaining away** | 0.25 | **1.00 +- 0.00** | **0.99 +- 0.02** | 1.00 / 1.00 | 1.00 |
| factored frame, explaining away | 0.15 | 0.91 +- 0.03 | 0.92 +- 0.04 | 0.88 / 0.97 | 1.00 |
| nearest stored city, copied | 0.15 | 0.28 +- 0.09 | 0.65 +- 0.12 | 0.64 / 0.86 | 1.00 |
| factored frame, explaining away | 0.35 | 1.00 +- 0.00 | 1.00 +- 0.00 | 1.00 / 1.00 | 1.00 |

- **Copying and flat lookup fail on new combinations by design.** The nearest stored city, or the nearest seen
  combination, shares at most one of the two attributes, so one of the two answers is wrong: 0.28-0.34 on country
  (chance 0.10) at every share, though they are near-perfect on held-out cities of seen combinations. One cube with
  shared codes blends similar cities and does no better (0.43).
- **Factoring is what generalizes.** Two frames, one per attribute: the groups are recovered from the stored facts
  (cities sharing a relation kind's values), each frame has its own default memory and its own classifier, and own
  facts stay in E. Climate is then exact on unseen combinations (0.99). Country lags (0.74) for a clear reason:
  every country's stored cities lack exactly the climate the new city has, so that climate pulls it toward the
  countries that stored it. **Explaining away** fixes it: classify the climate first, subtract its mean, classify
  the country on what is left (from the stored cities' features with their climate means removed): 1.00 / 0.99 at
  share 0.25, 0.91 / 0.92 at the hardest share, against 0.28 for copying.
- What does the work: the structure (attributes recovered from the facts, a default memory per attribute, one
  attribute explained away before the other), not code overlap in a cube; the memories store the defaults and the
  exceptions exactly. The classifiers here are nearest centroids on the raw features; the flyhash vote is much weaker
  (0.40 / 0.77 at share 0.25, without explaining away), as in the fluke check.

```sh
uv run python -m triadic.dual_memory --share 0.1,0.2,0.3,0.5 --seeds 0,1,2,3,4 --tag dual_check
uv run python -m triadic.dual_compose --share 0.15,0.25,0.35 --seeds 0,1,2,3,4
## 63. Text with chained memories: Overmann's deep temporal memory, ternary memories, borrowed codes, a fast in-context cube

Can triadic memories, chained and written by local rules (no backprop), learn text that generalizes? Section 50's
predictor matches exact two-word counts (0.20 top-1 on Wikipedia) and no more. All runs below: section 50's corpora
(gensim's Wikipedia excerpt and Lee news, `creating_text.py prep`), one seed, top-1 on known targets.

**Overmann's deep temporal memory** (`deep_temporal.py`: a numpy port of his deeptemporalmemory.c, MIT; seven
chained bigram encoders giving a fresh random code per n-gram up to 8 tokens, a predictor written on mistakes). It
learns a random 1000-digit sequence exactly (0.986 on the third pass, 0.999 on the fourth): exact long-range recall,
because its chunk codes are rare and evenly used. On text it collapses: 0.009 top-1 online on held-out Wikipedia,
0.000 on news (n-gram counts: 0.16). Binary cells fill on frequent contexts.

**Ternary memories** (`text_trit.py`, `text_dtm.py`: signed codes, trit cells with 2-trit accumulators written with
the prediction error, soft decode). The same deep temporal memory with ternary parts: 0.187 online (from 0.009); with
section 50's two-word predictor as a second expert (argmax s_deep + lam s_short, the digit generator's `lam`), 0.207
on held-out Wikipedia and 0.192 on news, level with count backoff (0.205 / 0.186). After 3 training passes then
frozen (`text_passes.py`): 0.298 on the training text, 0.191 on unseen Wikipedia, new contexts as good as seen ones
(0.187 / 0.192): back-off to the last word, no similarity. Codes learned online from the prediction error
(`text_learn.py`, reverse reads of the cube) do not help: learned while writing they move under the stored cells
(0.129 -> 0.10-0.11); learned, frozen and rewritten, they tie random codes (0.190 / 0.191).

(Word classes and a topic memory as extra experts, `text_chain.py`, count-based: -2.1% and -4.4% nats per token on
Wikipedia with 8000 words; not pursued.)

**Exact recall needs evenly used symbols.** Overmann's memory with his settings (binary, 10 of 1000, counters, top-p
read): random symbols, 128k triples, exact recall 1.000; the same with Zipf-distributed context tokens, 0.707; real
BPE text, 0.527 of one-answer contexts. Every fact under a frequent token writes crosstalk into the rows of its other
contexts. The delta rule fixes it (below: 0.99), as in section 42.

**Codes borrowed from a trained model** (`text_borrow.py`, `text_dual_borrow.py`): the integer hybrid's tied
embedding (32768 x 768, its BPE tokenizer: " dog" -> " dogs", " puppy"; " Paris" -> " Geneva", " Madrid"), a random
projection, the top p entries with their signs. Sparse codes (10 of 300) keep almost none of the similarity (Paris
shares 0 positions with its neighbours); dense ones (60 of 500) keep it (" dog" shares 20-25 positions with its
neighbours, random pairs 3.5). A delta-rule cube keyed by (code(t-2), code(t-1)), 20k BPE training tokens, 3
passes, frozen, beside the ternary deep temporal memory (exact, random chunk codes):

| model | one-answer training contexts recalled | new contexts: wiki val / test / news |
|---|---|---|
| general memory, random codes (60 of 500) | 0.996 | 0.046 / 0.050 / 0.035 |
| **general memory, borrowed codes** | 0.986 | **0.080 / 0.085 / 0.057** |
| exact memory (deep temporal) | 0.746 | 0.092 / 0.122 / 0.078 |
| exact + borrowed general (lam 0.25) | 0.861 | 0.100 / 0.128 / 0.081 |

- Borrowed similarity transfers: the same memory does ~70% better on unseen contexts with the embedding's codes
  than with random ones, and memorizes as exactly. Small in absolute terms; the similarity is the trained model's,
  not discovered by the memory.
- A longer key (`--window K`: the K tokens before the last, each through its own projection, decayed 0.7): training
  text 0.665 -> 0.910 (K 4) -> 0.926 (K 16), above the two-token ceiling (0.769); new contexts +0.015-0.02 top-1
  (general memory alone), top-5 on new contexts 0.142 -> 0.168 (Wikipedia test). K 16 is effectively ~5 at that
  decay.

**A fast in-context cube** (`--fast-doc D`): a delta cube for the current document, emptied every D tokens, each token
written one-shot right after it is predicted, keyed by random codes of (t-2, t-1); its vote added to the frozen slow
pair's. Votes standardized per cube, then weighted by each cube's confidence at that position (`gap`: the top token's
lead over the second, standardized), the fast cube's weight chosen on Wikipedia validation (documents of 3000
tokens; 17-21% of positions repeat a context from earlier in the same document):

| votes | all: wiki val / test / news | repeated in the document: wiki test / news | not repeated: wiki test / news |
|---|---|---|---|
| slow pair only | 0.119 / 0.150 / 0.090 | 0.163 / 0.056 | 0.147 / 0.096 |
| slow + fast, fixed weights | 0.133 / 0.185 / 0.108 | 0.329 / 0.222 | 0.146 / 0.089 |
| **slow + fast, confidence-weighted (gap)** | **0.142 / 0.199 / 0.121** | **0.375 / 0.257** | 0.152 / 0.098 |

- The fast cube doubles (Wikipedia) to quadruples (news) top-1 on contexts the document repeats: in-context
  copying, as a cache or a transformer's copying heads, one-shot and fixed-size. Confidence weighting lets it vote
  only when its read is sharp: it no longer costs anything elsewhere, and the slow pair gains too. Altogether +33%
  over the slow pair (0.150 -> 0.199, 0.090 -> 0.121).
- **What is generalization here:** the borrowed-code memory's transfer to unseen contexts (real, borrowed, small);
  the exact memory's back-off to the last token; and the fast cube's copying, which is memory of the current
  document, not abstraction. On contexts both new to training and not repeated in the document the whole system
  is about where the slow pair was (0.15 / 0.10). Not shown: compositional generalization on text, generation
  (every score here is next-token prediction from the real history), more seeds, larger data. Next: keys from the
  trained model's hidden states (its whole context, selectively) in place of a fixed sum of token embeddings.

Results: `results/text_trit.txt`, `text_dtm.txt`, `text_dual_borrow.txt`, `text_window.txt`, `text_fast.txt`,
`text_confidence.txt`. The embedding and tokenizer (`runs/borrow/E.npy`, `tokenizer.json`: the hybrid's `E` as int8
and its `tokenizer.json`) are not in the repo.

```sh
uv run python triadic/creating_text.py prep <gensim wheel> runs/text
uv run python -m triadic.deep_temporal --train 150000 --classes 0          # Overmann's DTM, binary
uv run python -m triadic.text_dtm                                         # ternary DTM + two-word predictor, online
uv run python -m triadic.text_passes --passes 3                           # 3 passes, then frozen
uv run --with tokenizers python -m triadic.text_dual_borrow --general borrowed --window 4 --fast-doc 3000
```

## 64. Softmax Collapse does not occur here (`reason.py --ce fixed`)

Barron, Gnanapragasam and Tschannen (2026, arXiv:2610.31642): standard cross-entropy rounds the target logit's
gradient to 0 once its margin m (target logit minus the log-sum-exp of the others) passes the precision cliff
(~16.6 nats in fp32), while the other gradients stay positive; under Adam this causes the Slingshot spikes of
grokking runs, and AdamW's margins settle near log(1/eps) = 18.4, just past the cliff. `--ce fixed` computes the
loss as softplus(-m), exact past the cliff; the log line now also reports the median answer margin and the
fraction of the batch past it. A/B, 20k steps, seed 0, one thread each (`results/reason_ce_*.txt`):

| setup | loss std / fixed | test_id std / fixed | margin median at 20k | past cliff |
|---|---|---|---|---|
| section 37, 1 loop (`--arch attn --ffns tri,tri --kv-bits 2 --entities 100 --relations 20 --train-frac 0.9`) | 0.085 / 0.085 | 0.955 / 0.952 | 4.9 / 5.0 | 0.000 |
| default data, `--arch attn-tri --loops 1` (memorizes: train_id 1.00) | 0.017 / 0.013 | 0.115 / 0.111 | 6.4 / 6.5 | 0.000 |

- **No example reaches the cliff**: with weight decay 0.1 the answer margins stay at 5-7 nats even after the
  training set is memorized, so the two losses compute the same gradients up to rounding and the runs agree within
  seed noise. The fix is free (`--ce fixed` keeps the same speed) but changes nothing in these setups.
- It would matter in runs whose margins grow past ~16 nats: no weight decay, much longer memorization, or bf16
  logits (cliff ~5.5).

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
- Port trit9-s to tern: the trit rule already exists in tern, `examples/trit_update.tern` (`update` on ptrit weights; the C builtin `trit_update` is deleted).
