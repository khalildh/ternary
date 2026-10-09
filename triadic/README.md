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

## Open

- Trit rule with more range per cell (9-level cells, or a per-plane scale like the BitLinear
  per-layer scale), γ decay and a decaying η.
- sr with a small step and more passes, or corrections only where the error is large.
- One-shot plain writes followed by delta passes (store now, consolidate later from a log of
  the facts); in the limit this should reach the same least-squares solution as delta from zero.
- Streaming: new facts arriving after consolidation.
