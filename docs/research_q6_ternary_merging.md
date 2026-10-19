# Q6: is merging broken for trained ternary models?

The question: merging triadic memories is exact, but trained models don't merge. Averaging the
integer hybrid's forks kept 41% / 78% of the two skills (triadic/README.md section 55), and TIES
on latent-free trits recalled facts at chance, with a fork flipping about 50% of trits
(docs/ties_merge.md). Is the coarse trit-update accumulator to blame, or something deeper?

**Answer.** On small all-trit MLPs trained here, the main cause is the **whole-level
accumulator (F = 0)**. Its stochastic rounding makes trits flip as a random walk. A fork that
only keeps training on the base task churns as many trits as a fork that learns a new skill:
36–58% of all trits. Any merge then adds the other fork's churn to each skill, and that churn
alone destroys the skill. With the **finer accumulator (F = 5, merge #25)** the noise flips
mostly go away, and trits merge about as well as BitNet-style latent QAT. That is
somewhat below plain floats and far from broken. Merging in the accumulator / latent space
instead of trit space adds nothing.

The other candidate explanations don't hold up here:

- **Permutations:** forks of one base stay aligned.
- **Linear connectivity:** same-task forks are linearly connected in trit space, even at F = 0.
- **Sign conflicts:** too rare (1.5–6% of trits) to explain the losses.

The two repo results come from different mechanisms:

- **ties_merge.md** used the MLX `trit2` rule, which has the same whole-level rounding. That is
  the F = 0 case here, and its 50% churn matches what we see.
- **The hybrid** keeps **int16 masters**, with no trit update. Its partial merge (41% / 78%)
  matches this study's latent and float rows: merges that are lossy because the deltas are
  large, a regime that floats share.

## Setup (`mergelab/`, numpy, CPU, 1 core per run)

**Data.** No MNIST download was reachable, so the data is the 5,000 MNIST digits bundled with
`mlxtend`: 4,000 for training and 1,000 for test.

**Model.** 784 → 64 → 64, with trit weights, parameter-free RMSNorm and ReLU, and one float head
per task. Only the body is merged.

**Base.** 2,000 steps of 10-way classification on upright digits.

**Forks.** Each fork starts from the base with a fresh optimizer state.

- A: rotated-90° digits.
- B: pixel-permuted digits (pair `rp`). Both need new first-layer features.
- A′: task A with another seed.
- Null fork N: more steps on the base task.

**Main protocol: frozen shared heads** (`--frozen-heads`). Each task's head is a probe fitted on
the base body and then frozen. The forks train only the body, so each skill lives entirely in
the trits and a merge can't fail just because the heads no longer match. Scores:

- **Gain kept** = (merged acc − base acc) / (fork acc − base acc), with the same frozen head
  throughout. Below 0 means the merge is worse than not fine-tuning at all.
- **Re-probed:** the same quantity with a fresh head fitted on the merged body. It measures
  whether the features survive at all.

**Body optimizers compared:**

| kind | rule |
|---|---|
| `trit-f0` | the latent-free trit update of docs/integer_update.md in float form, whole-level accumulator (F = 0), η = 0.12, γ = 3e-3 |
| `trit-f0-slow` | the same with η = 0.03 (τ = 0.2 in ties_merge.md terms) |
| `trit-f5` | the same with F = 5 fractional bits |
| `latent` | float latent with absmean ternary codes, STE, Adam 1e-3 (BitNet QAT) |
| `float` | float weights, Adam 1e-3 |

**Accumulator space.** The trit update's state (w, A) has a continuous coordinate
λ = w − A/2. A flip at |u| = 2 followed by the reset leaves λ unchanged, so the update is SGD on
λ with hysteresis rounding. Two ways to merge in λ:

- `lam`: merge λ, then round it.
- `lamh`: merge λ, then move a trit away from the trit-space merge only when λ is a full unit
  from it. This uses the update's own hysteresis, and re-encoding a single fork this way is
  exact.

Two seeds for every number. Run time is about 15 min per seed per script.

```sh
R="uv run --with scikit-learn --with mlxtend --with scipy python -m"
OPENBLAS_NUM_THREADS=1 $R mergelab.extra --pair rp --frozen-heads --seed 0   # tables 1-2
OPENBLAS_NUM_THREADS=1 $R mergelab.lmc --pair rp --seed 0                    # table 3
OPENBLAS_NUM_THREADS=1 $R mergelab.run --pair shared --seed 0                # tables 4-6 (fresh heads)
uv run python -m mergelab.report > mergelab/results/report.md               # all tables
```

## Table 1: merges with frozen shared heads (pair rp, gain kept A / B in %)

| kind | fork steps | codes moved by fork A / by null fork | trit-space (or latent / float) avg | TIES | `lamh` avg | `lamh` TIES | A merged with the null fork (avg) | avg, re-probed |
|---|---|---|---|---|---|---|---|---|
| trit-f0 | 150 | 35% / 36% | 43 / 8 | −211 / −123 | 43 / 3 | −173 / −90 | −16 | 94 / 93 |
| trit-f0 | 1500 | 59% / 58% | −70 / −23 | −368 / −203 | −76 / −15 | −339 / −161 | −73 | 84 / 91 |
| trit-f0-slow | 150 | 17% / 16% | −1 / 4 | −74 / −35 | 3 / 4 | −49 / −28 | −13 | 77 / 87 |
| trit-f0-slow | 1500 | 51% / 51% | −84 / −79 | −378 / −250 | −80 / −75 | −304 / −220 | −20 | 63 / 73 |
| **trit-f5** | 150 | 9% / 4% | 62 / 75 | **82 / 78** | 62 / 76 | 76 / 69 | 61 | 85 / 87 |
| **trit-f5** | 1500 | 21% / 12% | **59 / 81** | 25 / 65 | 58 / 80 | 31 / 71 | 71 | 89 / 100 |
| latent | 150 | 12% / 8% | 71 / 62 | 74 / 67 | | | 61 | 77 / 81 |
| latent | 1500 | 25% / 10% | 67 / 69 | 65 / 48 | | | 69 | 85 / 91 |
| float | 150 | (all) | 84 / 79 | 87 / 79 | | | 84 | 89 / 93 |
| float | 1500 | (all) | 82 / 82 | 76 / 77 | | | 86 | 88 / 88 |

Fork accuracies are 87–93% for every kind, against a base (frozen probe) of 72–79%. The 500-step
rows sit between the two shown; they are in `mergelab/results/report.md`. "Codes moved" for
latent is the fraction of effective trit codes changed.

1. **At F = 0 the trit task vector is mostly noise by volume.** A null fork, which learns
   nothing new, moves as many trits as a skill fork: 36% vs 35% after 150 steps, 58% vs 59%
   after 1500. Merging A with the null fork alone drops A below the base (−16% to −73%). TIES is
   worst, because it takes every move of both forks, so it unions their noise.
2. **A lower gain at F = 0 doesn't fix it.** η/4 (`trit-f0-slow`) moves fewer trits per step,
   but the null fork still moves as many as the task fork, and the merges are as bad. Neither a
   smaller step nor a shorter run fixes the whole-level rounding.
3. **F = 5 removes most of the noise.** The null fork moves 4–12%, half or less of what the
   task fork moves. Merges keep 58–82% of each skill, in the range of latent QAT (48–74%) and a
   little below float (76–87%).
4. **Accumulator space doesn't help.** `lamh` (merge λ, requantize with hysteresis) matches
   trit-space within noise for every kind, avg and TIES alike. Plain rounding of a merged λ
   (`lam`, tables 4 and 6) is worse: rounding λ rewrites the 5–12% of trits that hysteresis had
   kept, and re-encoding a *single* fork through `lam` already loses 21–89% of its gain. The
   accumulator holds sub-threshold pressure, and averaging that pressure carries no information
   the trits lack.
5. **Features mostly survive even at F = 0.** Re-probed, the F = 0 averages keep 84–94% of
   A's gain. What breaks is the readout: noise flips move what each unit computes, and the
   frozen head can't follow.

## Table 2: how much of a task vector is "flip noise"

Fork-steps 1500. Shared pair (`run.py`, fresh heads, the same rule):

| kind | trits moved by A | A′ (same task, other seed) moved the same trit the same way, given A moved it | chance (independent) | A and B both moved, opposite signs |
|---|---|---|---|---|
| trit-f0 | 57% | 32% | 15% | 5.8% |
| trit-f0-slow | 46% | 27% | 14% | 5.2% |
| trit-f5 | 19% | 34% | 6% | 1.8% |

- **Two seeds of one task barely agree.** Only a third of A's moves are reproduced by A′. At
  F = 0 that is about 2× chance, at F = 5 about 6×.
- **The shared moves aren't the skill either.** Keeping only the moves A and A′ share gives
  −109% to +15% of A's gain (`consensus A∩A'` rows in report.md).
- **Sign conflicts between forks are rare** (1.5–6% of trits), so TIES' sign election has
  little to arbitrate. The damage comes from the moves that don't conflict.

## Table 3: linear interpolation with frozen heads (rp, 1500 steps)

Accuracy at t = 0, 0.1, …, 1, from fork X to fork Y.

| kind | space | A → A′, on task A | A → B, task A ; task B |
|---|---|---|---|
| trit-f0 | trit-space | 90 90 90 89 89 **88** 86 86 91 91 91 | 90 90 90 80 80 **67** 47 47 9 9 9 ; 13 13 13 54 54 **68** 76 76 90 90 90 |
| trit-f5 | trit-space | 92 92 92 92 92 **93** 93 93 92 92 92 | 92 92 92 90 90 **87** 75 75 38 38 38 ; 28 28 28 69 69 **88** 90 90 92 92 92 |
| latent | latent | 93 93 92 92 93 **92** 92 92 93 93 93 | 93 93 92 91 90 **88** 84 80 75 68 58 ; 28 44 58 69 79 **86** 89 90 91 91 92 |
| float | float | 93 94 94 94 94 **94** 94 94 93 93 94 | 93 93 93 93 92 **90** 88 85 80 74 65 ; 54 66 75 82 87 **89** 90 91 92 92 92 |

Trit-space interpolation is `round_half_away((1 − t) w_A + t w_B)`, so it changes in steps.

- **There is no barrier between same-task forks, in any space, even at F = 0.** The trit midpoint
  of A and A′ scores 88 against 90 / 91 at the ends. Trained trit nets of one base are linearly
  mode-connected, so connectivity is not what breaks.
- **The A–B midpoint is where F = 0 fails:** 67 / 68 (below the base's 76 / 72), against
  87 / 88 (F = 5), 88 / 86 (latent) and 90 / 89 (float).
- Using λ itself as float weights (`lam-cont`, in report.md) is a different network, 73–76% at
  the ends. It shows no barrier for A → A′ either.

## Table 4: permutations (shared pair, `run.py`)

| kind | weight matching A ↔ B: units mapped to themselves (layer 1 / 2) | separate bases, avg, gain kept A / B | the same after weight-matching the bases |
|---|---|---|---|
| trit-f0 | 0.09 / 0.02 | −47 / −23 | 3 / 11 |
| trit-f5 | 1.00 / 0.97 | −81 / −35 | 14 / 15 |
| latent | 1.00 / 1.00 | −48 / 6 | 25 / 24 |
| float | 1.00 / 1.00 | −25 / −1 | 16 / 6 |

- **Forks of one base stay aligned** at F = 5 and for latent and float: weight matching returns
  the identity.
- **At F = 0 the matching fails to find the identity.** Each unit's trits are so churned that
  the correlation signal is gone. That is a symptom of the noise, not a real permutation;
  aligning didn't improve the F = 0 merges.
- **Separately initialized bases don't merge** for any kind (as in float networks of this size),
  and Git Re-Basin weight matching recovers only part of the loss. Shared-base forking is
  required, but it is not the problem here.

## Table 5: random parts of one fork's delta (shared pair, gain kept on A, %)

| kind | keep a random 25% of A's changes | 50% | 75% | 90% |
|---|---|---|---|---|
| trit-f0 | −88 | −7 | 57 | 89 |
| trit-f5 | −63 | 22 | 82 | 94 |
| latent | −34 | 51 | 90 | 97 |
| float | 23 | 75 | 96 | 98 |

- **Trit task vectors are more all-or-nothing than float ones.** Half of a float delta keeps 75%
  of the skill; half of an F = 0 trit delta keeps none.
- **This is the ternary-specific residue, and it's moderate.** It is why even F = 5 averaging
  trails float by 10–20 points. Averaging two forks keeps roughly half of each fork's unshared
  moves, and in trit space dropping a move costs a whole unit.
- Scaling the λ delta instead (`lamh` of base + p·Δλ) is worse than masking at every p.

## Table 6: fresh per-fork heads (shared pair: mod-3 and ≥5 on rotated digits, `run.py`, 1500 steps)

Each fork trains its own new head; the merged body is evaluated with the fork's head.

| kind | avg (trit-space or latent / float) | TIES | `lamh` avg | A + A′ avg, on A | re-probed avg |
|---|---|---|---|---|---|
| trit-f0 | −37 / 9 | −123 / −60 | −35 / 1 | 39 | 61 / 78 |
| trit-f0-slow | 3 / 16 | −64 / −22 | 4 / 16 | 72 | 68 / 75 |
| trit-f5 | 26 / 42 | −24 / 6 | 26 / 36 | 79 | 78 / 82 |
| latent | 41 / 72 | 45 / 62 | | 78 | 78 / 88 |
| float | 28 / 47 | 23 / 56 | | 83 | 72 / 79 |

- **Every kind loses more** with heads that co-adapted to their fork. The ordering is the same:
  F = 0 is clearly worst, and F = 5 is in the latent / float range.
- The `shift` pair (rotated vs inverted digits) is in report.md too, but its task B gained only
  2–9 points over the base, so its B percentages are not meaningful.

## Conclusions

The explanations, from most to least important:

1. **Accumulator granularity, F = 0 rounding noise (dominant).** Whole-level stochastic rounding
   gives an accumulator below threshold a coin-flip chance of crossing it. A fork rewrites 35–60%
   of the trits whether or not it learns anything, and merging adds that rewrite to the other
   skill. F = 5 cuts the null-fork churn 5–9× and turns negative merges into 58–82% kept.
   Lowering η at F = 0 doesn't help.
2. **The ternary step (residual, moderate).** Trit deltas are all-or-nothing (table 5), so
   averaging, which drops about half of each fork's unshared moves, costs 10–20 points more than
   in float.
3. **Not the cause in shared-base forks:**
   - permutation misalignment (identity alignment at F = 5);
   - linear-mode connectivity (no barrier, even at F = 0);
   - sign conflicts (1.5–6% of trits);
   - which space the merge happens in (λ / accumulator ≈ trit space).

**Merge recipe that worked:**

1. Fine-tune each fork from the shared base with the trit update at **F = 5** (`state_frac(W, seed, 5)`, `HP.acc_frac = 5`).
2. Keep shared readouts frozen (or re-fit only the heads).
3. Merge in **trit space**: TIES for short fine-tunes (82% / 78% at 150 steps), plain average for
   long ones (59% / 81% at 1500 steps).

Merging accumulators (λ, with the update's hysteresis) is equivalent, and rounding the
accumulators is worse. For forks already trained at F = 0, merging can't be repaired after the
fact: the moves A and A′ share don't carry the skill, and neither does any per-trit filter we
tried.

## Caveats

- **Toy scale and an easy task:** a 784-64-64 MLP on 4,000 MNIST digits. Only two seeds, and
  the accuracy differences of a few points carry about ±2–3 points of noise.
- **The trit update is reimplemented in float numpy** (`mergelab/lib.py`), not the tern / integer
  kernels. That means the float normalizer, no normalizer lag, and NumPy's PRNG. It follows the
  rule's levels, threshold, reset and stochastic rounding.
- **These are classification bodies with separate heads.** In an LLM the shared embedding,
  unembedding and norms also move (ties_merge.md table 2), which this study removes by freezing
  the heads.
- **The hybrid's own forks were not re-run**: no checkpoints or data here. That model uses int16
  masters, so F does not apply to it. The prediction for it is the latent / float rows: partial
  merges in a large-delta regime, improved by smaller fine-tunes.
- **The ties_merge.md experiment was not re-run with a finer `trit2` accumulator.** That MLX rule
  also rounds to whole levels, so the prediction is the F = 0 rows. A separate agent tests
  coarse vs fine directly on that TIES experiment.
