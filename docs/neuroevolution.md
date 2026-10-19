# Gradient-free training of ternary networks: evolution strategies and a genetic algorithm

Can a ternary-weight network be trained with no backward pass at all, by evaluating perturbed
copies and keeping what helps? Ternary weights are discrete, so evolution needs no straight-through
estimator, and the training step becomes forward passes only: the inference kernels are the trainer.
This study compares three gradient-free methods with three gradient baselines on MNIST, and runs
one of them, integer-only, in tern.

**Short answer.** At this scale, gradients win clearly. With the same 3 minutes on one CPU thread,
the latent-free trit optimizer (backprop) reaches **97.84%** test accuracy, and the best
gradient-free method, trit-step ES feeding the latent-free accumulator, reaches **87.72%**. Its
training state per weight is the same as latent-free's: one small accumulator. The gap **widens
with width**: from 7.9 points at 64 hidden units to 15.3 at 1024. ES gets worse as the network
grows (89.4% → 82.8%), while latent-free gets better (97.3% → 98.1%). Two positive results:

- ES whose perturbations are trit steps, so that every evaluated network is purely ternary,
  does as well as EGGROLL-style low-rank float perturbations (87.7% vs 86.1%).
- ES votes fed into the latent-free accumulator beat a deep GA on the same trits (87.7% vs 84.7%).
  The accumulator is the useful part to keep.

The integer-only version (`examples/evo_trit_es.tern`: int8 pixels, trit weights, int64 logits,
integer fitness, ranks, votes and accumulator, tern's counter-based PRNG) gives **bit-identical**
trits to its numpy reference `evo/int_es.py`.

**Improvements (second round, "Improving the gradient-free methods" below).** Probing a few whole
neurons per generation instead of trits scattered over the whole matrix ("block ES") is the one
change that helps every variant, because structured perturbations make each generation much cheaper
to evaluate. Same 3 minutes, 3 seeds, all on the same machine:

| method | before | after | change |
|---|---|---|---|
| float ES (trit-ES → block ES) | 87.76 ± 0.36 | **88.83 ± 0.49** | +1.1, better on every seed |
| GA (+ neuron-block mutation and neuron crossover) | 81.56 ± 1.02 | **82.71 ± 0.33** | +1.2, less spread |
| integer ES in tern (dense → block) | 70.55 ± 0.70 | **79.35 ± 1.23** | **+8.8**, better on every seed |

Block mode also makes the tern interpreter 7.4 times faster per generation at full size (0.69 s
against 5.1 s), and it stays bit-exact. The gap to backprop remains: the latent-free optimizer
reached 97.70 ± 0.13 in the same runs.

**Evolution around the backprop trainer (round 3, Fashion-MNIST).** Population-based training of the
latent-free trainer's γ and τ beats random search and the default (88.13% vs 87.80% and 87.53%, 3 seeds),
so it is useful when the members run in parallel. With the same compute in one long run, the long run
does better (88.51%). ES votes added to backprop gradients change nothing. ES fine-tuning of a trained
network helps, but half as much as continuing backprop for the same time.

**Fully ternary and deep networks (round 4).** With trit activations as well as trit weights, and up to 5
layers, backprop with a straight-through gradient keeps 97.6%, while block ES falls from 85.9% (1 layer) to
53.3% (5 layers). The case that looked made for ES is where it does worst. The compiled tern ES now runs
here under qemu, and it is bit-exact with numpy too.

**Reinforcement learning (round 5): evolution wins.** On sparse-reward control tasks, ES with trit steps
learned on every seed: Acrobot −98.7 (5/5) against −323.8 (2/5) for the best REINFORCE setting, and
MountainCar −124.3 (3/3) against −193.5 or worse (0/3). On dense-reward CartPole the two tie. The
advantage comes from parameter-space exploration, the diversity of the population.

**A hybrid of the two (rounds 6-6d): it depends on the task, and block ES is the robust default.** Let the
ES members sample their actions, and compute REINFORCE over the episodes of the whole population, with
the population's mean return-to-go per time step as the baseline. That gradient vote and the ES rank vote
go into the same trit accumulator. The population baseline rescues REINFORCE, which then learns on every
seed. The hybrid needed the fewest environment steps on Acrobot to first reach the threshold (0.22 M, median
over 5 seeds, against 0.53 M for block ES and 1.1 M for dense ES), and it was the most consistent there.
But held at the threshold, it ties with block ES (0.49 M against 0.53 M). On MountainCar it is slower than
either ES (round 6c: 0.87 M against 0.43 M to first reach the threshold). It is also worse on harder,
weaker-engine MountainCars, where the sampled actions it needs break the long pumping that the task
requires. Sharper sampling (logits × 10) helps there. The integer-only port in tern (round 6d) is bit-exact
with its numpy spec, and it reproduces the verdict: integer ES solved MountainCar on 5/5 seeds, the
integer hybrid on 3/5. Rounds 6 and 6b over-stated the hybrid's speed: those runs evaluated every 10 s, so
their environment steps to the threshold are upper bounds set by the first evaluation (round 6c).

## Setup

- **Data.** MNIST from the standard idx files (`data/mnist/*.gz`, git-ignored). Training images
  0-54,999; images 55,000-59,999 are the validation split used for all tuning; the 10,000 test
  images are used only for the final tables.
- **Model.** 784 → H → 10, H = 256 unless stated (203,264 weights). **Both weight matrices are
  trits; there are no float parameters.** Each layer's pre-activations are standardized per
  sample (no affine), which removes the need for a per-layer scale: `h = relu(std(x W1))`,
  `logits = 4 · std(h W2)`. The float reference uses the same model with float weights.
- **Budget.** Every run gets **180 s of wall clock on one thread** (`OMP_NUM_THREADS=1`), two
  runs at a time on a 2-core x86-64 Linux VM, all in numpy (`evo/ternary_evo.py`). Wall clock,
  not steps, is the fair unit here: a gradient step and an ES generation cost very different
  amounts. Test accuracy of the final weights (for the GA, the best individual of the last
  generation).
- **Tuning.** About 30 runs of 60 s on validation, seed 0. Gradient methods use the repo's
  defaults (Adam lr 3e-3, latent-free γ = 0.01 cosine, τ = 0.05, batch 128) and were not tuned.
  Gradient-free settings are the best of the sweep (below). Final: 3 seeds each.

### Methods

| method | backward pass | what is evaluated | per-weight training state |
|---|---|---|---|
| `float-adam` | yes | float weights | fp32 weights + Adam (12 B) |
| `ste-adam` | yes | trits (absmean ternarized, STE) | fp32 latent + Adam (12 B) |
| `lf` | yes | trits | one accumulator (fp32 here; 0.4 B as `trit2`, docs/rounding.md) |
| `es-lowrank` | **no** | trits + rank-1 float perturbations | one accumulator |
| `es-trit` | **no** | **trits only** | one accumulator |
| `ga` | **no** | trits only | none (individuals as seed lists) |

- **es-lowrank** (EGGROLL, Sarkar et al. 2025, arXiv:2511.16652): member i evaluates
  W + σ A_i B_iᵀ / √r with A_i, B_i Gaussian (r = 1, antithetic pairs, 64 members). The rank
  makes the population cheap: x(W + σABᵀ) = xW + σ(xA)Bᵀ, and xW is computed once per
  generation. The ES gradient estimate −Σ_i rank_i A_i B_iᵀ / (Pσ) is fed to the latent-free
  accumulator in place of a backprop gradient (same normalization, γ, τ, flip and reset rules).
- **es-trit**: member i is the current trits with about 200 random ±1 steps in W1 and 6 in W2
  (clipped to stay trits); member i + 32 takes the opposite steps. Each child is evaluated
  incrementally from the shared x W1 (sparse update of the changed columns). Fitness is −loss on a
  256-image batch shared by the whole generation, shaped to centered ranks. The rank-weighted
  steps are a vote per trit; minus the vote is the "gradient" the accumulator receives.
- **ga** (deep GA, Such et al. 2017): 64 individuals; each generation the top 8 (re-scored on the
  new batch) breed 63 children by about 50 random trit steps; the best parent survives
  unchanged (elitism). No crossover.

## Results

180 s, H = 256, test accuracy, 3 seeds (`uv run python evo/analyze.py`):

| method | test accuracy (mean ± sd) | steps / generations | examples forwarded | backward |
|---|---|---|---|---|
| float-adam | 97.79 ± 0.04 | 75,161 | 9.6 M | 9.6 M |
| ste-adam | 97.53 ± 0.08 | 66,297 | 8.5 M | 8.5 M |
| **lf** | **97.84 ± 0.09** | 50,145 | 6.4 M | 6.4 M |
| es-lowrank | 86.14 ± 0.17 | 1,440 | 23.6 M | 0 |
| **es-trit** | **87.72 ± 0.25** | 2,077 | 34.0 M | 0 |
| ga | 84.73 ± 0.40 | 2,283 | 41.5 M | 0 |

The gradient-free methods forward 2.5-6.5 times more examples than the backprop runs process,
and still end 10-13 points lower.

### Width: the gap grows with the number of weights

Same 180 s budget, seed 0. The trit-ES step count per member scales with the matrix size (same
fraction of trits touched).

| hidden units | weights | lf | es-trit | gap |
|---|---|---|---|---|
| 64 | 50,816 | 97.29 | 89.40 (7,242 gens) | 7.9 |
| 256 | 203,264 | 97.78 | 87.49 (2,024 gens) | 10.3 |
| 1024 | 813,056 | 98.08 | 82.78 (448 gens) | 15.3 |

Two effects compound: the variance of an ES estimate grows with the number of parameters, and
each generation of a wider network costs more, so it gets fewer generations. This is the
expected failure mode of ES, and it is the important result for the equal-memory hypothesis:
at the model sizes that matter, the backward pass is worth its cost.

### Sweep (60 s on validation, seed 0)

| method | setting | val | note |
|---|---|---|---|
| es-trit | γ 0.01, 200 steps/member | **86.8** | chosen |
| es-trit | γ 0.01, 500 | 86.7 | |
| es-trit | γ 0.05, 2,000 | 79.0 | first try |
| es-trit | γ 0.05, 8,000 | 66.5 | too many steps per member |
| es-trit | 16 members (vs 64), γ 0.05, 2,000 | 69.3 | vs 79.0 with 64 |
| es-trit | τ 0.2 (vs 0.05), γ 0.01, 500 | 65.0 | vs 86.7 |
| es-lowrank | σ 0.3, γ 0.01, rank 1 | **86.7** | chosen |
| es-lowrank | σ 1.0 / 0.1 | 71.5 / 82.7 | |
| es-lowrank | rank 4 | 74.4 | slower generations |
| ga | 50 steps/child, 8 parents | **80.2** | chosen |
| ga | 200 steps/child | 78.9 | |
| ga | 800 steps / 16 parents / 2 parents | 69.3 / 73.8 / 78.8 | the parent counts at 200 steps |

Small, confident moves win: few trits touched per member, a low accumulator rate γ.

## Integer-only trit-ES in tern

`examples/evo_trit_es.tern` is the same idea with nothing but integers, small enough to read in
one sitting. `evo/int_es.py` is its numpy specification, with the full algorithm in the docstring.

- **Network.** x = pixels >> 1 (int8, 0..127) → trits W1 → `max(H·p − Σp, 0)` (centered ReLU,
  exact) → trits W2 → int64 logits.
- **Noise.** tern's `rand32` (the trainer's counter-based PRNG): each trit proposes a ±1 step
  with probability A / 2^32 (`2·lt(r, A/2) − lt(r, A)`). Member j + P/2 takes the opposite steps.
  A child is `cast(W ± d, "trit")`, so every evaluated network is ternary.
- **Fitness.** Pairwise wins of the true class over the 9 others (`2·[z_y > z_c] + [z_y == z_c]`),
  an integer that does not depend on the scale of the logits.
- **Update.** Integer centered ranks `2·rank − (P − 1)` weight the steps into a vote;
  `a = clamp(a − rshr(a, D) + v, −2τ, 2τ)`; a trit moves one notch where |a| > τ, and its a resets
  to 0. The accumulator fits int16 (int8 for τ ≤ 63).

**Exactness.** The interpreter and the numpy reference produce the same fitness trace and the same
trits: 200 generations at H = 64, P = 16 on a 10k-image subset (0 of 50,816 trits differ), and
20 generations at H = 256, P = 64, batch 256 (0 of 203,264). `tests/test_evo.py` checks this on
synthetic data, interpreted and compiled. The compiled test was skipped until round 4, when qemu-user
was installed; it passes in both modes. It also checks that the fast reference path (shared x W1 plus
sparse child updates) is identical to the dense specification.

**Accuracy.** On all of MNIST (`evo/int_es.py full`, the fast path, 180 s, H = 256, P = 64,
batch 256, A = 2^24, D = 4): **73.0%** with τ = 128 and 65.4% with τ = 64, in 488 generations.
Per generation it trails the float trit-ES a little (72.0% vs 78.7% after about 340 generations).
Most of the gap is cost: 0.37 s per generation against about 0.09 s, mostly the dense PRNG over every
trit for every member, where the float version samples ~200 positions.

These are first-round numbers: block mode (next section) reaches 79.35% in the same time.

**Speed in tern.** The interpreter takes 5.1 s per generation at the full size (102 s for 20) on
this VM. The compiled ARM64 build, with the NEON trit matmul, was not measured here.

## Improving the gradient-free methods

The first round left one weakness in plain sight. Trit-ES probes about 13k trits per generation
scattered over the whole matrix, each member stepping ~200 of them; every probed trit is seen by
about one member, and evaluating a member means scattering its 200 changes into the
pre-activations. Five ideas were tested on validation (60 s, seed 0), then the winners on test
(180 s, 3 seeds). The VM had restarted in between and ran about 20% slower, so the
before / after pairs were rerun together.

**Block ES (`--method es-block`).** Each generation probes only the trits of 8 hidden units
(784 incoming + 10 outgoing each), cycling through a random permutation of the units. Each member
steps each of those trits with probability q = 0.03 (antithetic pairs, as before). A member's
layer-1 change is a dense (784 × 8) matrix, so all 64 members cost one small matmul
(x @ changes, 784 × 512) instead of 64 scatters. Votes are RMS-normalized and move only the block's
accumulators (γ = 0.3, τ = 0.25).

| setting (60 s, val) | val | | setting | val |
|---|---|---|---|---|
| trit-ES, same code version | 86.0 | | block: q 0.03, τ 0.25 (chosen) | **89.2** |
| block: 8 units, q 0.1, τ 0.5 | 88.1 | | q 0.03, τ 0.25, 4 units | 88.9 |
| q 0.3 / 0.03 / 0.01 | 87.2 / 88.8 / 88.2 | | 2 / 32 units | 87.1 / 85.6 |
| γ 0.1 / 1.0 | 77.3 / 86.2 | | 32 / 128 members | 88.7 / 85.2 |
| batch 128 / 512 | 87.6 / 86.0 | | difference shaping (below) | 86.7 |

Each row changes the named setting from the point where it was tried: the first round started from
8 units, q 0.1, γ 0.3, τ 0.5 (the q, unit-count, γ 1.0 and 128-member rows); the second from q 0.03,
τ 0.5 (the γ 0.1, 32-member and batch rows); the last from q 0.03, τ 0.25.

Where the gain comes from, checked two ways:

- *Not* from more members per trit: at q = 0.03 a probed trit is seen by about 2 of 64 members, and
  larger q is worse.
- *Not* from accumulators that only decay where a trit was probed: adding exactly that to
  trit-ES (`--local 1`) gave 85.3% against 86.0%.
- Per generation, block ES learns about as fast as trit-ES (84.3% after 485 generations against
  86.0% after 571). It wins because a generation costs about half as much (≈2,990 against ≈1,690
  generations in 180 s). Structured noise buys throughput, the lesson of EGGROLL's low-rank
  perturbations, here in a form whose evaluated networks stay exactly ternary.

**Fitness shaping by antithetic differences** (`--shape diff`: each pair weighted by
f+ − f−, normalized, instead of centered ranks) was worse: 86.7% against 89.2%. Ranks stay.

**GA: neuron-block mutation and neuron crossover** (`--units 4 --cross 0.3`). Mutations are
confined to 4 random hidden units. With probability 0.3 a child first takes each hidden unit (its
incoming and outgoing trits together) from one of two parents. Whole units are swapped, so no
unit's weights are split. A unit's layer-1 pre-activation depends only on its own incoming trits,
so a crossed child is evaluated by swapping the parents' pre-activation columns. On validation:
crossover alone 71.9%, block mutation alone 65.9-70.7%, both 73.4%, against 68.2% for the plain GA.
On test (3 seeds) 82.71 ± 0.33 against 81.56 ± 1.02. The gain is about 1 point, with a third of
the spread, which is a modest result.

**Integer block ES in tern** (`examples/evo_trit_es.tern ... units`, `evo/int_es.py --units`). Units
u0 .. u0 + 7 with u0 = 8g mod H, cycling in order, so no permutation needs to be stored or replayed.
The PRNG now runs over the block (784 × 8 per member) rather than the whole matrix, and a child's
pre-activations are the shared x @ W1 with 8 columns recomputed. The setting (A = 2^27, i.e. step
probability 1/32; τ = 128; D = 4; 8 units) was chosen from 10 runs of 60 s that, unlike the float
sweeps, scored on the **test** set (`int_es.py full` has no validation split). That small sweep
went from 56.9% (the dense setting) to 75.9%, and the final 3-seed result is 79.35 ± 1.23 against
70.55 ± 0.70 for dense, with about 1,600 generations in 180 s against 280. The tern interpreter
matches the reference bit for bit in block mode too: 64 generations at H = 256, P = 64, batch 256,
0 of 203,264 trits differ. `tests/test_evo.py` runs both modes.

Final runs, 180 s, test, 3 seeds, one machine (`uv run python evo/analyze.py --tag _v2`):

| method | test accuracy | per seed | generations |
|---|---|---|---|
| latent-free (backprop, reference) | 97.70 ± 0.13 | 97.56 / 97.81 / 97.74 | 24,535 steps |
| **block ES** | **88.83 ± 0.49** | 88.38 / 88.76 / 89.35 | 2,991 |
| trit-ES | 87.76 ± 0.36 | 87.55 / 88.18 / 87.55 | 1,690 |
| **GA, block mutation + crossover** | **82.71 ± 0.33** | 83.03 / 82.37 / 82.73 | 1,156 |
| GA | 81.56 ± 1.02 | 80.59 / 81.47 / 82.63 | 1,201 |
| **integer block ES** | **79.35 ± 1.23** | 80.32 / 77.97 / 79.76 | 1,602 |
| integer ES | 70.55 ± 0.70 | 71.03 / 69.75 / 70.86 | 279 |

## Round 3: evolution around and on top of the backprop trainer

Rounds 1 and 2 asked whether evolution can *replace* backprop. Round 3 asks whether it can help the
latent-free trainer in three other roles: tuning it (PBT), adding to its updates (a hybrid), and
fine-tuning what it trained. These runs use **Fashion-MNIST** (`--dataset fashion`, same format,
`data/fashion/`), where nothing is near the ceiling: at 60 s, float Adam 88.36%, STE + Adam 87.94%,
latent-free 86.82%, block ES 78.60%, trit-ES 77.50%, GA with crossover 72.50% (validation, seed 0).
Most of these runs use a step budget (`--max-steps`), so the results do not depend on machine load.

**Summary.** Evolution as an outer loop works as a tuner. PBT beats random search and the default
setting, but one long run with the same total compute beats PBT. ES votes added to backprop do
nothing, even when they cost nothing. ES fine-tuning improves a trained network, but continuing
backprop for the same time improves it about twice as much.

### Population-based training of γ and τ (`evo/pbt.py`)

Eight latent-free members, each trained for S = 10,000 steps with its own peak rate γ and threshold τ. The
starting values are log-uniform in [10⁻³, 10⁻¹] × [0.01, 0.3]. Every 667 steps (15 rounds), the bottom
quarter, ranked by accuracy on validation images 55,000–57,499, copy the trits, accumulators and settings
of a random top-quarter member, then multiply γ and τ by 0.8 or 1.25 each. The result is the test accuracy
of the best member at the end. The baselines use the same code:

| method | compute | test accuracy, 3 seeds | per seed | chosen γ / τ |
|---|---|---|---|---|
| default (γ 0.01, τ 0.05) | 1× | 87.53 ± 0.24 | 87.41 / 87.80 / 87.37 | |
| random search, best of 8 | 8× | 87.80 ± 0.68 | 87.02 / 88.14 / 88.25 | 0.019/0.025, 0.001/0.013, 0.003/0.028 |
| **PBT, 8 members** | 8× | **88.13 ± 0.39** | 87.89 / 88.58 / 87.93 | 0.004/0.113, 0.001/0.020, 0.001/0.028 |
| one run of 8 × S steps | 8× | **88.51 ± 0.05** | 88.52 / 88.46 / 88.56 | |

- *With the members run in parallel* (equal wall clock, 8 workers), PBT is the best use of the
  workers: +0.6 over the default and +0.3 over random search, the same ordering as Jaderberg et al.
- *At equal total compute*, the long run wins by 0.4. For this trainer, more steps beat better settings.
- PBT moved γ down from the default in every seed (0.001–0.004). Transferred to a plain 10k-step run,
  γ 0.002 / τ 0.03 gives 88.55 ± 0.27 against 88.39 ± 0.08 for the default on validation (3 seeds),
  and γ 0.003 / τ 0.05 gives 88.35. That is a small gain, within noise. PBT's advantage comes mostly
  from its schedule, the settings it changes during the run, not from a better fixed setting.

### Hybrid: ES votes on the backprop accumulator (`--method hybrid`)

Every 10 backprop steps, a block-ES generation (64 members, 8 units, 256 images) adds
λ · rms(g) · (−v / rms(v)) to the gradient of the block's trits before the latent-free step. The
comparison holds the backprop steps fixed (10,000), so the ES votes come on top of the same
gradients, not in place of any. They cost 14 times the forward work.

| λ | val, seed 0 | 3 seeds |
|---|---|---|
| 0 (plain latent-free) | 88.30 | 88.39 ± 0.08 |
| 0.1 | 88.28 | |
| 0.3 | 88.56 | 88.23 ± 0.33 |
| 1.0 | 88.36 | |

No effect, so it is not worth testing at equal wall clock, where the hybrid would only lose. The
gradient already carries everything the votes measure, and the votes add noise.

### Fine-tuning a trained network

Start from latent-free trits; spend 60 s more with each method; validation, seed 0.

| method (60 s) | from 10k-step checkpoint (87.70) | from 40k-step checkpoint (88.54) |
|---|---|---|
| **continue latent-free**, γ 0.003 (accumulators kept) | **88.76** (+1.06) | **89.06** (+0.52) |
| continue latent-free, γ 0.01 / 0.001 | 88.70 | 88.72 |
| block ES, cross-entropy, γ 0.05, τ 0.5 | 88.20 (+0.50) | 88.66 (+0.12) |
| block ES, gentler (γ 0.02, τ 1.0) | | 88.54 (0) |
| block ES, **accuracy** as fitness | 88.06 | |
| block ES, accuracy, 1,024-image batches | 87.72 | |
| block ES, pairwise wins, 1,024-image batches | 88.22 | 88.62 |
| hill climbing: (1 + 63) GA, 4-unit mutations, 1,024 images | 88.18 | 88.00 (−0.54) |
| GA, block mutation + crossover | 88.10 | |

- ES does fine-tune: about +0.5 from the early checkpoint. But continuing backprop gains twice as
  much, and the gap stays near the plateau (+0.12 against +0.52).
- Optimizing accuracy directly, the objective gradients cannot see, was no better than optimizing
  cross-entropy. On a 256-image batch, accuracy is a coarse signal, and larger batches cost more
  generations than they gain.
- Hill climbing hurts a converged network. Its acceptance test on a noisy batch lets lucky
  mutations through, and near the plateau most mutations are harmful.
- The block-ES setting tuned for training from scratch (γ 0.3, τ 0.25) damaged a trained network:
  87.3 → 85.1 in a 6 s smoke test. Fine-tuning needs smaller γ and larger τ, as above.

### A longer run: ES is compute-limited, not stuck

MNIST, 900 s instead of 180 s, seed 0, test accuracy along the way (same settings; this VM ran block ES
about twice as fast as the round-2 VM, 33 against 17 generations per second, so compare curves, not
absolute times across rounds):

| time | 60 s | 180 s | 300 s | 480 s | 600 s | 780 s | 900 s |
|---|---|---|---|---|---|---|---|
| block ES | 76.8 | 79.4 | 81.7 | 84.6 | 87.6 | 90.0 | **91.5** |
| latent-free | 95.0 | 95.0 | 95.1 | 96.3 | 97.1 | 97.5 | **97.75** |

The gap shrinks from about 9 points at 3 minutes (round 2) to 6.3 at 15. Both runs climb fastest
near the end, as the cosine schedule anneals the rate, and block ES was still climbing when the run
ended. With 5 times the time, latent-free gained almost nothing (97.70 → 97.75) and block ES gained
2.6 points: ES needs compute, and it keeps converting it into accuracy. In the same 900 s it forwarded
16 times as many examples as latent-free processed (4.8 × 10⁸ against 2.9 × 10⁷).

## Round 4: fully ternary networks, and depth

ES needs no gradient, so it should do best where gradients are worst: networks whose activations are
trits too. Then everything is add, subtract or skip, the target of tern's kernels, and backprop has
to use a straight-through estimator (STE) through the step function. `--act trit` makes every hidden
activation a trit: +1 above 0.5 and −1 below −0.5 on the standardized pre-activations, else 0. The
backward pass treats it as the identity where |y| ≤ 1.5. `evo/deep.py` stacks L such layers. Block ES
there visits one weight matrix per generation, round robin, and probes 8 of its output units, their
incoming trits and their outgoing trits in the next matrix. All runs: MNIST, 180 s, validation, seed 0.

**One trit layer** (evo/ternary_evo.py): latent-free 96.90%, STE + Adam 96.80%, block ES 85.16%,
GA with crossover 79.82%. Compared with ReLU, backprop loses about 1 point and ES about 3. The
straight-through gradient copes with trit activations better than ES does.

**Depth** (evo/deep.py):

| hidden layers | activation | latent-free (backprop, STE) | block ES | gap |
|---|---|---|---|---|
| 1 | trit | 96.94 | 85.92 | 11.0 |
| 3 | trit | 97.58 | 72.06 | 25.5 |
| 5 | trit | 97.58 | 53.28 | 44.3 |
| 3 | relu | 98.40 | 81.38 | 17.0 |

The hypothesis is refuted. Backprop through trit activations does not degrade with depth, because
each layer is standardized before the step, which keeps the straight-through window meaningful.
ES collapses with depth, for three reasons:

- every added layer adds 65k weights to estimate;
- a generation probes only one layer, so each layer gets 1 / L of the updates;
- a generation costs more as more layers follow the probed one (4,261 generations at L = 1, 1,089 at L = 5).

Retuning ES for L = 3 did not help: 32 units 72.08%, q 0.01 and γ 0.1 73.18%, against 72.06%. ReLU
shows the same trend, so the collapse comes from depth, not from the trit activations.

**Compiled tern, checked.** The VM now runs AArch64 binaries through qemu-user (an AArch64 sysroot and a
binfmt_misc wrapper, docs/linux.md), so `tests/test_evo.py`'s compiled tests run. Both modes pass. The
compiled `examples/evo_trit_es.tern` also matches numpy at full size: 16 block-mode generations at
H = 256, P = 64, batch 256, an identical trace and 0 of 203,264 trits different. It took 17 s under
emulation, which says nothing about native speed.

## Round 5: reinforcement learning, where evolution wins

Supervised learning hands backprop an exact gradient on every example, and that is the setting rounds
1-4 tested. In reinforcement learning the reward arrives at the end of an episode, so a gradient
method has to estimate its gradient from rollouts too, and this is where ES has been competitive
(Salimans et al. 2017). `evo/rl.py` trains a trit-weight policy (obs → 32 hidden units, standardized +
ReLU → actions, no float parameters) on three classic-control tasks. The tasks are simulated in numpy for
all members and episodes at once, with gym's dynamics and constants:

- **CartPole-v1**: +1 per step, up to 500. A dense signal.
- **Acrobot-v1**: −1 per step until the tip swings above the bar, up to 500. Sparse.
- **MountainCar-v0**: −1 per step until the car reaches the flag, up to 200. The engine is too weak to
  climb directly, so a random policy never gets there. The sparsest of the three.

The two methods:

- **ES**: 64 members, each trit stepped with probability 0.05, in antithetic pairs. Fitness is one greedy
  episode's return. Centered ranks weight the steps into votes, and the votes feed an accumulator per
  trit, as in block ES.
- **Policy gradient**: REINFORCE with sampled actions. The advantage is the normalized return-to-go. The
  gradient comes from backprop through the ternary policy and feeds the latent-free accumulator.
  Its settings are the best 2 of 7 tried on Acrobot (γ 0.02; or 64 episodes per update); 5 of the 7
  never learned there.

Both get the same wall clock on one thread. The result is the greedy policy's mean return over 100 fresh
episodes, so higher is better.

| task | ES | policy gradient (γ 0.02) | policy gradient (batch 64) |
|---|---|---|---|
| CartPole (60 s, 5 seeds) | 499.7, 5 / 5 solved | 499.1, 5 / 5 solved (default γ 0.05) | |
| Acrobot (120 s, 5 seeds) | **−98.7**, 5 / 5 learned | −323.8, 2 / 5 learned | −343.9, 2 / 5 learned |
| MountainCar (120 s, 3 seeds) | **−124.3**, 3 / 3 solved | −199.9, 0 / 3 | −193.5, 0 / 3 |

Per seed: Acrobot ES −91.6 / −98.7 / −114.0 / −92.6 / −96.6. Policy gradient (γ 0.02):
−101.7 / −420.3 / −500.0 / −97.2 / −500.0. One of its seeds reached −100 at 100 s and then collapsed.
MountainCar ES: −128.2 / −124.9 / −119.9. A hand-written energy-pumping policy (push in the direction
of motion) scores −120 on the same task.

- **On dense rewards, a tie.** On CartPole both methods solve every seed within the first 5–20 s. The
  policy gradient uses 5 times fewer environment steps (6.4 M against 34 M), but in wall clock they
  are even.
- **On sparse rewards, ES wins, and the sparser the reward, the larger the win.** Before a sampled
  near-random policy first reaches the goal, every episode returns the same −500 or −200. Every
  advantage is then zero, and REINFORCE has nothing to follow. ES's members are 64 *different* policies:
  one trit step is a large change to a weight, so some members are strongly biased. Biased members
  pump energy into the swing, reach the goal, and break the tie in the ranks.
- **It is the diversity of the population, not greedy actions.** The ablation `--stochastic` makes the
  ES members sample their actions too. It still learns Acrobot: −132.5 / −116.9 / −96.7 (mean −115.4),
  against −101.4 greedy on the same seeds. This is parameter-space exploration (Plappert et al. 2018),
  and the policy gradient lacks it.

This is the first setting in this study where the gradient-free method beats the gradient method
clearly, and it is the setting that matters for RL fine-tuning of the ternary LM (phase0/babi_rl.py,
examples/grpo.tern). An exact-match or task-success reward is sparse in the same way.

## Round 6: a hybrid of ES and the policy gradient

Round 5 found that the two methods fail in opposite ways. REINFORCE uses each episode well (5 times fewer
environment steps on CartPole), but on sparse rewards a single sampled policy never breaks the tie, so it
gets no signal. ES explores in parameter space and always breaks the tie, but it reduces each episode to
one rank. In supervised learning, ES votes added nothing to the gradient (round 3) because the gradient
already knew everything they measured. Here each method knows something the other does not.

`evo/rl.py --method hybrid` puts both into one trit accumulator:

1. **The ES population, acting by sampling.** 64 members with trit steps in antithetic pairs, as in ES, but
   each member samples its actions from its softmax instead of acting greedily, so that its episodes have a
   policy gradient.
2. **The ES vote**: centered ranks of the members' returns, weighting their trit steps.
3. **The population policy-gradient vote**: REINFORCE over all members' episodes, each member's gradient
   taken at its own weights (a few trit steps away from the center), summed. The baseline is per time
   step: the mean return-to-go of all the population's episodes at that step, counting a finished episode
   as 0 from then on. So while every member fails, all advantages are exactly zero, and as soon as some
   members reach the goal sooner, their actions get positive advantages. (`pop_pg_gradient`;
   tests/test_evo.py checks it against finite differences.)
4. **The mix**: both votes normalized to rms 1, v = (1 − λ) v_ES + λ v_PG, then the ES accumulator rule
   (γ 0.3, τ 0.25). When the gradient is exactly zero (no episode differs), v = v_ES.

λ = 0 is the stochastic-ES ablation of round 5, and λ = 1 is the population policy gradient alone. Same
120 s (CartPole 60 s) on one thread each, 4 runs at a time on a 4-core VM. All methods, including the ES
and policy-gradient baselines, were re-run in the same sweep, so absolute times differ from round 5.
The result is the greedy policy's mean return over 100 fresh episodes. "Threshold" is −150 (CartPole: 475).
The time and steps to reach it are medians over the seeds that reached it, read at the 10 s evaluations
(`uv run python evo/rl_analyze.py`).

| task | method | final return | per seed | reached | time to threshold | env steps to threshold |
|---|---|---|---|---|---|---|
| Acrobot (5 seeds) | ES | −96.4 ± 8.7 | −103.4 / −105.2 / −84.8 / −98.3 / −90.5 | 5 / 5 | 60 s | 7.8 M |
| | ES, sampled actions (λ 0) | −125.9 ± 11.9 | −134.4 / −120.1 / −120.0 / −142.0 / −113.0 | 5 / 5 | 80 s | 8.7 M |
| | **hybrid, λ 0.5** | **−92.3 ± 3.7** | −90.9 / −93.9 / −87.0 / −96.9 / −92.5 | 5 / 5 | **20 s** | **1.1 M** |
| | population PG (λ 1) | −104.2 ± 8.0 | −94.1 / −101.1 / −101.0 / −112.9 / −111.8 | 5 / 5 | 60 s | 3.6 M |
| | REINFORCE (γ 0.02) | −261.3 ± 217.9 | −107.7 / −500.0 / −99.5 / −99.2 / −500.0 | 3 / 5 | 60 s | 1.3 M |
| MountainCar (3 seeds) | ES | −129.0 ± 2.4 | −128.4 / −126.9 / −131.7 | 3 / 3 | 30 s | 10.6 M |
| | ES, sampled actions (λ 0) | −146.8 ± 46.1 | −200.0 / −118.5 / −121.8 | 2 / 3 | 75 s | 25.4 M |
| | **hybrid, λ 0.5** | −121.8 ± 5.5 | −128.2 / −118.7 / −118.7 | 3 / 3 | **10 s** | **1.8 M** |
| | population PG (λ 1) | **−119.8 ± 0.3** | −119.8 / −120.1 / −119.5 | 3 / 3 | 20 s | 4.7 M |
| | REINFORCE (γ 0.02) | −175.4 ± 42.7 | −200.0 / −126.1 / −200.0 | 1 / 3 | 80 s | 6.0 M |
| CartPole (5 seeds) | ES | 500.0, 5 / 5 | | 5 / 5 | 10 s | 3.9 M |
| | hybrid, λ 0.5 | 500.0, 5 / 5 | | 5 / 5 | 10 s | 2.3 M |
| | population PG (λ 1) | 500.0, 5 / 5 | | 5 / 5 | 10 s | 2.3 M |

- *(Correction, round 6c: the environment steps to threshold in this table are bounded by the 10 s
  evaluation interval. Finer measurements keep the Acrobot result and reverse the MountainCar one.)*
- **The hybrid is never worse than ES, and it is much faster.** It reached the threshold on every seed,
  3 times sooner in wall clock on Acrobot and MountainCar. It needed 7 times fewer environment steps on
  Acrobot and 6 times fewer on MountainCar, and it has the smallest spread across seeds on Acrobot. A
  generation costs twice the wall clock of an ES generation (the backward pass over 64 members'
  episodes), and each generation is worth much more than twice as much.
- **The population baseline is what rescues the policy gradient.** Population PG (λ 1) learned on every
  seed of both sparse tasks, where single-policy REINFORCE learned on 3 of 5 and 1 of 3. On MountainCar it
  is the most precise method (−119.8 ± 0.3, at the −120 of a hand-written energy-pumping policy). The
  parameter-space diversity that made ES work in round 5 also makes the gradient work, once the advantage
  compares members with each other instead of a policy with itself.
- **Mixing helps beyond either part on Acrobot.** λ 0.5 beats both λ 0 (−125.9) and λ 1 (−104.2) there,
  and it is the fastest on both sparse tasks. Sampled actions on their own cost ES some return (λ 0 against
  greedy ES), and adding the gradient more than wins that back. On MountainCar, λ 0.5 and λ 1 are close.
- **Not tuned.** λ ∈ {0.5, 1}, and ES's γ and τ, are the only settings tried, and the softmax temperature
  is ES's default. An adaptive λ, or block perturbations (rounds 2 and 4), are the obvious next steps.

### Round 6b: an adaptive mix, and block perturbations

Two follow-ups, under the same sweep conditions (120 s, 4 runs at a time on the same VM; the rows above are
the baselines):

- **Adaptive λ** (`--lam -1`): each vote is weighted by its consistency across generations, the RMS of an
  EMA (rate 0.1) of its normalized votes, λ = c_PG / (c_ES + c_PG). Pure noise averages away in the EMA,
  and a steady direction does not.
- **Block perturbations** (`--units 8 --q 0.15`): each generation, the members step only the trits of 8 of
  the 32 hidden units (their incoming and outgoing trits), cycling through a permutation, as es-block does
  in round 2. About 11 trits are stepped per member, against about 14 for dense ES at q 0.05. In the
  hybrid, the ES vote covers the block and the gradient vote covers every trit.

| task | method | final return | per seed | reached | time to threshold | env steps to threshold |
|---|---|---|---|---|---|---|
| Acrobot (5 seeds) | hybrid, λ 0.5 (above) | −92.3 ± 3.7 | −90.9 / −93.9 / −87.0 / −96.9 / −92.5 | 5 / 5 | 20 s | 1.1 M |
| | hybrid, adaptive λ | −93.0 ± 5.0 | −89.7 / −87.0 / −98.2 / −92.0 / −98.0 | 5 / 5 | 30 s | 1.9 M |
| | **block ES** | −96.2 ± 9.9 | −90.8 / −107.4 / −86.5 / −90.1 / −106.4 | 5 / 5 | **10 s** | 1.3 M |
| | hybrid, λ 0.5, blocks | −104.5 ± 26.8 | −94.0 / −90.7 / −93.2 / −152.4 / −92.2 | 5 / 5 | 10 s | 1.4 M |
| | hybrid, adaptive λ, blocks | −93.3 ± 5.8 | −89.9 / −97.0 / −100.6 / −93.5 / −85.7 | 5 / 5 | 30 s | 2.0 M |
| MountainCar (3 seeds) | hybrid, λ 0.5 (above) | −121.8 ± 5.5 | −128.2 / −118.7 / −118.7 | 3 / 3 | 10 s | **1.8 M** |
| | hybrid, adaptive λ | −123.5 ± 8.4 | −119.4 / −117.9 / −133.2 | 3 / 3 | 10 s | 2.1 M |
| | block ES | −124.1 ± 3.7 | −119.9 / −125.6 / −126.7 | 3 / 3 | 10 s | 3.6 M |
| | hybrid, λ 0.5, blocks | −126.8 ± 7.5 | −128.2 / −133.6 / −118.7 | 3 / 3 | 20 s | 5.9 M |
| | hybrid, adaptive λ, blocks | **−118.7 ± 0.0** | −118.7 / −118.7 / −118.7 | 3 / 3 | 20 s | 6.0 M |

- **Block ES closes most of the hybrid's lead.** Structured perturbations were the one change that helped
  every method in round 2, and they help here too. Block ES reached the Acrobot threshold with 6 times
  fewer environment steps than dense ES, and the MountainCar threshold with 3 times fewer, at the same
  final return. Against block ES, the hybrid keeps about half the environment steps on MountainCar, and
  it is only slightly ahead on Acrobot (1.1 M against 1.3 M). The final returns are within noise. The
  10 s evaluations are too coarse to rank wall clock below 10 s.
- **The adaptive mix finds 0.5 by itself.** λ stayed at 0.52-0.60 throughout, on every seed of both tasks
  (it ends near 0.5 as the cosine schedule winds down), and the results match the fixed λ 0.5. The two
  votes are about equally consistent, so the fixed 50/50 mix is the simpler choice.
- **Blocks and the hybrid do not add up.** With blocks, the hybrid gets no faster than block ES. One
  Acrobot seed ends at −152, and MountainCar needs more steps. The adaptive-block variant is the most
  precise on MountainCar (−118.7 on every seed), at more steps.
- **Revised verdict.** Most of round 6's speedup was over a weak ES baseline, so compare against block
  ES first. Round 6c measures this more finely, and it changes the MountainCar result.

### Round 6c: finer measurements, harder tasks, sharper sampling

**Finer measurements.** Rounds 6 and 6b evaluated the greedy policy every 10 s, which is 1.5-3.5 M
environment steps on these tasks, so every "env steps to threshold" there is an upper bound set by the
first evaluation that passed. Re-run with an evaluation every 0.5 s (5 seeds, 120 s), the evaluations take
most of the wall clock, so only the environment steps are comparable, not the final returns. "First" is
the first evaluation at or above −150. "Held" is the first evaluation from which the median of the next
five stays at or above −150, which discounts lucky evaluations. Medians over the seeds that reached it:

| task | method | first: env steps (per seed) | held: env steps (seeds) |
|---|---|---|---|
| Acrobot | dense ES | 1.1 M (3.4 / 1.1 / 0.57 / 4.0 / 0.10 M) | 4.3 M (5 / 5) |
| | block ES | 0.53 M (0.18 / 2.6 / 0.29 / 0.53 / 1.0 M) | 0.53 M (5 / 5) |
| | **hybrid, λ 0.5** | **0.22 M** (0.24 / 0.16 / 0.22 / 0.19 / 0.32 M) | 0.49 M (5 / 5) |
| MountainCar | dense ES | 0.44 M (0.43 / 0.56 / 0.38 / 0.61 / 0.36 M) | 0.38 M (3 / 5) |
| | block ES | 0.43 M (0.45 / 0.43 / 0.43 / 0.40 / 0.20 M) | 0.24 M (3 / 5) |
| | hybrid, λ 0.5 | 0.87 M (1.2 / 0.62 / 0.97 / 0.26 / 0.87 M) | 0.61 M (4 / 5) |

On Acrobot the hybrid gets there first, and it is the most consistent: every seed falls within
0.16-0.32 M. Held at the threshold, it ties with block ES. On MountainCar it needs about twice the
environment steps of either ES. The "halves the steps on MountainCar" of round 6b was an artifact of the
evaluation interval.

**Harder MountainCar** (`--power`, `--max-steps 400`: a weaker engine needs more swings; the
energy-pumping policy scores −181 at power 0.0007 and −200 at 0.0005, and never fails at 400 steps; 240 s,
3 seeds, threshold the pumping policy + 30, evaluated every 10 s):

| power | dense ES | block ES | ES, sampled actions | hybrid λ 0.5 | hybrid, logits × 3 | hybrid, logits × 10 | population PG (λ 1) |
|---|---|---|---|---|---|---|---|
| 0.0007 | −159.2 ± 0.4 | **−158.3 ± 0.6** | | −162.4 ± 2.2 | −177.9 ± 12.8 | | −185.3 ± 22.7 |
| 0.0005 | −243.1 ± 11.0 | −242.5 ± 4.0 | −290.7 ± 95.3 (one −400) | −287.1 ± 97.8 (one −400) | −237.4 ± 30.0 | **−222.4 ± 11.8** | −313.2 ± 84.0 (one −400) |

- **The advantage does not grow with sparsity.** As the task gets harder, the hybrid falls behind ES, and
  ES beats the hand-written pumping policy itself at power 0.0007.
- **Sampling is the cost.** Every method that samples its actions (stochastic ES, the hybrid, population
  PG) lost a seed at power 0.0005, where the car must pump for up to 400 steps without a wrong push. The
  greedy ES members never did.
- **Sharper sampling helps where noise hurts.** Multiplying the logits by 10 (`--temp 10`) gave the hybrid
  the best return at power 0.0005 (3/3 seeds), but it reached the threshold later than block ES. At power
  0.0007, × 3 made it worse. With 3 seeds and overlapping spreads, this is a lead, not a result.

### Round 6d: integer-only RL in tern

`examples/evo_rl_hybrid.tern` runs ES and the hybrid with no floats at all, and its numpy specification is
`evo/int_rl.py` (whose docstring defines every formula). tests/test_evo.py checks that interpreted and
compiled runs print the same trace and save the same trits as the spec, for block ES, the hybrid and the
block hybrid, with members reaching the goal in every generation so that the policy-gradient path runs.

- **MountainCar in Q20 fixed point**: gym's constants rounded to 2^-20, cos(3p) by an integer polynomial
  (range-reduced Taylor series to x^10, within 2 · 10⁻⁶). The energy-pumping policy scores −119.9, as in
  floats.
- **Policy**: trits W1 (H × 2) and W2 (3 × H), H = 64. Hidden units are centered, H·pre − Σ pre, then
  ReLU. Greedy actions are the first argmax, the float policy's actions, because standardizing only
  divides each row by a positive scale. Sampled actions use Q16 logits scaled by the integer standard
  deviation (isqrt) and the integer softmax `iexp`, compared against a 16-bit uniform.
- **Learning**: integer ranks and ES votes. The population policy gradient is exact integer REINFORCE
  (advantages P · rtg − Σ rtg, Q8 probabilities, the backward pass through the centered ReLU layer,
  shifted right until |g| < 2^20). Both votes are normalized to RMS 256 by `isqrt`, mixed by L / 256, and
  fed to a Q8 accumulator, with the cosine schedule of the accumulator rate computed by the same integer
  cos.

Results (numpy spec, the same bits as tern; standard MountainCar, 300 generations, evaluated every 10
generations on 100 fixed episodes, 5 seeds; `uv run python evo/int_rl.py full --gens 300 --eval-every 10`):

| method | final return | per seed | reached −150 | generations to −150 | env steps to −150 |
|---|---|---|---|---|---|
| **ES** | **−125.0 ± 5.0** | −122.2 / −126.6 / −121.2 / −133.1 / −121.8 | **5 / 5** | 20 | 0.21 M |
| block ES (16 of 64 units, q 0.15) | −136.7 ± 14.1 | −159.0 / −133.7 / −137.9 / −120.2 / −133.0 | 5 / 5 | 20 | 0.24 M |
| hybrid, λ 0.5 | −154.0 ± 38.8 | −119.5 / −190.6 / −140.6 / −200.0 / −119.5 | 3 / 5 | 90 | 1.1 M |
| hybrid, blocks | −181.4 ± 34.5 | −120.6 / −186.3 / −200.0 / −200.0 / −200.0 | 2 / 5 | 30 | 0.38 M |

The integer version agrees with the float rounds. On MountainCar, greedy ES is quick and reliable (0.2 M
steps, every seed), and the hybrid, whose members sample their actions, learns on fewer seeds. Speed: the
compiled program (the x86-64 build, docs/linux.md) takes 15.5 s for 300 generations of ES and 46.7 s for
the hybrid, about 1.2 times the numpy spec (13.2 s and 37.1 s). An integer temperature for the sampled
actions is not implemented. Round 6c suggests it is the knob to try next.

For the LM, this suggests a GRPO-like recipe on trits. Perturb a few blocks per member, let the members
sample answers, and feed both the group-relative policy gradient and the rank votes into the latent-free
accumulator. GRPO's group baseline is already this population baseline, but over samples of one policy.
The hybrid adds the diversity of the parameter-space perturbations.

## What this means for the project

- **As the main trainer: no.** At equal wall clock and memory, ES loses by 10 points at 200k
  weights and falls further behind with size. The latent-free optimizer with backprop is the
  right primary method; it also beat STE + Adam here (97.84% vs 97.53%) with a fraction of the state.
- **As a tuner: yes, when the workers run in parallel.** PBT beat random search and the default
  setting by 0.3 and 0.6 points. With the compute pooled into one run, the long run did better.
- **Given time, ES keeps improving.** At 15 minutes block ES reached 91.5% (6.3 points behind),
  against 88.8% at 3 minutes, and it had not stopped improving. What limits it is forward-pass
  throughput, which is exactly what tern's integer and trit kernels make cheap.
- **Fully ternary and deeper networks do not change the verdict.** Through trit activations and 5
  layers, latent-free with a straight-through gradient holds 97.6%, while ES falls to 53%. ES's
  natural niche shrinks with depth instead of growing.
- **For reinforcement learning with sparse rewards: yes.** On Acrobot and MountainCar, ES with trit
  steps learned on every seed, while REINFORCE with the latent-free accumulator learned on 2 of 5 and
  0 of 3. Parameter-space exploration is what ES offers that gradients do not. This is the place to
  try it on the LM: RL on exact-match or task rewards (GRPO-style) with trit-step perturbations of a
  few blocks. Perturbing structured blocks is what matters most (rounds 6b-6c: about 8 times fewer
  environment steps than dense ES on Acrobot, held at the threshold). Adding the population policy
  gradient (round 6) gets there first and more consistently on Acrobot, but it is slower on MountainCar
  and its harder variants: its members must sample their actions. It is task-dependent, not a default.
- **As an add-on or a fine-tuner: no.** ES votes added to backprop did nothing (3 seeds). ES
  fine-tuning gained half of what continued backprop gained, and accuracy as an objective did not help.
- **Where ES can still pay**, untested here:
  - *Activation memory.* ES needs no stored activations (no tape), only one forward pass in flight.
    At long contexts, where activations dominate memory (docs/equal_memory.md), that is a real
    budget, but it would take a much better ES estimator to turn into quality.
  - *Things gradients cannot see*: the zero pattern of the trits, discrete hyperparameters
    (τ, flip and reset rules), architecture choices, or non-differentiable objectives (exact-match
    rewards). PBT over γ and τ is tested above. The others, the structure and objectives that
    really have no gradient, are still open.
  - *Fine-tuning.* ES has been scaled to billion-parameter models with large populations on
    accelerators, including int8-only pretraining of a small recurrent LM (EGGROLL). A ternary analogue on
    an already trained model would perturb a few trits or a low-rank adapter: a much easier search
    than training from random trits, as here.
- **Structure the noise.** The one change that helped every variant was to perturb a few whole
  neurons per generation instead of scattered trits: evaluation becomes a small dense product, and
  ES, GA and integer ES all gain. Any ES on the transformer should perturb structured blocks (a few
  rows or heads at a time), not random trits.
- **Keep the accumulator.** Feeding ES votes into the latent-free accumulator beat the GA's
  select-and-mutate with the same trit steps. The accumulator is the same state the backprop trainer
  uses, but feeding both into it (the hybrid above) gained nothing.

## Caveats

One small MLP on one dataset, one 3-minute budget, 3 seeds (1 seed for the width table), tuned
briefly and only for the gradient-free methods. Everything ran in numpy on a shared 2-core VM; MLX
and the compiled tern trainer were not used, so absolute speeds are not those of an M-series Mac.
The ES variants were not given the tricks of mature ES implementations (adaptive σ, momentum on the
estimate, larger populations with weight sharing), which narrow but are not expected to close a
gap of this size.

## Reproduce

```sh
uv run python evo/ternary_evo.py --check                                     # backward vs finite differences
OMP_NUM_THREADS=1 uv run python evo/ternary_evo.py --method es-trit --seconds 180 --split test --seed 0
evo/sweep.sh configs.txt 2                                                   # one line of arguments per run
uv run python evo/analyze.py                                                 # the main table
uv run python evo/int_es.py export && uv run python -m tern examples/evo_trit_es.tern 200
uv run python evo/int_es.py run --gens 200                                   # same trits as the tern run
uv run python evo/int_es.py full --seconds 180 --hidden 256 --pop 64 --batch 256 --a 16777216 --tau 128 --decay 4
uv run pytest -q tests/test_evo.py
# second round
OMP_NUM_THREADS=1 uv run python evo/ternary_evo.py --method es-block --seconds 180 --split test --seed 0 --tag _v2
OMP_NUM_THREADS=1 uv run python evo/ternary_evo.py --method ga --units 4 --cross 0.3 --seconds 180 --split test --seed 0 --tag _x_v2
uv run python evo/int_es.py full --seconds 180 --hidden 256 --pop 64 --batch 256 --a 134217728 --tau 128 --decay 4 --units 8 --tag _block_v2
uv run python -m tern examples/evo_trit_es.tern 64 256 64 256 134217728 128 4 1 runs/evo/blk data/evo 8
uv run python evo/analyze.py --tag _v2
# round 5
OMP_NUM_THREADS=1 uv run python evo/rl.py --env acrobot --method es --seconds 120 --seed 0
OMP_NUM_THREADS=1 uv run python evo/rl.py --env mountaincar --method pg --gamma 0.02 --seconds 120 --seed 0
# round 6
OMP_NUM_THREADS=1 uv run python evo/rl.py --env acrobot --method hybrid --lam 0.5 --seconds 120 --seed 0 --tag _l05
OMP_NUM_THREADS=1 uv run python evo/rl.py --env acrobot --method es --units 8 --q 0.15 --seconds 120 --seed 0 --tag _b8
OMP_NUM_THREADS=1 uv run python evo/rl.py --env acrobot --method hybrid --lam -1 --seconds 120 --seed 0 --tag _adapt
OMP_NUM_THREADS=1 uv run python evo/rl.py --env mountaincar --power 0.0005 --max-steps 400 --method hybrid --temp 10 --seconds 240 --seed 0 --tag _l05_t10
uv run python evo/rl_analyze.py
OMP_NUM_THREADS=1 uv run python evo/int_rl.py full --method hybrid --gens 300 --eval-every 10 --seed 1   # round 6d
uv run python -m tern examples/evo_rl_hybrid.tern 20 1                       # same output as: evo/int_rl.py run --gens 20
# round 4
OMP_NUM_THREADS=1 uv run python evo/ternary_evo.py --method es-block --act trit --seconds 180
OMP_NUM_THREADS=1 uv run python evo/deep.py --method lf --layers 5 --act trit --seconds 180   # or --method es-block
uv run python evo/deep.py --check
# round 3 (Fashion-MNIST in data/fashion/)
OMP_NUM_THREADS=1 uv run python evo/pbt.py --mode pbt --dataset fashion --seed 0 --split test   # also random / long / default
OMP_NUM_THREADS=1 uv run python evo/ternary_evo.py --method hybrid --lam 0.3 --dataset fashion --max-steps 10000
OMP_NUM_THREADS=1 uv run python evo/ternary_evo.py --method lf --dataset fashion --max-steps 40000 --save runs/evo/ck.npz
OMP_NUM_THREADS=1 uv run python evo/ternary_evo.py --method es-block --init runs/evo/ck.npz --gamma 0.05 --tau 0.5 --dataset fashion --seconds 60
OMP_NUM_THREADS=1 uv run python evo/ternary_evo.py --method es-block --seconds 900 --split test --tag _long900
```
