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

**Readout credit (rounds 7-9): the first forward-only method that keeps up.** It needs no population
noise: each example's credit at each unit is measured exactly by moving that activation and evaluating the
loss forward, after Noise's "Boost". With one layer it matches or beats backprop, and stagewise it does not collapse
with depth (96.8% at 5 trit layers against 51% for block ES). It is still flat with depth, while float
backprop gains from it. All-trit and integer-only in tern, it beats integer straight-through backprop at
1 / 3 / 5 layers on MNIST: 95.8 / 96.1 / 95.7 against 92.8 / 95.2 / 95.1. That is still below float
backprop's 97.5%. Beyond MNIST that lead has not held up so far: see "What this means for the project" and
`docs/research_q2_readout_credit.md`.

**Sharded ES with independent losses (round 10, after SOMA, arXiv:2609.37899).** Split the hidden units into
8 experts that predict an averaged ensemble, perturb all of them in each forward pass, and rank each
expert's steps by its own loss: 92.01 ± 0.28% against block ES's 90.39 ± 0.20% (3 seeds, better on every
seed). The same net ranked by the summed loss gets 87.22%. Each expert's vote is 3-5 times better aligned with
its gradient than under the summed loss (N = 8-16). Integer-only, in tern (`examples/evo_trit_es.tern`,
bit-exact with `evo/int_es.py`), 16 experts reach 90.03 ± 0.48% against integer block ES's 79.65 ± 1.23%, and
84.30% with the summed loss.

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

## Round 7: readout credit, forward-only without population noise

The [Noise](https://github.com/qlabs-eng/noise) speedrun (pretraining a 38M GPT with no backward pass) took
a large step when its record stopped perturbing weights. Its "Boost" entry measures each token's credit
exactly at an activation instead: it moves the activation, evaluates the loss forward, and then takes one
local step from the measurement. A per-example loss depends only on that example's activations, so every
example is its own experiment. All of them move at once without interference, and one move per coordinate
recovers each example's credit in full. `examples/evo_boost.tern` applies this to the integer MLP of
`evo_trit_es.tern`. Its numpy reference is `evo/boost.py`, and the two are bit-identical.

- **Loss.** A per-example integer multiclass hinge, Σ_{c≠y} max(0, z_c − z_y + M) with M = rowsum(h) / 2⁴.
  The margin scales with the hidden activity, because the logits' scale grows with H.
- **Logit credit.** g_z[b, c] = L_b(z + e_c) − L_b(z − e_c): 20 forward loss evaluations per example.
- **Hidden credit.** g_p[b, j] = L_b(p + e_j) − L_b(p − e_j), where p = x W1 is the layer-1 output, so 2H
  moves per example. Each move is a forward pass of the moved stream. Moving p_j moves the centered
  pre-activation of unit j by ±(H − 1) and that of every other unit by ∓1. So a move's logits are a shared
  part, max(pre ∓ 1, 0) W2, plus its own unit's correction. All B·2H moves cost about one forward pass of
  layer 2 per unit.
- **Local step.** G2 = hᵀ g_z and G1 = xᵀ g_p. Moving trit W2[j, c] by one moves z_c by h_j, and moving
  W1[i, j] by one moves p_j by x_i, both exactly, because each product is linear in its weight (Boost's
  "writers" rule). G is shifted to fit int32 and goes to the integer latent-free trit update
  (`examples/trit_update.tern`), the update the integer backprop trainer uses.

On this network, the measured credit *is* the subgradient of the hinge loss, except where a ±1 move crosses
a kink. `tests/test_evo.py` checks that the logit credits are identical and that fewer than 1% of the
hidden credits differ (0.07% on MNIST). Measured this way, forward-only training reaches backprop's
accuracy:

MNIST, H = 256, 180 s on one thread, test set, 3 seeds. The three methods ran concurrently, one seed per
round, so machine load was the same for all of them:

| method | test accuracy | per seed | steps / generations | backward |
|---|---|---|---|---|
| integer backprop (same net, loss, update) | 95.14 ± 0.08 | 95.06 / 95.16 / 95.21 | 6,765 | yes |
| **integer readout credit** (`evo/boost.py`) | **94.84 ± 0.37** | 95.17 / 94.91 / 94.43 | 5,145 | **no** |
| integer block ES (round 2's setting, rerun here) | 80.35 ± 1.16 | 80.36 / 81.50 / 79.19 | 1,769 | no |

- **Readout credit is 14.5 points better than the best integer ES** at the same wall clock, and within 0.3
  of backprop. On this machine block ES reproduces round 2's result (80.35 against 79.35).
- **Cost.** A readout-credit step costs about 1.3 times a backprop step (5,145 against 6,765 steps). That
  is the price of measuring 2H + 20 moves per example in place of a transposed product. It takes no
  population: one batch, with no rank shaping, antithetic noise or variance to fight.
- **Settings** (60 s, validation, seed 0; batch 256): η 5,000 and γ 10 chosen, 96.1%. Alternatives:
  η 10,000 95.3–95.6, η 30,000 93.0, γ 1,000 93.4, margin 2⁻⁶ 90.6, margin 2⁻² 94.2, batch 64 92.1–93.3.
  The backprop baseline used the chosen setting untuned (95.6% at η 10,000).
- **In tern.** The compiled program (x86-64 here, `docs/linux.md`) runs 200 steps at full size (H = 256,
  batch 256, 10k images) in 4.7 s, about 23 ms per step. Its trits after 200 steps equal the numpy
  reference's: 0 of 203,264 differ. `tests/test_evo.py` checks the trace and trits, interpreted and compiled.

**What it does and does not show.** Round 1's ES gap came from estimating a 203k-dimensional direction
from 64 scalar fitness values. Readout credit gets B·(2H + 20) scalars per step, each attributable to one
example and one coordinate, which is why it closes the gap. With one hidden layer, though, this is
backprop's information computed by forward differences, so its matching backprop is expected, not a
discovery. Depth is where it would be tested: through L layers, an exact measurement at layer 1 has to run
every move through all the layers above it. Boost avoids that by training each block against a shared
readout head right after it (stagewise, no credit crossing a stage). Its second phase, "Cut", restricts
each move to its top-k units. That is the next experiment, against round 4's depth collapse of ES
(`evo/deep.py`: 53% at 5 trit layers).

## Round 8: stagewise readout credit at depth, through trit activations

Round 7 left depth as the open question, and round 4 is where ES fell apart: block ES drops from 85.9% at
one trit layer to 53.3% at five. `evo/deep.py --method boost` is the stagewise form of Boost, run on the
same all-trit networks as round 4 (784 → H → … → 10, trit activations, H = 256), with the same latent-free
optimizer and settings as `lf`:

- **Each layer has its own head.** Every hidden layer l learns to lower the loss of a readout head on its
  own output, TEMP·std(h_l R_l). R_l is a trit matrix trained alongside the layer and dropped after
  training. The last hidden layer's head is W_out itself. No credit crosses a layer.
- **Unit credit by forward moves.** Each example's credit at each unit is L(y + δe_j) − L(y − δe_j), where
  y is the standardized pre-activation and δ = 0.5. The loss is measured through the true trit activation
  and the head, so no straight-through estimate is involved. A move changes one unit's activation, so its
  head output is the clean one plus the change times R[j]. That makes the B·2H moves cheap.
- **Head credit.** It is measured by moving the head's raw outputs by ±1% of their scale.
- **Local step to the weights.** G_l = h_{l−1}ᵀ · std_backward(credit). This is the layer's own
  standardization's local Jacobian. It is analytic, not measured: the one place this method is not a pure
  forward measurement.

**The bug that mattered.** The first version held each row's mean and scale fixed in the local step
(credit / sd). Layer 1 kept learning, but layers 2 and 3 rose to about 93% and then collapsed. Their own
heads fell to 30–50% by 60 s at every δ and γ tried. The credit's components along the row's mean and along
y itself do nothing through a standardization, yet the RMS normalization of the update counts them, and
in the upper layers they drowned the useful part. Projecting them out made every setting stable:
94.6–96.0% at 60 s on validation for δ ∈ {0.25, 0.5, 1.0} and γ ∈ {0.003, 0.01}.

MNIST, 180 s on one thread, test set. Readout credit and backprop ran 3 seeds each; block ES ran 1 seed per
depth on the same machine, 4 runs at a time:

| hidden layers | **readout credit** (no backward) | latent-free backprop (STE) | block ES | steps (credit / backprop) |
|---|---|---|---|---|
| 1 | **96.70 ± 0.26** | 96.44 ± 0.16 | 84.00 | 6,335 / 30,828 |
| 3 | 96.74 ± 0.07 | **97.49 ± 0.02** | 67.66 | 2,286 / 17,047 |
| 5 | 96.21 ± 0.12 | **97.23 ± 0.08** | 51.08 | 1,431 / 12,252 |

- **ES's depth collapse is gone.** At five trit layers, readout credit beats block ES by 45 points
  (96.2% against 51.1%) with no backward pass.
- **At one layer it beats the straight-through gradient** (+0.26, every seed above backprop's mean). It
  measures what a trit step actually does to the loss, where the straight-through estimate pretends the
  step is the identity on |y| ≤ 1.5.
- **Depth buys it nothing.** Backprop gains a point from extra layers (96.4% → 97.5%). Readout credit stays
  flat (96.7%, 96.7%, 96.2%), and the per-layer heads in the diagnostic runs all ended level with layer 1's.
  Each layer only learns what a linear head can read from it, so later layers keep the earlier layers'
  accuracy without adding to it. That gap (0.75 points at 3 layers, 1.0 at 5) is the cost of greedy stages.
  Noise's record has the same shape: stagewise Boost trails backprop until its "Cut" phase adds credit
  through later blocks.
- **Cost.** A step costs 5–8 times a backprop step at this width (6,335 against 30,828 steps at one layer).
  The 2H moves per unit are cheap, but a head's 10 moves and the per-layer heads add up. It still matches
  or nearly matches backprop with that many fewer steps.

### Follow-ups: look-ahead credit, a faster step, equal steps, Fashion-MNIST

**Scoring moves further up makes it worse.** `--reach r` runs each layer's moves on through the next r
layers, exactly, with true trit activations, and scores them by the head there. `--reach -1` scores every
layer by the model's own output, which is exact end-to-end measured credit for the discrete network. Only
moves that change a trit are run. On validation at 3 trit layers, after an equal 1,500 steps (seed 0):

| credit | val |
|---|---|
| latent-free backprop (STE, end to end) | 97.32 |
| **own head (reach 0)** | **97.20** |
| one layer up (reach 1) | 95.50 |
| the model's output (reach −1) | 95.52 |

- The end-to-end credit is no sparser: about 65% of entries are nonzero either way. It is noisier. One
  trit flip changes the next layer's pre-activations by a row of ±1 weights, and the effect through further
  thresholds is jumpy.
- The straight-through gradient's smooth pretense works better end to end than the exact discrete
  differences do.
- A layer's own linear head is the setting where exact credit is both dense and smooth. That is why
  stagewise works here, and why look-ahead is not the way to give it depth.
- Step for step, stagewise credit is within 0.12 of backprop.

**A faster step.** Most of a step went to scoring moves: numpy reductions over 10 classes on (B, H, 10)
tensors. A moved row zr + d·R[j] has its mean and variance in closed form (from cov(zr, R[j]), one
product), and the class sums can go through BLAS. The scores are identical to 1e-14 and 2.3–2.6× faster.
180 s, test set, 3 seeds:

| hidden layers | **readout credit** | steps | latent-free backprop (STE) | steps |
|---|---|---|---|---|
| 1 | **97.03 ± 0.13** | 14,082 | 96.44 ± 0.16 | 30,828 |
| 3 | 97.07 ± 0.21 | 5,777 | **97.49 ± 0.02** | 17,047 |
| 5 | 96.78 ± 0.08 | 3,721 | **97.23 ± 0.08** | 12,252 |

**At equal steps** (backprop's step counts, seed 0, test): 97.19% at 3 layers against 97.51%, and 97.12%
at 5 layers against 97.14%. With the same number of updates, the gap is 0.3 points at 3 layers and none at
5. The remaining wall-clock gap is mostly the cost of a step.

**Fashion-MNIST** (180 s, test set, seed 0): same picture. At 1 layer, readout credit 86.94% against
86.32% for backprop. At 3 layers, 86.76% against 87.49%. It beats the straight-through gradient at one
layer, and backprop alone gains from depth.

**Verdict.** It passes the bar set for this round (within about a point of the straight-through gradient
at depth). With the faster step the gap is 0.4–0.5 at 180 s, 0.0–0.3 at equal steps, and 0.7 on
Fashion-MNIST. It is the first gradient-free method in this study that does not degrade with depth, and at
one layer it beats the straight-through gradient on both datasets: exact credit through a trit step is
better than a smooth surrogate for it. Two things are settled:

- **Depth.** It does not use depth. Greedy layers keep their first layer's accuracy, and the exact
  look-ahead that would let them build on each other is too noisy through trit thresholds. Using depth
  would need something between the two, for example a smooth surrogate only for the scoring of moves
  further up, which brings back what the straight-through estimator does.
- **Cost.** At equal updates it is about as good as backprop, so it is the cost per update that matters:
  B·(2H + 10) moves per layer, each a 10-class softmax. In tern, that is a forward kernel's work (no
  transposed product). Whether it is cheap enough there is untested.

## Round 9: all-trit, integer-only, in tern

Round 8 ran in float numpy. Here everything is ternary or integer, and the experiments run in tern:

- **What is ternary:** trit weights, trit activations and trit readout heads.
- **What is integer:** the hinge loss and the latent-free trit update.
- **What runs it:** compiled `examples/evo_boost_deep.tern`, on full MNIST, one thread (`TERN_THREADS=1`).

The numpy file `evo/boost_deep.py` is only the specification. The tern program matches it bit for bit,
interpreted and compiled (`tests/test_evo.py` at 1 and 3 layers and for the baseline). At full size, after
50 steps at 3 layers, H = 256, the trace is identical and 0 of 339,456 trits differ.

**Integer layers.** A layer's centered pre-activation c = H·p − rowsum(p) is exactly H(p − mean), and
S = rowsum(c²), so y² = H·c²/S. The trit activation and the ±½ standard-deviation moves then become integer
comparisons, equal to the float model's thresholds (tested):

| trit | condition |
|---|---|
| activation, act(y) | sign(c) where 4H·c² > S |
| moved up, act(y + ½) | +1 where c > 0; −1 where H·c² > S and c < 0 |
| moved down, act(y − ½) | +1 where H·c² > S and c > 0; −1 where c < 0 |

For |c| < 2²⁶, everything fits in int64.

**Integer loss and steps.**
- Loss: the hinge Σ_{c≠y} max(0, z_c − z_y + M), with M = (nonzero trits) / 4.
- Local step: through the centering, g_p = H·g − rowsum(g).
- Update: the integer trit update, η = 5,000, γ = 10, batch 128.

Settings were chosen from 60 s validation runs at 3 layers:
- The margin matters most: M = nnz/16 gives 90.0%, nnz/8 94.6%, nnz/4 94.8%, nnz/2 93.8%.
- Projecting the row's scale out of the local step as well, exact in wide integers, was worse (92.5% against
  94.6%), unlike in float.

**Baseline.** Integer straight-through backprop in the same program (`method bp`): the same network, loss
and update. It takes the hinge's subgradient at W_out's outputs, then goes back through each layer's
centering and transposed trits, with the window |y| ≤ 3/2 (4H·c² ≤ 9S). Each layer's error is shifted to
stay below 2²⁰.

Compiled tern, one thread, 180 s of training, test set (10,000), 3 seeds:

| trit layers | **readout credit** (no backward pass) | steps | straight-through backprop | steps |
|---|---|---|---|---|
| 1 | **93.47 ± 0.07** | 8,504 | 92.36 ± 0.26 | 10,295 |
| 3 | **93.92 ± 0.36** | 4,258 | 93.22 ± 0.43 | 3,836 |
| 5 | **93.24 ± 0.38** | 2,878 | 92.66 ± 0.27 | 2,590 |

- **In the all-integer setting, readout credit beats straight-through backprop at every depth**, by 1.1,
  0.7 and 0.6 points. The numpy runs of the same programs agree within 0.1: 93.48 / 93.97 / 93.29 against
  92.30 / 93.36 / 92.63.
- **In tern, a readout-credit step is cheaper than a backprop step** at depth (4,258 against 3,836 steps at
  3 layers). Backprop needs a transposed product per layer. Readout credit needs only forward products and
  B·H·10-sized elementwise work.
- **Trit activations favour exact credit.** In float with smooth standardization, straight-through backprop
  won at depth (round 8). With integer centering and an integer loss, its surrogate gradient loses to exact
  measured credit at every depth.
- **Depth still adds little** (93.5 → 93.9 → 93.2), but it adds little to the backprop baseline too here.
- **Absolute accuracy is about 3 points below the float runs.** The candidate causes are the hinge loss,
  the fixed update rate and the integer optimizer. The next section tests each, for both methods.

### Closing the gap to float: a rate schedule, a squared hinge, and the integer optimizer

Two options were added to the spec and the tern program, bit-identical (`tests/test_evo.py`, L3-wd-sq and
L3-bp-wd-sq):

- **`wd`: a rate warmdown.** The trit update's η decays linearly over the last wd percent of training,
  down to η/10, in Q16 integers. It follows the step fraction, or elapsed time in timed runs.
- **`sq`: the squared hinge,** Σ max(0, z_c − z_y + M)². Each violation is weighted by its size.

**Diagnostic first.** Swapping the float latent-free optimizer (`evo/ternary_evo.py` LF) into the same
integer all-trit network, in numpy, gives 95.9–96.3% at 3 layers in 60 s (validation), the float version's
level. So the integer layers, trit heads and hinge loss cost nothing. The gap is the optimizer:

- **Per step:** at an equal 1,290 steps (validation, 3 layers), the integer trit update gives 95.3% against
  95.7–96.0% for the float optimizer. The 2-trit accumulator (levels −4…4, stochastic rounding) costs about
  half a point.
- **Not the settings:** sweeping η and γ along the float settings' equivalents (η 8,000–50,000, γ 100–655)
  changed nothing: 95.0–95.5% at 60 s.

Compiled tern, one thread, 180 s, test set, 3 seeds, wd = 30:

| trit layers | loss | **readout credit** | straight-through backprop | (round 9, no schedule) |
|---|---|---|---|---|
| 1 | hinge | 93.76 ± 0.20 | 92.91 ± 0.20 | 93.47 / 92.36 |
| 1 | squared hinge | **94.29 ± 0.10** | 92.70 ± 0.15 | |
| 3 | hinge | **94.69 ± 0.09** | 94.40 ± 0.05 | 93.92 / 93.22 |
| 3 | squared hinge | 94.42 ± 0.19 | 94.31 ± 0.03 | |
| 5 | hinge | **94.14 ± 0.21** | 94.07 ± 0.12 | 93.24 / 92.66 |
| 5 | squared hinge | 93.80 ± 0.24 | 93.91 ± 0.10 | |

- **The schedule helps both methods:** +0.3 to +0.9 for readout credit, +0.6 to +1.4 for backprop.
- **Backprop gains more,** so the gap narrows. Readout credit's best still beats backprop's best by 1.4
  points at 1 layer and 0.3 at 3 layers. At 5 layers they tie (94.14 against 94.07).
- **The squared hinge helps only readout credit at one layer** (+0.5). Elsewhere it is neutral or worse.
- **Depth helps a little now:** readout credit goes 94.3 → 94.7 → 94.1, backprop 92.9 → 94.4 → 94.1.
- **About 2.4 points remain to the float runs** (97.07% at 3 layers). Part of that is the integer
  optimizer's half point per step. The rest comes from the float runs getting more steps (5,777 against
  3,623 at 3 layers) and from the cosine schedule and float accumulator together. The integer trit update
  is shared with the integer LLM trainer, so improving it would help both.

### A finer accumulator in the same byte, and retuning

**The 2-trit accumulator was the cost.** A scratch simulation kept the trit update's rule and normalizer but
changed how the accumulator is stored. At 3 layers, an equal 1,290 steps, validation, seed 0:

| accumulator | rounding | val |
|---|---|---|
| whole levels −4…4 (the 2-trit format, today's) | stochastic | 95.5 |
| 2 fractional bits | stochastic | 95.8 |
| **5 fractional bits, int8 (−128…127, about ±4 levels)** | stochastic | **95.9** |
| 8 / 12 / 16 fractional bits | floor | 96.0 / 95.9 / 96.1 |
| 3–5 fractional bits | floor | 9.8–89 (collapse: small increments round away) |

**`acc 5`.** The tern update already spends one byte per weight on its levels, so five fractional bits
cost no memory. `acc 5` in the spec (`apply_update_q5`) and in the tern program (`update_q5`) keeps the
accumulator at 1/32 of a level, with stochastic rounding from 11 bits of rand32.

- It keeps the shared update's rule and normalizer, read through `U.params` and `U.ema`.
- It runs as one fused pass, as `trit_update.tern`'s step does, so it is as fast as the shared update.
- It is bit-identical between spec and tern (tests L3-q5 and L3-bp-q5, interpreted and compiled).
- The shared `examples/trit_update.tern` is unchanged. The integer LLM trainer uses it, so adopting the
  finer accumulator there is a separate decision.

**Retuned for the finer accumulator** (tern, 60 s, 3 layers, validation split `data/evo_val`):

| setting | val |
|---|---|
| batch 128, M = nnz/4, η 5,000 (round 9's) | 95.68 |
| batch 64 / 256 | 95.84 / 95.26 |
| M = nnz/8 / nnz/2 | 96.02 / 93.68 |
| η 10,000 / 2,500 / 20,000 (with nnz/8) | 96.48 / 94.92 / 96.08 |
| squared hinge | 95.42 |

**Chosen:** batch 128, M = nnz/8, η = 10,000. It is also backprop's best setting: 96.00%, against 95.60–95.86%
for its other combinations.

Compiled tern, one thread, 180 s, test set, 3 seeds, wd = 30, `acc 5`, the chosen setting:

| trit layers | **readout credit** (no backward) | steps | straight-through backprop | steps |
|---|---|---|---|---|
| 1 | **95.76 ± 0.11** | 7,166 | 92.78 ± 0.17 | 10,337 |
| 3 | **96.13 ± 0.11** | 3,279 | 95.17 ± 0.29 | 3,875 |
| 5 | **95.72 ± 0.10** | 2,193 | 95.10 ± 0.13 | 2,630 |

- **Readout credit leads at every depth:** by 3.0, 1.0 and 0.6 points.
- **Its gains this round:** +2.0, +1.4 and +1.6 over round 9's scheduled runs (94.29 / 94.69 / 94.14),
  with no backward pass, all trits and all integers.
- **The gap to the float version is now 0.9 points at 3 layers** (96.13 against 97.07).
- **Backprop gains less from the finer accumulator:** at 1 layer it is unchanged (92.8). Its
  straight-through gradient is the limit there.

**A fair baseline: the lead was the baseline's missing scale term.** Integer straight-through backprop lost
3.7 points going from float to integer at one layer (96.44 → 92.78), readout credit 0.9 (96.70 → 95.76). The
integer backward stepped through each layer's centering only: H g − rowsum(g). Float `std_backward` also
removes the component along the standardized activation, y · mean(dy · y). In integers that is
⌊H c · rowsum(g c) / S⌋, exact in int128 (`bpv 1` in `examples/evo_boost_deep.tern` and `evo/boost_deep.py`,
bit-exact, tested). The per-example 1 / sd (`bpv 2`) adds nothing reliable. Validation, 60 s: 93.84 → 96.40 at
one layer, 96.06 → 96.74 at three, for 4% fewer steps.

Compiled tern, one thread, 180 s, test set, 3 seeds, round 9's final setting for every arm:

| trit layers | readout credit | straight-through backprop (round 9) | **backprop + scale term** | float backprop (round 8) |
|---|---|---|---|---|
| 1 | 95.70 ± 0.09 | 92.83 ± 0.05 | **96.16 ± 0.05** | 96.44 |
| 3 | 96.32 ± 0.03 | 95.28 ± 0.36 | **97.01 ± 0.12** | 97.49 |
| 5 | 95.96 ± 0.26 | 95.17 ± 0.09 | **96.51 ± 0.07** | 97.23 |

- **Integer backprop now beats readout credit at every depth, on every seed:** by 0.5, 0.7 and 0.6 points.
  Readout credit's lead in the table above came from the baseline's missing term, not from exact credit.
- **Integer backprop is now within 0.3-0.7 points of float backprop** and gains from depth (96.2 → 97.0),
  where readout credit stays flat.
- The other two columns reproduce the table above within noise. The LLM trainer is not affected: its RMSNorm
  backward (`tern/intref_bwd.py`, `inorm_bwd`) already has the x̂ · mean(x̂ · g dy) term and the 1 / rms.


## Round 10: sharded ES with independent losses (SOMA)

SOMA (Chaubard, Kochenderfer and Ré 2026, arXiv:2609.37899) pretrains byte-level LSTM experts with SPSA, each
on its own loss, and averages their predictions only at inference. Its argument: on a separable objective
with N equal blocks, ranking each block's perturbations by its own loss instead of the shared one cuts the
estimate's relative variance to about 1/N, because the other blocks' perturbation noise is gone. Block ES
already gets the small-block half of that (one block per generation); the missing half is evaluating N
blocks from the same forward passes, each scored on its own loss.

**`--method es-shard`** (`evo/ternary_evo.py`). The 256 hidden units form N experts of 256 / N units. Expert
e is the monolith model on its slice (its own standardizations and its own 10 outputs; the same 203,264
trits in all), and the net predicts the mean of the experts' probabilities. Each generation probes `units`
units in **every** expert at once, with block ES's antithetic q-steps, accumulator and settings (γ 0.3, τ
0.25, q 0.03, 64 members, batch 256). `--loss` picks what ranks an expert's steps:

- `indep`: its own cross-entropy (N fitnesses per member);
- `sum`: the sum of the experts' cross-entropies (SOMA's control: the same objective and the same gradient
  for every expert, since it is separable; only the noise differs);
- `ens`: the cross-entropy of the ensemble prediction (joint, not separable).

N = 1 is block ES: 90.20% against es-block's 90.06% (60 s, validation, seed 0).

**Result: independent losses beat block ES on every seed, and the shared-loss controls lose.** 180 s,
test, 3 seeds, the three arms run side by side on a 4-core x86-64 VM (one thread each):

| method | test accuracy | per seed | generations |
|---|---|---|---|
| es-block (monolith, 8 units) | 90.39 ± 0.20 | 90.56 / 90.43 / 90.17 | ~7,400 |
| **es-shard N = 8, 2 units per expert, `indep`** | **92.01 ± 0.28** | 91.69 / 92.19 / 92.15 | ~2,700 |
| es-shard N = 8, 2 units per expert, `sum` | 87.22 ± 0.41 | 86.75 / 87.49 / 87.43 | ~2,700 |

es-shard updates 16 units per generation against es-block's 8, so it runs a third as many generations
in the same time, and it still leads all the way: 86.7% at 30 s against 78.3% (seed 0). With the same
architecture, perturbations and compute, swapping the summed loss for each expert's own loss is worth 4.8
points. These es-block numbers are higher than round 2's (88.83) only because this VM is faster.

Sweep (60 s, validation, seed 0, `indep` unless stated). Columns marked * ran with the final expert head, 13×
faster. The others ran before it, with fewer generations, so they understate:

| N × units per expert | 1 × 8* | 2 × 4 | 4 × 2 | 8 × 1 | 8 × 2* | 8 × 4 | 16 × 1* | 32 × 1 | 64 × 1 |
|---|---|---|---|---|---|---|---|---|---|
| val accuracy | 90.20 | 90.82 | 91.78 | 91.70 | **92.76** | 91.68 | 91.80 | 90.20 | 87.64 |

At N = 8, `sum` gets 86.42 (2 units) and `ens` 84.08 (1 unit). The joint objective is the worst of the three:
each estimate carries every expert's noise, and the target is no longer separable. Past N = 16 the experts
(16 or fewer hidden units) are too small, and each generation probes more units.

**Mechanism** (`evo/shard_variance.py`). Fix a partly trained es-shard net (15 s), one batch and one probed
block, and draw 200 generations' votes. Compare each expert's vote with minus the backprop gradient of its
own cross-entropy on the continuous relaxation of the trits. That is the same gradient under `sum`.

| N | cos(vote, −grad), `indep` | `sum` | cos² ratio | cos of the 200-draw mean, `indep` / `sum` |
|---|---|---|---|---|
| 2 | 0.113 | 0.082 | 1.9 | 0.78 / 0.72 |
| 8 | 0.142 | 0.041 | 11.8 | 0.75 / 0.42 |
| 16 | 0.184 | 0.035 | 27.2 | 0.73 / 0.36 |

The cos² ratio is about the signal-to-noise ratio of a single generation's estimate. It grows with N
(SOMA's eq. 4 predicts about N; the rank shaping makes it larger here). Averaged over many draws, `indep`
converges to the gradient direction, so the gap is noise, not bias. One batch and one seed per N.

**Integer-only, in tern: +10.4 points.** `examples/evo_trit_es.tern` and its spec `evo/int_es.py` take
`experts` and `loss` after `units` (`--experts`, `--loss`). The H units form E experts of H / E units, and each
is the integer monolith on its own units: its own centered ReLU `max(He·p_e − Σp_e, 0)` and its rows of W2.
The net's logits are the sum of the experts' logits, which keeps them integer; the float version averages
probabilities. Each generation probes U units of every expert from one `rand32` draw over the
(784, E·U) block, and each expert's integer centered ranks weight its own columns' votes. E = 1 is block
mode, bit for bit, so the existing exactness tests still cover it. The interpreter matches the reference in
every loss: `tests/test_evo.py` on synthetic data, and 20 generations at H = 256, P = 64, batch 256 with 16
experts on the exported MNIST subset (0 of 203,264 trits differ; 1.5 s per generation interpreted).

All of MNIST, `int_es.py full` (the numpy reference, which is bit-exact with tern), 180 s, test, 3 seeds, round
2's integer setting (A = 2^27, τ = 128, D = 4), three arms side by side on a 4-core x86-64 VM:

| method | test accuracy | per seed | generations |
|---|---|---|---|
| integer block ES (8 units) | 79.65 ± 1.23 | 79.72 / 78.39 / 80.85 | ~3,050 |
| **integer shard, 16 experts × 1 unit, `indep`** | **90.03 ± 0.48** | 90.58 / 89.85 / 89.67 | ~1,700 |
| integer shard, 16 experts × 1 unit, `sum` | 84.30 ± 0.23 | 84.08 / 84.29 / 84.54 | ~1,700 |

The integer version gains more than the float one (10.4 points against 1.6), and it now matches float block
ES (90.39). Integer block ES stalls near 80% after about 80 s (seed 0: 80.0% at 80 s, 79.4% at 180 s), while
the shard run is still climbing (89.5 → 90.4). The integer accumulator has no rate schedule, so per-generation
noise sets its plateau; cutting that noise per expert raises the plateau. Sweep (60 s, seed 0; as in round 2,
scored on test, since `int_es.py full` has no validation split):

| experts × units | 1 × 8 (block) | 2 × 4 | 4 × 2 | 8 × 1 | 8 × 2 | 16 × 1 | 16 × 2 | 32 × 1 | 64 × 1 |
|---|---|---|---|---|---|---|---|---|---|
| test accuracy | 78.82 | 84.08 | 86.32 | 87.59 | 88.64 | **88.85** | 88.59 | 87.64 | 85.41 |

The controls at 60 s: 8 × 2 `sum` 81.42, `ens` 76.17; 16 × 1 `sum` 80.15.

**Width: with experts held at 32 units, the per-step dimension penalty goes away.** The claim to test (SOMA's,
and the argument for sharded zero-order pretraining at scale): ES degrades with model size because each estimate
spans more dimensions, and sharding into fixed-size experts removes that, however wide the model. Experts of 32
units (N = H / 32), 2 units each probed per generation; es-block probes 8 units; seed 0, test.

At a fixed 400 generations (`--max-steps 400`), the estimator's quality per step:

| hidden units (experts) | es-block | **es-shard `indep`** | es-shard `sum` | es-shard wall clock |
|---|---|---|---|---|
| 64 (2) | 82.02 | **84.87** | 79.87 | 7 s |
| 256 (8) | 81.56 | **89.36** | 80.16 | 29 s |
| 1,024 (32) | 81.10 | **90.28** | 75.01 | 160 s |
| 4,096 (128) | 65.89 | **90.72** | 70.30 | 746 s |

With independent losses, accuracy per generation rises with width: more experts, each estimated as well as
before. With the summed loss, the same architecture and perturbations fall from 80 to 70, which is the dimension
penalty itself. es-block holds until 1,024 and drops at 4,096. In 400 generations of 8 units, it visits only 3,200
of the 4,096 units: coverage, not estimate noise.

At a fixed 180 s on one thread, the compute cost reappears (generations in parentheses):

| hidden units | latent-free (backprop) | es-block | es-shard `indep` | es-shard `sum` |
|---|---|---|---|---|
| 64 | 97.02 (201,272 steps) | 88.93 (14,967) | **92.03** (11,176) | 91.07 |
| 256 | 97.77 (59,440) | 90.47 (7,331) | **92.11** (2,659) | 87.08 |
| 1,024 | 97.93 (14,566) | 87.00 (1,387) | **90.67** (484) | 78.77 |
| 4,096 | 97.66 (2,280) | 53.74 (304) | **85.48** (94) | 46.31 |

A generation is P = 64 forward passes of the whole model, so its cost grows with width like a backprop step does,
but about 20 times larger (a backprop step is about 3 forward passes). Sharding fixes the estimate's quality per
step, not its price. es-shard falls 6.6 points from 64 to 4,096 units in equal time, against 35 for es-block and 45
for the summed loss. Backprop gains nothing from width here, but it stays 6-12 points ahead at every width.

So, at this scale, of the argument for sharded zero-order pretraining:
- *Supported.* With fixed-size experts and independent losses, the per-step dimension penalty disappears (it
  even reverses), and the shared-loss control shows the penalty is real.
- *Not supported.* That this makes zero-order competitive with backprop. On a CPU, at equal wall clock, the gap
  is the P forward passes per step, and it grows with width. Closing it needs what the argument also names:
  hardware where forward passes are much cheaper than backward passes and their memory, fewer members per step,
  or members that share most of their computation (low-rank or block perturbations whose base product is
  computed once, as es-trit and es-lowrank do).

One seed per cell; the differences between arms are 5-40 points, against seed spreads of 0.2-0.5 in the 3-seed
tables above.

**In tern, at equal wall clock, against backprop on the same network** (`examples/evo_shard.tern`). One compiled
tern program trains the all-trit, integer-only network of round 9 (trit weights, trit activations, the integer
hinge, the integer trit update) by either method:

- *The network.* The H units form E experts of 32 units. Each expert standardizes over its own units (round 9's
  layer with H = 32) and owns its rows of W2, so its logits depend on its trits alone. The net's logits are
  their sum.
- *bp.* Round 9's straight-through backprop of the summed logits' hinge (the joint loss), through each expert's
  centering. With one expert it is `evo_boost_deep.tern`'s backprop at L = 1, trace and trits (tested).
  Splitting into experts does not hurt it (validation, 60 s, 256 units: 94.02 with one expert, 94.30 with 8).
- *es.* Sharded trit-ES with each expert's own hinge (or the summed hinges, `loss 1`). Minus the votes is the
  gradient given to the same trit update.

What made a generation cheap (compiled, one thread, 256 units, 8 experts, 64 members, batch 256): x @ W1 once per
generation (6 ms), then per member only its 16 probed columns, as `x @ transpose(block)` (int8, the summed axis
contiguous in both operands: 0.35 ms, against 0.56 ms the other way round); the experts' standardization on
(B, E, 32) views with the sign as a saturating cast (0.42 ms); and every expert's logits in one batched
`(E, B, 32) @ (E, 32, 10)` int8 product laid out for SDOT (0.17 ms, against 0.9 ms for the same product in
int64, or 1.3 ms as ten per-class reductions). A generation went from 0.18 s to 0.105 s. Per example, that is
3.1 times a backprop step (17 ms for 128 examples), close to the operation count. A naive mode evaluates every
member from scratch and gives the same trace (tested).

Tuning (60 s, validation, 256 units): η 5,000-80,000, step probability 2^-5 to 2^-3, 16-64 members, batch 128 /
256, 1-4 units per expert, 8 or 16 experts, margin nnz/4 or nnz/8. All land at 86-89.6%. The best is 8 experts × 2
units, 64 members, batch 256, η 20,000, nnz/4, step probability 2^-4 (89.60). Fewer members do not help at equal
time (P = 32: 88.48, P = 16: 86.86). Backprop keeps round 9's tuned setting (η 10,000, nnz/8, batch 128). Both use
wd 30 and `acc 5`.

Compiled tern, one thread, 180 s, test, 3 seeds, experts of 32 units, 4 runs at a time on the 4-core VM:

| hidden units (experts) | backprop (joint loss) | steps | **sharded ES, own losses** | generations | sharded ES, summed loss |
|---|---|---|---|---|---|
| 256 (8) | **92.97 ± 0.21** | 10,590 | 87.45 ± 0.25 | 1,677 | 83.09 ± 0.21 |
| 1,024 (32) | **93.24 ± 0.17** | 2,681 | 87.25 ± 0.18 | 403 | 78.15 ± 0.51 |
| 4,096 (128) | **93.44 ± 0.12** | 631 | 84.13 ± 0.20 | 93 | 63.84 ± 2.03 |

- *Backprop wins at every width, by 5.5 to 9.3 points,* and it gains slightly from width; sharded ES loses 3.3
  points from 256 to 4,096 units, in equal time.
- *Independent losses matter more the wider the model:* own losses lead the summed loss by 4.4, 9.1 and 20.3
  points. At equal generations (numpy, above) the per-step dimension penalty is gone; what is left is the cost of
  a generation, which grows with width × members, like a backprop step but about 3 times larger per example.
- *Sharded ES plateaus early:* 89.5% on validation at 60 s, 89.9% at 180 s (seed 0, 256 units). Validation reads
  higher than test for both methods here (backprop 94.3 against 93.0).

Integer sharded ES with the ReLU network of `evo_trit_es.tern` reached 90.03% (above); on round 9's all-trit
network it reaches 87.5%, against 93.0% for integer straight-through backprop and 95.76% for readout credit.

**What it means.** It is the largest gain to a gradient-free method on this model since block ES, and it
costs nothing: the same forward passes, only scored per expert. In integer ES it is worth more than block mode
was (+10.4 against +8.8). It does not change the verdict. Backprop (latent-free) is still ahead (97.84%), and
sharding gives up joint learning: the experts never share hidden units. MNIST is small enough that this costs
little. On an LM it is exactly SOMA's open question. Next: independent losses per head or per block where ES is
the method of choice, the RL tasks of rounds 5-6, and a validation split for `int_es.py full`.

## What this means for the project

- **ES as the main trainer: no.** At equal wall clock and memory, ES loses by 10 points at 200k
  weights and falls further behind with size. The latent-free optimizer with backprop is the
  right primary method; it also beat STE + Adam here (97.84% vs 97.53%) with a fraction of the state.
- **Readout credit (rounds 7-9) is the one forward-only method that is competitive, but it does not
  replace backprop yet.** What the rounds show, and what they do not:
  - *Its win over integer straight-through backprop was the baseline's.* Round 9 had it ahead at every depth
    (95.76 / 96.13 / 95.72 against 92.78 / 95.17 / 95.10). With the standardization's scale term added to
    the integer backward (round 9, "A fair baseline"), backprop is ahead at every depth: 96.16 / 97.01 /
    96.51 against 95.70 / 96.32 / 95.96, within 0.3-0.7 points of float backprop.
  - *It does not beat the best backprop.* Float latent-free backprop on the same all-trit network
    (round 8) reaches 97.49% at 3 layers, and in float, backprop wins at 3 and 5 layers.
  - *It does not use depth* (greedy stages; round 8), and its per-layer cost grows with the number of
    classes: every layer has its own head, and scoring the moves costs about B·H·C per layer.
  - *Its lead did not survive the first tests beyond MNIST* (`docs/research_q2_readout_credit.md`). On
    Fashion-MNIST with round 9's settings, integer backprop is ahead (75.7 / 75.2 against 73.7 / 72.5 at
    1 / 3 layers). Both methods stall near 75-80% there, against 87% in float, and the order flips at a
    lower rate. On a first next-character LM test (a fixed-window all-trit MLP, no attention), the two tie
    at equal updates (32.5 against 32.9% accuracy, 3.59 against 3.58 bits per character), and backprop is
    ahead at equal wall clock. The `acc 5` accumulator mattered more than the method (7 points).
  - So: keep latent-free backprop as the LLM trainer. Readout credit is the candidate where no backward
    pass is wanted (forward kernels only, no stored activations across layers), and the integer
    straight-through baseline is worth improving before the comparison is called settled.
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

Small MLPs on MNIST (Fashion-MNIST for round 3 and spot checks), one 3-minute budget, 3 seeds (1 seed
for the width table), tuned briefly and mostly for the gradient-free methods (round 9's final setting
was tuned for readout credit and is also backprop's best of those tried). Rounds 1-8 ran in numpy on a
shared 2-core VM, so absolute speeds are not those of an M-series Mac; round 9 ran compiled tern on one
thread. No round trains a transformer or a language model; see `docs/research_q2_readout_credit.md` for a
first character-level test.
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
# round 9 (all-trit, integer, in tern; method bp for the baseline)
uv run python evo/int_es.py export --n 55000 --nt 10000 --data data/evo_full
uv run python -m tern.compiler examples/evo_boost_deep.tern -o build/evo_boost_deep
TERN_THREADS=1 build/evo_boost_deep 1000000 3 256 128 5000 10 2 0 runs/evo/bd data/evo_full boost 180 0 30 0   # steps L H B eta gamma mshift seed out data method seconds eval wd sq
TERN_THREADS=1 build/evo_boost_deep 1000000 3 256 128 10000 10 3 0 runs/evo/bd data/evo_full boost 180 0 30 0 5   # the final setting: acc 5 (or method bp)
uv run python evo/boost_deep.py run --steps 50 --layers 3 --hidden 256 --batch 128 --seed 0 --data data/evo_full   # same trits as 50 tern steps
# round 10 (sharded ES; --loss sum / ens are the controls)
OMP_NUM_THREADS=1 uv run python evo/ternary_evo.py --method es-shard --experts 8 --units 2 --seconds 180 --split test --seed 0 --tag _N8
OMP_NUM_THREADS=1 uv run python evo/ternary_evo.py --method es-shard --experts 8 --units 2 --seconds 15 --tag _mid --save runs/evo/shard_mid.npz
OMP_NUM_THREADS=1 uv run python evo/shard_variance.py --init runs/evo/shard_mid.npz --experts 8 --units 2
uv run python evo/int_es.py export --n 55000 --nt 10000 --data data/evo_full   # --split val --nt 5000 --data data/evo_val
uv run python -m tern.compiler examples/evo_shard.tern -o build/evo_shard
TERN_THREADS=1 build/evo_shard es 1000000 256 8 2 64 256 20000 10 2 0 data/evo_full 180 0 0 268435456 0 runs/evo/sh 30 5   # loss 1: summed
TERN_THREADS=1 build/evo_shard bp 1000000 256 8 2 2 128 10000 10 3 0 data/evo_full 180 0 0 268435456 0 runs/evo/sh 30 5   # backprop
OMP_NUM_THREADS=1 uv run python evo/ternary_evo.py --method es-shard --hidden 4096 --experts 128 --units 2 --max-steps 400 --seconds 100000 --split test   # width; --loss sum, --method es-block
OMP_NUM_THREADS=1 uv run python evo/int_es.py full --seconds 180 --hidden 256 --pop 64 --batch 256 --a 134217728 --tau 128 --decay 4 --experts 16 --units 1 --seed 0   # --loss sum
uv run python -m tern examples/evo_trit_es.tern 20 256 64 256 134217728 128 4 0 runs/evo/int_tern_sh data/evo 1 16 0   # = evo/int_es.py run ... --units 1 --experts 16
# round 8 (stagewise readout credit at depth; --method lf / es-block for the baselines)
OMP_NUM_THREADS=1 uv run python evo/deep.py --method boost --layers 5 --act trit --seconds 180 --split test --seed 0
OMP_NUM_THREADS=1 uv run python evo/deep.py --method boost --layers 3 --act trit --max-steps 1500 --seconds 1100 --reach -1   # end-to-end
OMP_NUM_THREADS=1 uv run python evo/deep.py --method boost --layers 3 --act trit --dataset fashion --split test   # data/fashion/
# round 7 (readout credit)
OMP_NUM_THREADS=1 uv run python evo/boost.py full --seconds 180 --seed 0 --hidden 256 --batch 256 --eta 5000 --gamma 10   # --method bp
uv run python evo/int_es.py export && uv run python -m tern.compiler examples/evo_boost.tern --run -- 200 256 256 5000 10 4 0 runs/evo/bt data/evo
uv run python evo/boost.py run --steps 200 --hidden 256 --batch 256 --eta 5000 --gamma 10 --seed 0   # same trits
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
