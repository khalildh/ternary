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
trits to its numpy reference `evo/int_es.py`. It reaches 73.0% in 3 minutes on all of MNIST,
behind the float trit-ES mainly because each generation costs about 4 times more.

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
synthetic data (interpreted always; compiled where an ARM64 target can run, which this x86-64 VM
could not: that test was skipped). It also checks that the fast reference path (shared x W1 plus
sparse child updates) is identical to the dense specification.

**Accuracy.** On all of MNIST (`evo/int_es.py full`, the fast path, 180 s, H = 256, P = 64,
batch 256, A = 2^24, D = 4): **73.0%** with τ = 128 and 65.4% with τ = 64, in 488 generations.
Per generation it trails the float trit-ES a little (72.0% vs 78.7% after about 340 generations).
Most of the gap is cost: 0.37 s per generation against about 0.09 s, mostly the dense PRNG over every
trit for every member, where the float version samples ~200 positions.

**Speed in tern.** The interpreter takes 5.1 s per generation at the full size (102 s for 20) on
this VM. The compiled ARM64 build, with the NEON trit matmul, was not measured here.

## What this means for the project

- **As the main trainer: no.** At equal wall clock and memory, ES loses by 10 points at 200k
  weights and falls further behind with size. The latent-free optimizer with backprop is the
  right primary method; it also beat STE + Adam here (97.84% vs 97.53%) with a fraction of the state.
- **Where ES can still pay**, untested here:
  - *Activation memory.* ES needs no stored activations (no tape), only one forward pass in flight.
    At long contexts, where activations dominate memory (docs/equal_memory.md), that is a real
    budget, but it would take a much better ES estimator to turn into quality.
  - *Things gradients cannot see*: the zero pattern of the trits, discrete hyperparameters
    (τ, flip and reset rules), architecture choices, or non-differentiable objectives (exact-match
    rewards). Population-based training around the latent-free trainer is the cheap next test.
  - *Fine-tuning.* ES has been scaled to billion-parameter models with large populations on
    accelerators, including int8-only pretraining of a small recurrent LM (EGGROLL). A ternary analogue on
    an already trained model would perturb a few trits or a low-rank adapter: a much easier search
    than training from random trits, as here.
- **Keep the accumulator.** Feeding ES votes into the latent-free accumulator beat the GA's
  select-and-mutate with the same trit steps, and it is the same state the backprop trainer uses,
  so a hybrid (gradient pressure plus ES votes on the same accumulator) costs nothing extra.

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
```
