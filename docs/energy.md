# Energy-based models with ternary units

`import energy` (tern/std/energy.tern) is a small library of energy-based models whose units are spin-1
variables s ∈ {-1, 0, +1}: Hopfield memories, layered networks trained by equilibrium propagation or
contrastive Hebbian learning, and restricted Boltzmann machines. Simulated annealing is also a fourth learner
of adaptive code, `learn ... by anneal` (docs/adapt.md).

Why it fits this project:

- **Ternary units are spins.** {-1, 0, +1} is the Blume-Capel (spin-1 Ising) model. With integer couplings
  every energy is an exact integer, so the interpreter and the compiler settle and sample to the same states,
  bit for bit (tests/test_energy.py runs both).
- **0 is "unknown".** Erasing part of a probe (setting it to 0) is the natural cue for pattern completion, and the
  crystal field d prices nonzero units, so it controls sparsity.
- **No backpropagation and no latent floats.** The learning signals below are differences of integer pair
  counts between two settled phases. They go straight into the latent-free trit update
  (examples/trit_update.tern), the same rule the integer backprop trainer uses.

## The model

```
E(s) = -1/2 sᵀ W s - b·s + d Σ s_i²         W symmetric, zero diagonal; d ≥ 0 the crystal field
```

A unit with local field h = (W s + b)_i has three energies: e(+1) = d - h, e(0) = 0 and e(-1) = d + h.

- **Descent:** the unit's lowest state is sign(h) when |h| > d, else 0. This is the threshold quantizer
  `gt(h, d) - lt(h, -d)`. The library keeps the current value on a tie, so every change strictly lowers the
  energy and settling always stops.
- **Sampling** at inverse temperature β (Q16 integer, `E.BETA_ONE` = 1): the unit is +1, 0 or -1 with
  probability ∝ exp(-β e(v)). The weights are `iexp`'s Q30 values, and the draw comes from the counter-based
  `rand32` stream (seed, ctr). That makes runs reproducible and independent of thread count.

The library has two kinds of model. Every state is a batch, a trit tensor (B, n) with one sample per row,
updated in place.

| | couplings | update | used for |
|---|---|---|---|
| `Ising` | any integers W (n, n), `tensor[int64, 2]` | one unit (a column of the batch) at a time | Hopfield memories |
| `Chain` | ternary W_l (n_{l+1}, n_l) between neighbouring layers only, packed `ptrit` | a whole layer at once; odd layers, then even ones | EP / CHL, RBMs |

In a `Chain`, the biases b_l and the crystal fields d_l are per unit (int64 vectors), so they can be learned.

The units of a chain layer are conditionally independent given its neighbours. So a block update of a layer is
exact coordinate descent (or exact Gibbs sampling), and it runs on the BitLinear matmul kernels.

```
import energy as E
let net = E.memory(P, 0, 0)                          # Hopfield: clip(hebb(P), th), d
let X = E.corrupt(P, 15, false, seed, ctr)           # 15% of units set to a random sign (true: erased to 0)
E.settle(net, X, E.all_free(n), 100)                 # asynchronous descent, in place; returns the sweeps
E.gibbs(net, X, free, beta, sweeps, seed, ctr)       # Gibbs sampling; returns the next counter
E.anneal(net, X, free, beta0, beta1, sweeps, seed, ctr)

let c = E.chain([n_in, n_hidden, n_out], density, d, seed)
let xs = E.chain_states(c, B)                        # zero states per layer
E.chain_settle(c, xs, clamp, ext, max_sweeps)        # ext: an external field on the last layer (EP's nudge)
E.chain_gibbs(c, xs, clamp, ext, beta, seed, ctr)
let G = E.chain_grads(free_states, nudged_states)    # x_{l+1}ᵀ x_l (free) - (nudged), per layer
U.update(c.W[l], st[l], G[l], eta, gamma)            # trit_update: the weights in place
```

Also in the library: `energy`, `fields`, `chain_energy` and `chain_fields` (exact integers); `descend` and
`sample` (one layer of units); `hebb` and `clip` (couplings); `overlap`, `random_trits` and `copy_states`;
`chain_bias_grads`, `chain_crystal_grads` and `level_step` (integer steps on biases and crystal fields);
`with_two_trits`, `couplings` and `step_couplings` (two-trit couplings, levels −4..4).
`ebm/ref.py` is a numpy reference of the same integer algorithms. tests/test_energy.py checks the library
against it state for state.

## Hopfield memories (`examples/energy_hopfield.tern`)

The test stores K random dense ±1 patterns in n = 96 units, with three choices of couplings:

- `hebb`: the integer Hebbian C = PᵀP.
- `clip0`: sign(C), ternary.
- `clip2`: sign(C) where |C| > 2, ternary and sparser.

Each pattern is probed with 15% of its units flipped, and the probe settles by asynchronous descent. A probe
counts as recalled when it settles exactly on its own pattern. The table gives exact recall % / mean overlap %,
over 4 trials:

| K | K/n | hebb | clip0 | clip2 |
|---:|---:|---|---|---|
| 8 | 0.08 | 100 / 100 | 94 / 100 | 97 / 100 |
| 12 | 0.13 | 84 / 98 | 75 / 97 | 71 / 97 |
| 16 | 0.17 | 46 / 90 | 18 / 79 | 13 / 84 |
| 24 | 0.25 | 15 / 70 | 2 / 63 | 5 / 66 |

Completion uses patterns of key (48 units) + value (48 units). The probe is the key, clamped, with the value
all 0 (unknown); only the value units settle. Exact value recall %:

| K | 6 | 8 | 12 | 16 | 24 |
|---|---:|---:|---:|---:|---:|
| hebb | 100 | 100 | 98 | 75 | 20 |
| clip0 | 100 | 97 | 73 | 50 | 10 |

Ternary couplings cost capacity, as the classical analysis of clipped synapses predicts. Exact recall at 15%
noise falls off from about K = 0.08 n (clipped) against 0.12 n (integer), but each coupling takes 1.6 bits
instead of a count. Sparsifying the clipped couplings (clip2) loses little. It keeps more overlap at high load,
because it drops the couplings that the patterns disagree on most.

## Equilibrium propagation (`examples/energy_ep.tern`)

The network is a chain: inputs (plus a constant +1 unit, clamped), a hidden layer of 64 spin-1 units, and one
output unit per class. Each batch of 32 is trained in three steps:

1. **Free phase:** settle the hidden and output layers by block descent.
2. **Nudged phase:** start from the free state and settle again.
   - EP adds the target as an external field `nudge · y` on the outputs (y = +1 for the class, -1 for the
     others).
   - CHL clamps the outputs to y instead.
3. **Update:** G_l = x_{l+1}ᵀ x_l (free) − x_{l+1}ᵀ x_l (nudged). This lowers the energy of the nudged states
   and raises that of the free ones. G_l goes into the trit update of every layer. The hidden and output biases
   are small integers in [-8, 8]. Each moves by −sign of Σ (x_l free − x_l nudged) when that sum exceeds 4
   (`energy.chain_bias_grads`, `energy.level_step`).

The baseline `bp` uses the same network and the same trit update. Its forward pass computes the hidden layer
from the inputs alone, its output error is sign(y·margin − out), and its hidden error is sign(W₁ᵀ e) where the
hidden field is within a window of the threshold (a straight-through estimate). It uses the same bias steps.

Tasks:

- `proto`: 4 classes of noisy prototypes over 32 inputs. Linearly separable.
- `xor`: the product of two of 16 random ±1 inputs.
- `parity3`: the product of three of 16 inputs.

The networks have 512 training and 512 test samples and train for 60 epochs (interpreter). The table gives test
accuracy % at the last epoch for seeds 1 / 2 / 3, with train accuracy in parentheses. Defaults: η = 3000,
γ = 100, nudge 4, d = 1.

| task | EP | CHL | bp (baseline) |
|---|---|---|---|
| proto | 99 / 99 / 99 (100) | 100 / 100 / 100 (100) | 100 / 99 / 100 (100) |
| xor | 74 / 71 / 47 (77 / 75 / 54) | 68 / 68 / 66 (74 / 76 / 76) | 66 / 65 / 61 (74 / 78 / 74) |
| parity3 | 75 / 76 / 76 (76 / 79 / 75) | 56 / 54 / 54 (60 / 66 / 58) | 54 / 55 / 54 (61 / 64 / 61) |

What this shows:

- **Training without backprop works.** EP and CHL train a ternary network with only local, integer statistics.
  On the separable task all three methods reach 99-100%.
- **On the two tasks that need the hidden layer, EP generalizes best.** On parity3, EP is at 75-76% on every
  seed, while CHL and the straight-through baseline stay near 55%.
- **No method solves XOR or parity3.** EP stops at about 75%, i.e. 3 of the 4 sign quadrants of the relevant
  inputs. Training stalls there, with zero flips in the last epochs. The free and nudged phases settle to the same
  states, so G = 0. This is the dead zone of discrete units: a nudge too small to flip a unit gives no learning
  signal at all. A larger nudge (8) made the 75% reliable across seeds in a sweep (η 1000-10000 × nudge 2-8,
  3 seeds) but did not pass it. Seed 3 on XOR never leaves chance.
- **The baseline is crude.** bp is a sign-error straight-through estimate, not the integer trainer's full backward
  pass (docs/integer_backward.md), so this is not a verdict against backprop. It does mean that the contrastive
  signal is a usable learning rule for ternary networks with no float state at all.

```sh
uv run python -m tern examples/energy_ep.tern parity3 ep 60 1        # task method epochs seed [hidden eta nudge]
```

## RBMs as anomaly detectors (`examples/energy_rbm.tern`, `ebm/rbm_anomaly.py`)

The model is a two-layer chain (visible, hidden) trained by CD-1 at β = 1. The sampling chain is h ~ p(h | v),
then v' ~ p(v | h), then h' ~ p(h | v'). The gradient G = h'ᵀv' − hᵀv goes into the trit update. The biases b
and the per-unit crystal fields d of both layers are trained too: they are small integers that step by one when
their batch gradient is large enough (`energy.level_step`; b ∈ [-8, 8], d ∈ [0, 8]). A sample's anomaly score
is its zero-temperature free energy, the energy of its best hidden explanation:

```
F0(v) = min_h E(v, h) = d_v·v² − b_v·v + Σ_j min(0, d_h,j − |(W v + b_h)_j|)
```

This is an exact integer, computed with no sampling. The RBM needs ternary inputs. Each standardized feature is
coded as one unit per threshold t: sign(x) where |x| > t, else 0.

**The crystal fields matter.** The first version had one fixed d and no biases. It scored synth well (0.933), but
on `cancer` it was inverted (AUROC 0.095) and on `digits` at chance (0.458). With no per-unit price on activity,
an input with more active, larger features finds a hidden state with *lower* energy, so the malignant samples
looked most normal. synth hides this because its anomalies keep every feature's normal distribution. The
trained d_v makes a unit that is rarely nonzero in the training data expensive, and that fixed both tasks.

AUROC, 20 epochs, 5 seeds (digits: 3 seeds × 10 splits, one per digit). The autoencoder rows are from
docs/anomaly_detection.md (h = 128):

| detector | synth | cancer | digits |
|---|---:|---:|---:|
| PCA on the float features | 0.881 ± 0.007 | **0.948 ± 0.004** | 0.973 ± 0.025 |
| float autoencoder | **0.975 ± 0.002** | 0.944 ± 0.013 | 0.976 ± 0.006 |
| ternary autoencoder (latent-free) | 0.881 ± 0.008 | 0.944 ± 0.013 | 0.976 ± 0.005 |
| RBM, code t = 0.25 / 0.75 / 1.25, h = 128 | 0.967 ± 0.008 | 0.811 ± 0.055 | 0.975 ± 0.024 |
| PCA on that code | 0.915 ± 0.005 | 0.891 ± 0.013 | **0.989 ± 0.015** |

On synth, which needs a nonlinear model, the coded features with:

| code | RBM | PCA on the code |
|---|---:|---:|
| t = 0.5 (32 units), h = 64 | 0.903 ± 0.010 | 0.907 ± 0.004 |
| t = 0.25 / 1.0 (64 units), h = 64 | 0.945 ± 0.010 | 0.924 ± 0.005 |
| t = 0.25 / 0.75 / 1.25 (96 units), h = 128 | 0.967 ± 0.008 | 0.915 ± 0.005 |

What this shows:

- **synth:** the all-ternary RBM, with weights of 128 × 96 trits (about 3 KB packed), is within 0.01 of the
  float autoencoder. It beats the ternary autoencoders by 0.09 and PCA on the same code by 0.05.
- **Coding:** finer codes help the RBM more than PCA, so the RBM is using the extra thresholds nonlinearly.
- **digits:** the RBM is level with every other detector. PCA on the code is the best there, at 0.989.
- **cancer:** the RBM is clearly worse (0.81 against 0.95 for PCA) and varies most between seeds. It has 569
  samples (about 200 normal ones for training) and its anomalies differ mostly in scale, which a three-level
  code captures coarsely.

```sh
uv run python -m ebm.rbm_anomaly --thresholds 0.25 0.75 1.25 --hidden 128 --epochs 20 --seeds 0 1 2 3 4
uv run --with scikit-learn python -m ebm.rbm_anomaly --tasks cancer digits --thresholds 0.25 0.75 1.25 --hidden 128
```

## Digits: inpainting and dreams (`examples/energy_digits.tern`, `ebm/digits.py`)

The model is the same RBM (CD-1, trit update, integer biases and crystal fields) with 128 hidden units, trained
for 30 epochs on scikit-learn's 8×8 digits (1204 train, 593 test). Pixels are ink +1 and background −1, so 0 is
free to mean "unknown".

- **Inpainting:** the erased pixels of an unseen digit are set to 0 and the rest are clamped. Gibbs sampling then
  runs for 60 sweeps, and each erased pixel takes the sign of its samples summed over the second half (the mode of
  its posterior marginal).
- **Dreams:** 32 chains start from random pixels and run 400 sweeps with nothing clamped.

Two baselines see the same known pixels:

- **majority:** the training set's most common value for each pixel.
- **1-NN:** copies the training digit nearest on the known pixels.

A logistic regression trained on full digits (91.1% on the originals) reads the completed digits. β = 1/8:

| erased | pixel error: RBM | majority | 1-NN | class accuracy: RBM | majority | 1-NN | left erased |
|---|---:|---:|---:|---:|---:|---:|---:|
| bottom half | 18.6% | 22.3% | **16.5%** | 61.0% | 58.5% | **73.7%** | 63.2% |
| right half | 19.0% | 22.4% | **17.6%** | 63.6% | 54.1% | **79.6%** | 60.7% |
| random half | 11.3% | 16.6% | **9.4%** | 78.8% | 66.6% | **88.0%** | 75.0% |

**Two trits per coupling.** `energy.with_two_trits` makes every coupling w = lo + 3·hi, a balanced-ternary number
with two digits (levels −4..4), as the integer hybrid's two-trit K / V cache does. The trit update still makes the
decisions: it runs on a scratch plane of zeros, and `energy.step_couplings` applies its ±1 steps to the
two-digit couplings, saturating at ±4. All 9 levels get used: at η = 3000 the couplings spread over −4..4
(7–16% of them on each level), and they pile up at ±4 when η is higher.

**A float RBM as the control.** `ebm/float_rbm.py` trains a float64 RBM (±1 units, biases, CD-1) on the same
data and inpaints the same way. Pixel error on the erased pixels:

| model | bottom half | right half | random half |
|---|---:|---:|---:|
| per-pixel majority | 22.3% | 22.4% | 16.6% |
| ternary RBM, 1 trit, β = 1/8 | 18.6% | 19.0% | 11.3% |
| ternary RBM, 2 trits, β = 1/16 | 18.1% | 19.2% | 10.5% |
| float RBM, CD-1, 100 epochs (best of 4 settings) | 18.0% | 19.1% | 9.0% |
| 1-NN copy-paste | **16.5%** | **17.6%** | 9.4% |

What this shows:

- **The ternary RBM is at float-RBM quality on half-image completion.** One trit per coupling is within 0.6
  points of the float RBM on both half masks. The second trit closes most of the remaining gap on the random
  pixels (10.5% against 9.0%).
- **The ceiling is the RBM itself, not ternary weights.** On 1204 training digits, no RBM tried (float or
  ternary, CD-1, CD-5 or PCD, 128 or 256 hidden units) beats copying the nearest training digit on the half
  masks.
- **The completions are plausible strokes**, better than the per-pixel prior on every mask, but often of the
  wrong digit. After a half-image completion the classifier does barely better than on the half-erased digit
  (61% against 63% for the one-trit model).
- **The dreams collapse.** They are blurry, mostly 9- and 8-like shapes (13 of 32 read as 9; no 0, 2, 5 or 7).
  The model has learned the average stroke layout better than the separate digit classes.
- **Temperature is the main knob for one trit.** With weights of magnitude 1, β is the model's only overall
  scale.
  - At β = 1, every field is tens of energy units and sampling is almost deterministic. Pixel error on the
    bottom half is 27.6%, worse than majority.
  - β = 1/4, 1/8 and 1/16 give 20.3%, 18.6% and 20.3%.
  - With two trits, β = 1/8, 1/16, 1/32 and 1/64 give 20.4%, 18.1%, 19.5% and 22.4%.
- **Nothing else moved it.** For one trit, a wider bias range (±32), PCD, 256 hidden units and 60 epochs all
  stayed at 18–19% (bottom half) and 11% (random half). For two trits, η of 3000, 10000 or 30000 gave the same.
- **Same results compiled.** The compiled program prints the same output and saves the same arrays
  (completions, dreams, couplings) as the interpreter, with one or two trits.

```sh
uv run --with scikit-learn python -m ebm.digits                        # one trit, β = 1/8: train, inpaint, dream (tables, ASCII digits)
uv run --with scikit-learn python -m ebm.digits --trits 2 --beta 4096   # two trits per coupling
uv run python -m ebm.float_rbm --data runs/digits                       # the float RBM control on the same data
```

## Simulated annealing as a learner (`learn ... by anneal`)

`adapt.anneal` is Metropolis search over a program's knobs, available as `learn NAME by anneal { ... temp N }`.
It is written with integer arithmetic only (an integer exp, the learner's LCG), so it learns the same values
interpreted and compiled. Moves are ordered as the other learners order them: miss first, then the objective.
On a landscape with a ridge around the solution, the coordinate search and `by explore` stop at miss 5, and
`by anneal` finds the exact program. On easy fits it costs 4-5× the search. Details and measurements:
docs/adapt.md, LANGUAGE.md §34.

## Files

- `tern/std/energy.tern`: the library.
- `ebm/ref.py`: its numpy reference.
- `examples/energy_hopfield.tern`, `examples/energy_ep.tern`, `examples/energy_rbm.tern`, `examples/energy_digits.tern`:
  the experiments.
- `ebm/rbm_anomaly.py`, `ebm/digits.py`, `ebm/float_rbm.py`: the anomaly benchmark, the digits driver and its
  float control.
- `tern/std/adapt.tern` (`anneal`): the annealing learner.
- `tests/test_energy.py`: the library against the reference, the examples, and compiled against interpreted.

## Next

- A deeper chain (a DBN) for the digits: one RBM layer, ternary or float, is the limit there.
- A finite-temperature free energy for the RBM (log-sum-exp over the three hidden states) instead of F0.
- Persistent contrastive divergence; a finer input code for scale-type anomalies (cancer).
- EP's dead zone: stochastic phases (Gibbs at finite β instead of descent, so a small nudge shifts the
  statistics without flipping a state), symmetric two-sided nudges (±β), and deeper chains.
- Modern (dense) Hopfield retrieval, the softmax attention form, against the triadic memories of `triadic/`
  on MQAR.
