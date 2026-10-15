# Compiled circuits as initialization

Experiment #3 on top of [wire](wire.md). The question: if some hidden units of a small ternary network start
as **compiled circuits** (exact comparators built by `examples/wire/wire.tern`) instead of random trits, what
does latent-free trit training do with them? Does it learn faster, end better, and do the circuits survive?

Code: `examples/wire/init.tern` (data, the circuit blocks, the net, forward / hinge loss / backward, one
training run), `examples/wire/init_experiment.tern` (the comparison), `examples/wire/test_init.tern` (tests).
Both import `examples/trit_update.tern`, so run them with `TERN_PATH=examples`:

```sh
TERN_PATH=examples uv run python -m tern examples/wire/init_experiment.tern [task] [init] [seeds] [steps] [eta] [gamma]
TERN_PATH=examples uv run python -m tern.test examples/wire/test_init.tern
uv run pytest -q tests/test_wire_init.py
```

## Setup

**Net.** One hidden ReGLU layer and a ternary readout, the shape of one wire layer plus a linear layer:

    h = (Wl x) * relu(Wg x)        z = Wo h        Wl, Wg: 21 x 5 trits, Wo: 3 x 21 trits

All activations are exact integers (int64). The input is `x = (a, b, c, 1, 3)` with a, b, c in -3..3. The
constant inputs 1 and 3 give every unit a bias in -4..4 written in balanced ternary, so every weight is a trit.
This is the wire ladder's trick, done on the inputs.

**Tasks.** Each task uses all 7³ = 343 inputs, full batch, with 3 classes:

- `argmax`: the index of the largest of a, b, c (ties go to the first). Classes 140 / 112 / 91.
- `band`: the band of s = a + b + c: class 1 for s in -3..-1, class 2 for 0..2, class 0 otherwise. Classes 140 / 97 / 106.

**Circuits.** Each task has an exact 7-unit circuit, built with `wire.w_reglu` / `wire.w_lin` and turned into
hidden units by `to_block`. The 6 comparator halves `relu(p - q + 1)`, `relu(p - q)` give `[p >= q]` in
pairs. The readout constants go to one bias unit (h = 1), shifted by a common constant so that its readout
weights are trits.

- argmax: `[a>=b]`, `[a>=c]`, `[b>=c]`. Readout `z_a = [a>=b] + [a>=c]`, `z_b = 1 - [a>=b] + [b>=c]`,
  `z_c = 2 - [a>=c] - [b>=c]`. The winner scores 2 and every other class at most 1.
- band: `g_t = [s >= t]` for t = -3, 0, 3. Readout `z_0 = 1 - g_-3 + g_3`, `z_1 = g_-3 - g_0`, `z_2 = g_0 - g_3`.

The two circuits have the same shape: 7 units, 91 trits (Wl and Wg rows plus Wo columns). By symmetry, each is
nearly useless for the other task. The class of argmax barely depends on the sum, and the band barely depends on
the order. That makes each one the other task's **control**.

**Inits.** These are paired: for each seed, every init shares the same random draw for the units it doesn't
overwrite. Random trits are uniform over {-1, 0, 1}.

| init | units 0..6 | units 7..20 |
|---|---|---|
| random | random | random |
| relevant | the task's circuit (Wl, Wg rows and Wo columns) | random |
| control | the *other* task's circuit | random |
| frozen | the task's circuit, never trained (its gradient is zeroed) | random |
| exact | the task's circuit | zero |

**Training.** Training uses the project's integer latent-free update, unchanged: `U.update` from
`examples/trit_update.tern` (docs/integer_update.md). Each weight tensor (Wl, Wg, Wo) has its own int8
accumulators, an RMS normalizer, and stochastic rounding. There are no float latent weights. The loss is the
multiclass hinge with margin 1, Σ max(0, 1 + z_j − z_y), so its errors dL/dz are integers in -2..1. The gradient
is exact integer backprop (`backward`):

    dWo = eᵀ h,   dh = e Wo,   dWl = (dh · relu(g))ᵀ x,   dWg = (dh · l · [g > 0])ᵀ x

The pressure gain eta decays linearly to 0 over the run. Without the decay the update never settles, because it
is scale-free: the normalizer keeps the flip rate constant however small the gradient gets. Accuracy then drifts
down late in training (see "What else we saw"). Two settings were run, both picked on the **random** baseline
and then used for every init:

- *fast*: eta = 4096 (0.06 level per RMS gradient), gamma = 1000 (1.5 % decay per step), 300 steps.
- *slow*: eta = 1024, gamma = 100, 1000 steps.

**Measurements.** Logged every 5 steps:

- **Accuracy**: % of the 343 inputs where z_y is strictly above the other two scores; ties count as wrong.
- **Final**: the mean accuracy over the last 50 steps.
- **To 90%**: the first logged step at ≥ 90 %, shown as seeds that reached it and the median step.
- **Agree**: % of the block's 91 trits still equal to their initial value.
- **Same**: how many of the 7 block units still compute exactly their initial function h_k(x) on every input.
- **Own-task**: the accuracy of the 7 block units alone, read out by their *current* Wo columns, on the task their
  circuit was built for.
- **Dead**: units with h = 0 on every input. These get no gradient at all.

Each value is a mean over 10 seeds. One run of 1000 steps takes about 15 s in the interpreter.

## Results

### Fast setting

eta 4096, gamma 1000, 300 steps.

| task | init | acc@0 | acc@25 | acc@50 | acc@100 | final | best | to 90% | flips | dead | agree | same | own-task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| argmax | random | 28.6 | 69.7 | 76.9 | 82.2 | 88.6 | 89.5 | 4/10, median 135 | 50 | 2.7 | - | - | - |
| argmax | relevant | 30.8 | **75.7** | **83.1** | 83.8 | 89.4 | 90.7 | 6/10, median 115 | 47 | 1.9 | 88.7 | 2.9 | 70.5 |
| argmax | control | 28.5 | 70.2 | 80.3 | 85.7 | 86.6 | 89.8 | 5/10, median 100 | 59 | 2.0 | 85.1 | 2.9 | 35.6 |
| argmax | frozen | 30.8 | 70.3 | 79.5 | 85.7 | 88.6 | 90.7 | 5/10, median 115 | 41 | 2.7 | 100 | 7 | 100 |
| argmax | exact | 100 | 100 | 100 | 100 | 100 | 100 | 10/10, median 0 | 0 | 14 | 100 | 7 | 100 |
| band | random | 34.8 | 51.8 | 59.7 | 59.1 | 65.4 | 70.8 | - | 81 | 3.6 | - | - | - |
| band | relevant | 34.9 | **61.7** | **67.8** | 69.7 | 72.3 | 79.0 | 1/10 | 80 | 2.6 | 85.1 | 2.9 | 52.4 |
| band | control | 33.4 | 50.7 | 58.9 | 64.8 | 61.7 | 71.7 | - | 100 | 3.9 | 74.9 | 0.4 | 24.5 |
| band | frozen | 34.9 | 59.5 | 69.3 | 77.4 | **85.7** | 86.4 | 2/10 | 55 | 4.0 | 100 | 7 | 100 |
| band | exact | 100 | 100 | 100 | 100 | 100 | 100 | 10/10, median 0 | 0 | 14 | 100 | 7 | 100 |

### Slow setting

eta 1024, gamma 100, 1000 steps.

| task | init | acc@0 | acc@25 | acc@50 | acc@100 | acc@300 | final | best | to 90% | flips | dead | agree | same | own-task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| argmax | random | 28.6 | 42.5 | 59.4 | 75.7 | 85.9 | 86.5 | 93.0 | 8/10, median 265 | 93 | 3.7 | - | - | - |
| argmax | relevant | 30.8 | **49.8** | **71.3** | 78.7 | 87.1 | 88.2 | 95.0 | 10/10, median 255 | 100 | 3.1 | 74.8 | 0.4 | 64.4 |
| argmax | control | 28.5 | 42.0 | 63.9 | 74.8 | 85.8 | 84.5 | 91.4 | 7/10, median 300 | 106 | 3.1 | 72.4 | 1.0 | 28.1 |
| argmax | frozen | 30.8 | 42.8 | 61.7 | 71.5 | 86.8 | **94.4** | 96.2 | 10/10, median 340 | 72 | 4.3 | 100 | 7 | 100 |
| argmax | exact | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 10/10, median 0 | 0 | 14 | 100 | 7 | 100 |
| band | random | 34.8 | 40.2 | 45.7 | 55.7 | 64.5 | 64.3 | 80.5 | - | 131 | 4.8 | - | - | - |
| band | relevant | 34.9 | **46.0** | **52.0** | 60.6 | 72.2 | 65.8 | 81.5 | - | 123 | 4.4 | 75.5 | 0.8 | 42.2 |
| band | control | 33.4 | 36.7 | 40.9 | 51.8 | 63.8 | 60.4 | 77.2 | - | 135 | 5.1 | 67.1 | 0.0 | 14.5 |
| band | frozen | 34.9 | 40.0 | 46.7 | 59.4 | 78.4 | **93.2** | 95.9 | 8/10, median 390 | 81 | 5.9 | 100 | 7 | 100 |
| band | exact | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 10/10, median 0 | 0 | 14 | 100 | 7 | 100 |

### Paired differences from random init

These are over the same 10 seeds (1..10). "wins" counts the seeds where the init beat random; ± is the standard
error of the paired difference.

| setting | task | relevant − random, acc@50 | relevant − random, final | control − random, final | frozen − random, final |
|---|---|---|---|---|---|
| fast | argmax | +6.2 (8/10 wins) | +0.8 ± 2.3 (6/10) | −2.0 ± 1.6 (3/10) | +0.0 ± 2.6 (5/10) |
| fast | band | +8.0 (6/10) | +6.9 ± 3.2 (7/10) | −3.7 ± 3.0 (3/10) | **+20.3 ± 3.2 (10/10)** |
| slow | argmax | +11.8 (7/10) | +1.7 ± 3.9 (6/10) | −2.0 ± 3.7 (5/10) | +7.9 ± 3.2 (8/10) |
| slow | band | +6.3 (7/10) | +1.6 ± 1.7 (6/10) | −3.9 ± 4.5 (3/10) | **+29.0 ± 4.6 (10/10)** |

## What it shows

1. **A dropped-in circuit is invisible at first.** Relevant init starts at 31-35 %, close to random's 29-35 %,
   even though the circuit alone scores 100 %. Its outputs are tiny next to the random units: a comparator is at
   most 7, while a random unit's `l · relu(g)` reaches a few hundred. The readout is dominated by noise. The
   readout of the "exact" init (the circuit plus zeros) is the only one that is right from the start.
2. **It helps early, a little.** At steps 25-50, relevant init is ahead of random by 6-12 points in every
   setting and task, winning on 6-8 of 10 seeds. It reaches 90 % on argmax in more seeds (10/10 vs 8/10 slow,
   6/10 vs 4/10 fast). The irrelevant control gives no such head start on band, and a smaller one on argmax.
   So the early gain is about *relevant* structure, not about structure (or sparsity) as such.
3. **The final gain is mostly within noise.** Relevant − random at the end is +0.8 to +6.9 points, with standard
   errors of 2-4 and 6-7 wins out of 10. Only fast/band (+6.9 ± 3.2) is suggestive. The irrelevant control ends
   slightly *below* random (−2 to −4 in all four cases), consistent with a block that wastes 7 of 21 units, but
   also within about one standard error.
4. **The circuits do not survive training.** Training keeps 75-89 % of the block's trits, but only 0.4-2.9 of the
   7 units still compute their original function. The block's own-task accuracy falls from 100 % to 42-70 %. The
   irrelevant block decays further (0-2.9 units, 15-36 %). Trit agreement overstates survival: one flipped gate
   trit changes a comparator's threshold, and with it the function. The survivors are mostly the bias unit and
   one or two comparator halves.
5. **Kept, the circuits help a lot.** When the circuit units are frozen (zero gradient) and only the other 14
   units and their readouts train, final accuracy goes up. On band it gains +20 and +29 points over random, on
   10/10 seeds (93 % slow vs 64 % random). On argmax it gains +8 in the slow setting and nothing in the fast one.
   Frozen is *slower* than relevant early on: it cannot silence the random units by retuning the circuit. Late,
   it is much better. The structure is useful, but the trainer erodes it. Before the readout learns to quiet the
   random units, the circuit units get large, uninformative gradients through a readout dominated by those units.
   The RMS-normalized trit update turns that into flips.
6. **The exact solution is a fixed point.** It has hinge loss 0, so its gradient is 0: no trit ever moves, and it
   stays at 100 %. That makes it uninformative about robustness. A loss with a margin the circuit doesn't meet
   would test that.

**Conclusion.** In this toy setting, compiled circuits as part of a random initialization give a small, real
early speed-up that a matched irrelevant circuit does not. The latent-free trit update does not *preserve*
them: most compiled units are rewritten within the first hundred steps, and the final accuracy is no better
than random init beyond noise. The same circuits held fixed give large final gains on the task that is hard to
learn from random (band: 93 % vs 64 %). The useful form of "compiled init" here is therefore **compiled and
protected** (frozen, or trained with a much smaller gain than the random part), not compiled and then trained
like everything else. Scale-matching the circuits to the random units (or the reverse) is the other obvious
fix, and is untested.

## What else we saw

- **Training is noisy.** Full-batch trit training of this unnormalized net is erratic: the accuracy curve jumps
  by 10-30 points when a few high-impact gate trits flip together. Best-ever accuracy is 2-15 points above the
  final one. The band task never reaches 90 % from random init in any seed. With a constant eta (no decay), late
  accuracy *falls*. A 10-seed run of the same comparison without decay had mean final accuracies of 38-86 %. In it,
  control was lowest everywhere. Relevant beat random by 13-21 points on band, was +3 / −1 on argmax, and its
  circuits eroded the same way.
- **Dead units.** 2-6 of the 21 units end dead (h = 0 on every input). A dead ReGLU unit gets no gradient through
  either form, so it never comes back. The 14 zero units of the exact init are dead from the start.
- **Ties.** Ties count as wrong, and the hinge loss pushes them apart only by margin 1. A mean loss of ~1 per
  example can therefore sit next to accuracies of 60-90 %.

## Tests

`examples/wire/test_init.tern` (8 tests, interpreted; `tests/test_wire_init.py` runs them, compiled too on
Apple Silicon, plus a 20-step smoke run of the experiment):

- the circuit blocks reproduce `wire.w_ref` of the compiled circuit on all 343 inputs (up to the readout shift),
  score 343 / 343 with loss 0, and their argmax is the label with margin ≥ 1;
- every init shares the random part of its seed, the control block is the other task's circuit, and the exact
  init's rest is zero;
- **the gradient matches finite differences**: for L = Σ c ⊙ z with random c in {-1, 0, 1}, moving any trit of
  Wl or Wo by one step changes L by exactly the gradient entry (L is linear in each). The same holds for Wg
  wherever no example's gate crosses 0;
- the hinge errors are its gradient away from the kinks;
- the exact init is a fixed point (no flips, 100 %); 30 steps from random more than halve the loss;
- `U.update` moves trits against a consistent gradient's sign.
