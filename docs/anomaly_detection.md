# Anomaly detection with ternary-weight models

Question: the project's ternary training methods are built for language models. How well do
they work for a different, common job, one-class anomaly detection? Here a model sees only
normal data during training, and anomalies are flagged at test time by reconstruction error.
Ternary detectors would be attractive on small devices: the weights take ~1.6 bits, and inference
needs no multiplications.

Code: `anomaly/` (`data.py` tasks, `model.py` autoencoder, `run.py` training / metrics / tables,
`check_tern.py` the tern cross-check, `online.py` the streaming detector), `examples/anomaly_score.tern`, `tests/test_anomaly.py`.

## Setup

**Model.** An MLP autoencoder `x → L0 → relu → L1 (code) → L2 → relu → L3 → x̂`. The widths are
`[d, h, c, h, d]` with c = max(4, d/8), and the score is the per-sample mean of (x − x̂)². Every
layer is `phase0.model.Linear`, so each mode is exactly the project's own code:

| method | weights | training |
|---|---|---|
| `pca` | top-c principal components, fp32 | none (the classic linear baseline) |
| `float` | fp32 | AdamW (`phase0.optim.AdamW`), cosine schedule |
| `ptq` | `float` ternarized afterwards (absmean codes, int8 activations) | none beyond `float` |
| `bitnet` | fp32 latent, absmean ternarized with an STE, int8 activations per row | AdamW |
| `latentfree` | trits stored directly + one fp32 scale per layer | `phase0.optim.LatentFree` on the trits, AdamW on the scales |

All four layers are ternary in the ternary methods. This model has no embedding or head to keep
in float, so the deployed detector is trits only. `--float-layers` keeps chosen layers in fp32,
for the ablation below.

**Tasks** (`anomaly/data.py`). Normal samples are split 60 / 10 / 30 into train / val / test, and
every anomaly goes to test. Features are standardized with the training statistics.

- `digits`: scikit-learn's 8×8 digits (1797 × 64), one split per digit; the other nine digits
  are the anomalies.
- `cancer`: Wisconsin breast cancer (569 × 30); benign is normal, malignant is the anomaly.
- `synth`: 32-d data near a 4-d *nonlinear* manifold (tanh features). Anomalies are moved 35% of
  the way toward feature-shuffled points: they are off the manifold, while their per-feature
  distributions stay nearly the same. A linear model cannot fully separate them.
- `mnist`: 784-d, one split per digit, from `data/mnist/*.gz` (not run yet, see below).

**Protocol.** Metrics are AUROC (the headline) and average precision, with anomaly as the
positive class. Hyperparameters come from a small grid per method (lr; for `latentfree` also
γ ∈ {3e-3, 1e-2, 3e-2} and τ ∈ {0.05, 0.2}). The pick is the lowest reconstruction loss on the
**normal-only validation split** of each task's first split, with seed 0. The grid never sees
an anomaly, and the pick then stays fixed for every split and seed. 60 epochs, batch 128,
3 seeds. A ± is the sd over seeds of the mean over splits. "Deployed" counts trits at 5 per
byte plus one fp32 scale per ternary layer, and fp32 weights at 4 B. "State B/weight" is
weights + optimizer state as this MLX code holds them: trits are stored as fp32 here, and
gradients are not counted.

All numbers below come from MLX's CPU build on Linux x86 (`mlx-cpu`), in a cloud container.

## Results

### Main run (`--tasks synth cancer digits`, h = 128)

| task | pca | float | ptq | bitnet | latentfree |
|---|---:|---:|---:|---:|---:|
| digits (10 splits) | 0.973 ± 0.005 | 0.976 ± 0.006 | 0.963 ± 0.007 | 0.975 ± 0.005 | **0.976 ± 0.005** |
| cancer | 0.948 ± 0.006 | 0.944 ± 0.013 | **0.957 ± 0.005** | 0.953 ± 0.005 | 0.944 ± 0.013 |
| synth | 0.883 ± 0.009 | **0.975 ± 0.002** | 0.169 ± 0.013 | 0.874 ± 0.012 | 0.881 ± 0.008 |

| task | float KB | ternary KB | zero trits (bitnet / lf) | flip rate, last epoch (lf) |
|---|---:|---:|---:|---:|
| digits | 72.0 | 3.6 | 33% / 29% | |
| cancer | 34.0 | 1.7 | 33% / 30% | |
| synth | 36.0 | 1.8 | 32% / 27% | 0.6% |

On digits and cancer, every trained method scores within ~0.01 of PCA. This holds for float, the
two ternary trainers, and post-hoc ternarization on cancer too. **These two benchmarks are
saturated by a linear model**, so they show only that ternary training costs nothing there. It
does so at 1/20 of the float model's size. On digits, latent-free is within 0.004 of float on
every one of the 10 splits.

`synth` is the task that needs nonlinearity. There the float autoencoder beats PCA by 0.09, while
both ternary trainers **stall at PCA level**. Their validation loss is about 0.06, against
0.035 for float.

`ptq` on synth scores 0.17, *below* chance. This is not a bug. Without retraining, the
ternarized model hardly reconstructs at all (val loss 0.70, where the data variance is 1). Its
score then degenerates to roughly ‖x‖², and the blended anomalies have a *smaller* norm than
normal points: ‖x‖² alone scores 0.150. On harder data, post-hoc ternarization of a small
detector is unusable; you have to train in ternary.

### Width (`--tasks synth --hidden 32 512`) and training length (`--epochs 240`)

| synth | float | bitnet | latentfree | deployed KB (float / ternary) |
|---|---:|---:|---:|---|
| h = 32 | 0.979 ± 0.004 | 0.747 ± 0.034 | 0.843 ± 0.010 | 9.0 / 0.5 |
| h = 128 | 0.975 ± 0.002 | 0.874 ± 0.012 | 0.881 ± 0.008 | 36.0 / 1.8 |
| h = 512 | 0.997 ± 0.001 | 0.948 ± 0.009 | 0.919 ± 0.015 | 144.0 / 7.2 |
| h = 128, 240 epochs | 0.997 | 0.890 | 0.910 | 36.0 / 1.8 |

The ternary models gain a lot from width: at h = 512, BitNet reaches 0.948. They gain little from
longer training. At an *equal deployed size*, though, float still wins on this task: the 9 KB
float model (h = 32) scores 0.979, and the 7.2 KB ternary one 0.948.

### Where the loss comes from (`--float-layers`, synth, h = 128)

| layers kept fp32 | bitnet | latentfree | deployed KB |
|---|---:|---:|---:|
| none (all ternary) | 0.874 | 0.881 | 1.8 |
| 1, 2 (the 4-wide bottleneck: 1024 weights) | **0.973** | 0.966 | 5.6 |
| 0, 3 (the outer 32 × 128 layers: 8192 weights) | 0.944 | **0.966** | 32.2 |
| all (= float) | 0.975 | 0.975 | 36.0 |

Keeping just the two tiny bottleneck layers in fp32 recovers nearly all of the gap. It costs
1024 fp32 weights, and BitNet then reaches 0.973 at 5.6 KB, against 0.975 for float at 36 KB. A
4-wide code computed by trit weights from int8 activations is too coarse. This is the same
lesson as "keep embeddings and the head in float" for the LLMs: the narrow layers that carry
the most information per weight should stay in float. **This hybrid is the recommended
detector:** ternary wide layers, fp32 bottleneck. At 5.6 KB it is within 0.01 AUROC of the
36 KB float model.

### BitNet vs latent-free

Across these runs, neither ternary trainer is reliably ahead. Latent-free is better when every
layer is ternary and the model is narrow or trained long (h = 32: 0.843 vs 0.747; 240 epochs:
0.910 vs 0.890; outer layers fp32: 0.966 vs 0.944). BitNet is better at h = 512 (0.948 vs 0.919)
and with an fp32 bottleneck (0.973 vs 0.966). Latent-free holds less training state per weight
(8 B vs 12 B here, without the trit-storage savings of `phase2/fused.py`), with no latent weights.

### The detector in tern

`examples/anomaly_score.tern` runs a trained latent-free detector: four BitLinear layers with
`ptrit` weights (packed trits, multiplication-free int8 × trit products into int64) and float64
per-row activation scales. `anomaly/check_tern.py` trains one, exports it, runs the program and
compares:

```
$ uv run --with scikit-learn python -m anomaly.check_tern          # digits, normal digit 0
digit0: 1674 samples, tern (interpreter) 0.27 s
max rel diff  tern vs numpy reference: 1.14e-15   tern vs MLX fp32: 2.63e-03 (median 1.0e-07)
AUROC  tern 0.9998   numpy 0.9998   MLX 0.9998
```

The tern scores equal the float64 numpy reference to rounding. They equal MLX's fp32 forward to
1e-7 in the median. A few samples differ by up to ~1e-2, where an fp32 vs float64 rounding moves
one int8 activation by a step. The AUROC is identical. `tests/test_anomaly.py` checks the program
against the reference on random models, interpreted, and compiled on Apple Silicon. **The
compiled test and `--compiled` were not run for this write-up**: the container is Linux x86, so
the interpreter path is the only one verified here.

## Online, self-improving detection (`anomaly/online.py`)

The offline study trains once on a clean normal set. Real deployments get a stream instead.
The data drifts, nobody labels it, and the detector should get better as it runs. The setup:

- **Stream.** The `synth` manifold made non-stationary: its output map rotates a quarter turn
  over the stream (gradual drift) and jumps by another quarter turn halfway through (an abrupt
  change to a different manifold). 24,000 samples arrive in batches of 32.
- **Detector.** The recommended hybrid: ternary wide layers with an fp32 bottleneck (`--float-layers 1 2`)
  for `bitnet` / `latentfree`, and all-fp32 for `float`. h = 128, settings from the offline
  defaults. Step sizes are constant: a stream has no end to anneal toward. Warm-up: 300 clean
  normal samples, 20 epochs.
- **Test-then-train.** Each batch is scored by the current model *before* any update that
  includes it (prequential evaluation). The detector flags samples above the (1 − flag rate)
  quantile of the last 1000 scores: an adaptive threshold, no labels. It then takes 4
  optimizer steps on minibatches of 128 drawn from a FIFO replay buffer (2048 samples, so old
  data ages out with the drift).
- **Update policy:** what enters the buffer.
  - `static`: nothing; the warmed-up model stays frozen (the baseline).
  - `all`: every sample (naive online learning).
  - `self`: only samples the detector did *not* flag (self-training on its own decisions).
  - `oracle`: only true normals, an upper bound that needs labels nobody has.
- **Anomalies.**
  - `rare`: 3% of samples, the `synth` kind. Each is a different off-manifold point, so they
    are diverse and can't be learned. Flag rate 5%.
  - `fault8` / `fault20`: a recurring, learnable failure: four fixed sensors stuck near one value,
    in 8% / 20% of samples. Flag rate 10% / 25%.

3 seeds each; ± is the sd over seeds.

```sh
uv run python -m anomaly.online --tag rare --kind shuffle --anom-rate 0.03 --flag-rate 0.05 --plot
uv run python -m anomaly.online --tag fault8 --kind fault --anom-rate 0.08 --flag-rate 0.1 --plot
uv run python -m anomaly.online --tag fault20 --kind fault --anom-rate 0.2 --flag-rate 0.25 --plot   # ~10 min each, CPU
```

**Prequential AUROC over the whole stream**

| scenario | method | static | all | self | oracle |
|---|---|---:|---:|---:|---:|
| rare 3% | float | 0.476 ± 0.008 | **0.929 ± 0.002** | 0.922 ± 0.001 | 0.928 ± 0.001 |
| | bitnet | 0.465 ± 0.004 | **0.886 ± 0.005** | 0.880 ± 0.006 | 0.884 ± 0.004 |
| | latentfree | 0.469 ± 0.004 | **0.878 ± 0.010** | 0.872 ± 0.007 | 0.874 ± 0.008 |
| fault 8% | float | 0.591 ± 0.009 | 0.916 ± 0.001 | 0.910 ± 0.003 | 0.925 ± 0.002 |
| | bitnet | 0.589 ± 0.008 | 0.880 ± 0.002 | 0.876 ± 0.001 | 0.895 ± 0.001 |
| | latentfree | 0.596 ± 0.011 | 0.879 ± 0.001 | 0.877 ± 0.003 | 0.893 ± 0.003 |
| fault 20% | float | 0.593 ± 0.004 | 0.878 ± 0.004 | **0.889 ± 0.003** | 0.918 ± 0.001 |
| | bitnet | 0.592 ± 0.004 | 0.837 ± 0.009 | **0.850 ± 0.004** | 0.883 ± 0.002 |
| | latentfree | 0.599 ± 0.007 | 0.833 ± 0.001 | **0.852 ± 0.003** | 0.885 ± 0.001 |

**By phase (latentfree; AUROC per window of 2000 samples), flags and training contamination**

| scenario | policy | first | pre-change | post-change | last | precision | recall | anomalies trained on |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| rare 3% | static | 0.834 | 0.457 | 0.186 | 0.231 | 0.02 | 0.03 | 0% |
| | all | 0.861 | 0.951 | 0.530 | 0.961 | 0.23 | 0.36 | 3.1% |
| | self | 0.857 | 0.949 | 0.486 | 0.964 | 0.22 | 0.35 | 2.1% |
| fault 20% | static | 0.921 | 0.768 | 0.498 | 0.546 | 0.36 | 0.48 | 0% |
| | all | 0.887 | 0.898 | 0.589 | 0.891 | 0.55 | 0.65 | 19.9% |
| | self | 0.909 | 0.932 | 0.541 | 0.936 | 0.59 | 0.70 | 7.8% |
| | oracle | 0.925 | 0.955 | 0.634 | 0.941 | 0.63 | 0.76 | 0% |

All 36 cells per scenario, for every method, are printed by the run and saved in
`runs/anomaly/online_<tag>.json`. The plot (`online_<tag>.png`) shows the windowed AUROC over
time, one panel per method.

What it shows:

1. **Self-improvement is what makes a detector usable under drift.** The frozen model decays as the
   manifold rotates and collapses at the abrupt change. It ends at 0.23, *below* chance: the same
   effect as `ptq` above, where a model that no longer reconstructs ranks by ‖x‖². Every
   updating policy recovers within ~4000 samples after the change and ends at 0.96–0.998
   (rare). That holds for the ternary hybrids as for float.
2. **With rare, diverse anomalies, training on everything is fine.** `all` ≈ `self` ≈ `oracle`,
   within 0.007. The model can't learn to reconstruct anomalies that are each different, so 3%
   contamination does no harm. The filter still drops contamination from 3.1% to 0.8–2.1%.
3. **With a recurring fault, naive online learning learns the fault as normal, and
   self-training resists it.** At 20% faults, `all` trains on 19.9% anomalies and falls 0.04–0.05
   below the oracle. `self` cuts that to 5.5–7.8% and recovers 27–37% of the gap over the whole
   stream. For latentfree, the last window is 0.891 for `all`, 0.936 for `self` and 0.941 for
   the oracle. At 8% faults the effect is small: `self` cuts contamination to 2–3%, but its
   overall AUROC is within 0.006 of `all`, slightly below.
4. **The price of self-training is slower recovery from an abrupt change.** In every scenario
   and method, `self` has the lowest post-change window of the updating policies (e.g. 0.486 vs
   0.530 for `all`). Right after a change, the most-changed samples have the highest scores,
   and those are exactly the ones it refuses to learn from. One fix to try: when the flag rate
   jumps far above its target, treat it as a change and accept everything for a while.
5. **Ternary vs float online.** Float is best throughout, and the ternary hybrids trail it by
   0.03–0.05. Latent-free and BitNet are tied (within 0.01 everywhere), and latent-free
   holds less training state: 8.45 B per weight against 12 for AdamW. That matters most for
   on-device learning; with the trit storage of `phase2/fused.py` it would be ~2 B. A stream
   pass of 24,000 samples with 4 updates per batch takes ~14 s (float) to ~18 s (latentfree)
   here, on CPU.

Not done yet: the online update itself in tern (the integer trit update of
`examples/trit_update.tern` driving the detector of `examples/anomaly_score.tern`), a
change-detection guard for point 4, and a real-data stream.

## Conclusions

1. On easy (near-linear) anomaly benchmarks, ternary-trained detectors match float at 1/20 of the
   size, but so does PCA. The saving is real, and the task does not stress it.
2. On a task that needs nonlinearity, all-ternary small autoencoders lose ~0.1 AUROC and land at
   PCA level. Width recovers most of the loss, but float still wins at an equal deployed size.
3. The loss sits in the narrow bottleneck. Ternary wide layers with an fp32 bottleneck are within
   0.01 AUROC of float, at 1/6 of the size.
4. Post-hoc ternarization fails badly on small detectors (below chance on synth), so
   ternary-aware training is necessary.
5. Latent-free vs BitNet is a wash here, within seed noise, either way depending on the setup.
6. Online, the detector must keep learning: a frozen one falls below chance under drift. Self-training
   on its own unflagged samples guards against recurring anomalies being learned as normal, at the cost
   of slower recovery after an abrupt change.

## Caveats and next steps

- Hyperparameters were picked on one split and one seed per (task, width). The grids are small,
  and the float lr pick is noisy: 1e-3 in one run, 3e-3 in another.
- The digits here are the 8×8 scikit-learn set, not MNIST. MNIST was not reachable from the
  container. On the Mac, with `data/mnist/` present:
  `uv run python -m anomaly.run --tasks mnist --hidden 128 512`.
- The ablation and width sweep are on `synth` only. Next steps: the fp32-bottleneck hybrid on
  MNIST, an equal-size sweep of the hybrid against float, and an integer-only scorer (`inorm` /
  `irescale`-style fixed point instead of float64 activation scales) for float-free deployment.

## Reproduce

```sh
uv run --with scikit-learn python -m anomaly.run --tasks synth cancer digits --tag main      # ~3 min CPU
uv run python -m anomaly.run --tasks synth --hidden 32 512 --methods pca float bitnet latentfree
uv run python -m anomaly.run --tasks synth --epochs 240 --methods float bitnet latentfree
uv run python -m anomaly.run --tasks synth --methods bitnet latentfree --float-layers 1 2
uv run python -m anomaly.run --tasks synth --methods bitnet latentfree --float-layers 0 3
uv run --with scikit-learn python -m anomaly.check_tern [--compiled]
```

Outputs go to `runs/anomaly/*.json` (git-ignored). On Linux, MLX needs `uv pip install mlx-cpu`.
