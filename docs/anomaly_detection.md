# Anomaly detection with ternary-weight models

Question: the project's ternary training methods are built for language models. How well do
they work for a different, common job, one-class anomaly detection? Here a model sees only
normal data during training, and anomalies are flagged at test time by reconstruction error.
Ternary detectors would be attractive on small devices: the weights take ~1.6 bits, and inference
needs no multiplications.

Code: `anomaly/` (`data.py` tasks, `model.py` autoencoder, `run.py` training / metrics / tables,
`check_tern.py` the tern cross-check), `examples/anomaly_score.tern`, `tests/test_anomaly.py`.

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
