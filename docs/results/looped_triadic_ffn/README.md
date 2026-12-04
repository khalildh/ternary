# Recorded integer CPU FFN comparison

[Protocol and limitations](../../looped_triadic_ffn.md). All seeds are included; values are mean ± sample standard deviation across seeds, not confidence intervals.

`current` is also `loop1`, verified bit-for-bit in the tests. Lower loss is better; higher accuracy is better.

## Text

| Variant | Loss (nats) | Accuracy (%) | Training (s) | Forward batch (ms) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| current | 1.762 ± 0.033 | 47.72 ± 1.21 | 33.66 ± 9.65 | 3.12 ± 0.34 | 89.96 ± 1.05 |
| loop2 | 1.775 ± 0.008 | 47.51 ± 0.28 | 33.00 ± 4.09 | 3.88 ± 0.71 | 91.45 ± 0.57 |
| wide2 | 1.751 ± 0.022 | 48.11 ± 1.02 | 34.69 ± 5.73 | 2.89 ± 0.08 | 91.96 ± 3.01 |
| loop4 | 1.770 ± 0.011 | 48.03 ± 0.75 | 49.14 ± 7.53 | 4.45 ± 0.38 | 91.92 ± 4.03 |
| wide4 | 1.751 ± 0.029 | 47.47 ± 1.89 | 45.24 ± 7.81 | 3.82 ± 0.56 | 107.89 ± 3.75 |

Paired final-loss differences (`loop − control`; negative favors looping):

| Comparison | Mean difference (nats) | Per-seed differences |
| --- | ---: | --- |
| loop2 − current | 0.01278 ± 0.03885 | +0.03974, -0.03175, +0.03036 |
| loop4 − current | 0.00820 ± 0.03355 | +0.02522, -0.03044, +0.02984 |
| loop2 − wide2 | 0.02448 ± 0.02928 | +0.01400, +0.00189, +0.05756 |
| loop4 − wide4 | 0.01973 ± 0.02145 | +0.04310, +0.00093, +0.01516 |

## Boolean

| Variant | Loss (nats) | Accuracy (%) | Training (s) | Forward batch (ms) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| current | 0.693 ± 0.000 | 50.00 ± 0.00 | 103.11 ± 3.51 | 5.86 ± 0.50 | 70.57 ± 3.34 |
| loop2 | 0.646 ± 0.041 | 60.68 ± 9.25 | 124.06 ± 16.79 | 7.06 ± 1.12 | 73.05 ± 2.60 |
| wide2 | 0.673 ± 0.035 | 54.95 ± 8.57 | 121.88 ± 6.82 | 6.42 ± 0.65 | 71.97 ± 4.39 |
| loop4 | 0.665 ± 0.049 | 55.47 ± 9.47 | 159.54 ± 4.85 | 10.10 ± 1.64 | 79.17 ± 3.55 |
| wide4 | 0.668 ± 0.044 | 55.73 ± 9.92 | 123.11 ± 15.91 | 6.16 ± 0.83 | 85.56 ± 2.97 |

Paired final-loss differences (`loop − control`; negative favors looping):

| Comparison | Mean difference (nats) | Per-seed differences |
| --- | ---: | --- |
| loop2 − current | -0.04780 ± 0.04151 | +0.00010, -0.07022, -0.07328 |
| loop4 − current | -0.02858 ± 0.04941 | +0.00009, -0.08563, -0.00019 |
| loop2 − wide2 | -0.02762 ± 0.03745 | -0.00004, -0.07026, -0.01256 |
| loop4 − wide4 | -0.00338 ± 0.08066 | +0.07571, -0.08553, -0.00032 |

A post-run diagnostic fits a root-operator-only majority predictor on the training split (ignoring variable values and all subexpressions). It scores 67.19% on the test split and 66.02% at depth 4. Using its training-label frequencies as probabilities gives losses of 0.6115 and 0.6205 nats, respectively. Thus exceeding the 50% constant-answer baseline alone does not demonstrate Boolean evaluation. This diagnostic does not alter any model or choose a checkpoint.


| Variant | Depth 1 accuracy (%) | Depth 2 | Depth 3 | Unseen depth 4 | Depth 4 loss (nats) |
| --- | ---: | ---: | ---: | ---: | ---: |
| current | 50.00 ± 0.00 | 50.00 ± 0.00 | 50.00 ± 0.00 | 50.00 ± 0.00 | 0.693 ± 0.000 |
| loop2 | 58.59 ± 7.93 | 58.59 ± 7.45 | 64.84 ± 13.00 | 54.17 ± 5.92 | 0.684 ± 0.012 |
| wide2 | 54.95 ± 8.57 | 54.43 ± 7.67 | 55.47 ± 9.47 | 44.40 ± 18.80 | 3.221 ± 4.373 |
| loop4 | 54.69 ± 8.12 | 53.39 ± 5.86 | 58.33 ± 14.43 | 51.04 ± 1.80 | 0.699 ± 0.010 |
| wide4 | 55.73 ± 9.92 | 51.82 ± 3.16 | 59.64 ± 16.69 | 53.65 ± 6.31 | 0.684 ± 0.017 |

## Parameters and recorded state

| Variant | Parameters | Parameter + optimizer arrays (MiB) | FFN forward MACs/token |
| --- | ---: | ---: | ---: |
| current | 21,600 | 0.340 | 9,216 |
| loop2 | 21,600 | 0.340 | 18,432 |
| wide2 | 30,784 | 0.480 | 18,400 |
| loop4 | 21,600 | 0.340 | 36,864 |
| wide4 | 49,344 | 0.764 | 36,960 |

State-array bytes exclude activations and object overhead; RSS includes the whole process. Wider conditions approximately match dense FFN forward MACs, not wall time. All runs use CPU integer forward, backward and optimizer arithmetic.

## Individual final scores

| Task | Variant | Seed | Loss (nats) | Accuracy (%) | Saturations (sat / sat_fwd / sat_g) |
| --- | --- | ---: | ---: | ---: | --- |
| text | current | 0 | 1.735694 | 48.82 | 0 / 0 / 0 |
| text | current | 1 | 1.798920 | 46.42 | 0 / 0 / 0 |
| text | current | 2 | 1.752182 | 47.91 | 0 / 0 / 0 |
| text | loop2 | 0 | 1.775438 | 47.51 | 0 / 0 / 0 |
| text | loop2 | 1 | 1.767169 | 47.79 | 0 / 0 / 0 |
| text | loop2 | 2 | 1.782541 | 47.23 | 0 / 0 / 0 |
| text | wide2 | 0 | 1.761440 | 47.71 | 0 / 0 / 0 |
| text | wide2 | 1 | 1.765282 | 47.36 | 0 / 0 / 0 |
| text | wide2 | 2 | 1.724981 | 49.27 | 0 / 0 / 0 |
| text | loop4 | 0 | 1.760910 | 48.88 | 1 / 0 / 0 |
| text | loop4 | 1 | 1.768477 | 47.80 | 0 / 0 / 0 |
| text | loop4 | 2 | 1.782020 | 47.42 | 0 / 0 / 0 |
| text | wide4 | 0 | 1.717811 | 49.57 | 0 / 0 / 0 |
| text | wide4 | 1 | 1.767547 | 45.92 | 0 / 0 / 0 |
| text | wide4 | 2 | 1.766857 | 46.92 | 0 / 0 / 0 |
| boolean | current | 0 | 0.693294 | 50.00 | 0 / 0 / 0 |
| boolean | current | 1 | 0.693438 | 50.00 | 0 / 0 / 0 |
| boolean | current | 2 | 0.693489 | 50.00 | 25 / 0 / 0 |
| boolean | loop2 | 0 | 0.693393 | 50.00 | 0 / 0 / 0 |
| boolean | loop2 | 1 | 0.623214 | 65.89 | 0 / 0 / 0 |
| boolean | loop2 | 2 | 0.620205 | 66.15 | 42 / 0 / 0 |
| boolean | wide2 | 0 | 0.693428 | 50.00 | 0 / 0 / 0 |
| boolean | wide2 | 1 | 0.693472 | 50.00 | 0 / 0 / 0 |
| boolean | wide2 | 2 | 0.632767 | 64.84 | 0 / 0 / 0 |
| boolean | loop4 | 0 | 0.693381 | 50.00 | 100 / 0 / 0 |
| boolean | loop4 | 1 | 0.607805 | 66.41 | 0 / 0 / 0 |
| boolean | loop4 | 2 | 0.693300 | 50.00 | 0 / 0 / 0 |
| boolean | wide4 | 0 | 0.617676 | 67.19 | 0 / 0 / 0 |
| boolean | wide4 | 1 | 0.693331 | 50.00 | 0 / 0 / 0 |
| boolean | wide4 | 2 | 0.693625 | 50.00 | 0 / 0 / 0 |

Each JSON contains initial scores, the full recorded loss history, dataset and batch hashes, final-state hash, residual diagnostics, platform and NumPy version. `source_sha256.json` identifies the implementation used. These are scratch-trained small-model measurements, not a full-model qualification or a tool benchmark.
