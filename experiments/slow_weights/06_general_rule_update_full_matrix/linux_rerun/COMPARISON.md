# Linux rerun vs official Mac run

Box: Linux x86-64 container, Python 3.11.18, NumPy 2.4.3, SciPy 1.17.1 (isolated venv), one BLAS thread, sequential, same `run.sh` and source.
The Mac run is authoritative; this rerun is a separate reproducibility check. Differences are reported, not explained (cause unestablished).

`out/results.json`: 2723 comparable leaves (timing/env leaves skipped: 15; present on one side only: 0); bit-identical: 710; differing: 2013.

Numeric differences: 2013; max abs 0.865
Non-numeric differences (hashes/strings/flags): 0

Largest numeric differences:

| key | Mac | Linux | abs diff |
|---|---|---|---|
| `runs[4].eval.ood_rotation.full_meta_frozen.100.p90_log10` | -0.149748 | -1.01478 | 0.865 |
| `runs[1].eval.matched.full_meta_frozen.50.p90_log10` | -0.0649677 | -0.903147 | 0.838 |
| `runs[2].eval.ood_spectrum.full_meta_frozen.100.p90_log10` | -0.904817 | -0.104383 | 0.8 |
| `runs[4].eval.ood_rotation.full_meta_frozen.50.p90_log10` | 0.958346 | 0.18748 | 0.771 |
| `runs[4].eval.ood_rotation.full_meta_online.100.p90_log10` | -0.446316 | -1.16748 | 0.721 |
| `runs[1].eval.matched.full_meta_online.50.p90_log10` | -0.115166 | -0.74765 | 0.632 |
| `runs[1].eval.ood_rotation.full_meta_frozen.50.p90_log10` | 0.35943 | -0.23548 | 0.595 |
| `runs[0].eval.ood_spectrum.full_meta_online.50.p90_log10` | -0.115468 | -0.690453 | 0.575 |
| `runs[2].eval.ood_rotation.full_meta_frozen.100.p90_log10` | -0.744565 | -0.172709 | 0.572 |
| `runs[3].eval.matched.full_meta_online.100.p90_log10` | -1.20327 | -0.639069 | 0.564 |
| `runs[3].eval.matched.full_meta_online.25.p90_log10` | 0.697355 | 0.156061 | 0.541 |
| `runs[1].eval.matched.full_meta_online.10.p90_log10` | 1.14615 | 0.618822 | 0.527 |
| `runs[1].eval.ood_rotation.full_meta_frozen.100.median_log10` | -1.00782 | -1.5285 | 0.521 |
| `runs[2].eval.ood_spectrum.full_meta_online.10.p90_log10` | 0.98092 | 0.463398 | 0.518 |
| `runs[3].eval.ood_rotation.full_meta_frozen.25.p90_log10` | 0.615816 | 0.0989293 | 0.517 |

## Headline metric (mean log10 test MSE at step 50, mean over seeds)

| condition | arm | Mac | Linux |
|---|---|---|---|
| matched | scalar_best_tuned | -1.017 | -1.017 |
| matched | scalar_best_data2x | -1.748 | -1.748 |
| matched | full_meta_frozen | -1.153 | -1.163 |
| matched | full_meta_offdiag_ablated | -1.236 | -1.235 |
| matched | diag_meta_frozen | -1.050 | -1.050 |
| ood_rotation | scalar_best_tuned | -1.100 | -1.100 |
| ood_rotation | scalar_best_data2x | -1.810 | -1.810 |
| ood_rotation | full_meta_frozen | -0.766 | -0.872 |
| ood_rotation | full_meta_offdiag_ablated | -1.002 | -1.005 |
| ood_rotation | diag_meta_frozen | -0.939 | -0.939 |
| ood_spectrum | scalar_best_tuned | -1.036 | -1.036 |
| ood_spectrum | scalar_best_data2x | -1.727 | -1.727 |
| ood_spectrum | full_meta_frozen | -0.944 | -0.984 |
| ood_spectrum | full_meta_offdiag_ablated | -1.075 | -1.062 |
| ood_spectrum | diag_meta_frozen | -0.954 | -0.954 |

Pilot `selected`: Mac `{"beta": 0.3, "dmax": 0.002, "mean_log10_mse_at_50": -1.39458296743497, "diverged": 0}`; Linux `{"beta": 0.1, "dmax": 0.002, "mean_log10_mse_at_50": -1.374078335089847, "diverged": 0}`

Linux tests: Ran 4 tests in 0.067s OK
