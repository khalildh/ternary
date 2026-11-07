# Linux rerun vs official Mac run

Box: Linux x86-64 container, Python 3.11.18, NumPy 2.4.3, SciPy 1.17.1 (isolated venv), one BLAS thread, sequential, same `run.sh` and source.
The Mac run is authoritative; this rerun is a separate reproducibility check. Differences are reported, not explained (cause unestablished).

`out/results.json`: 3146 comparable leaves (timing/env leaves skipped: 20; present on one side only: 0); bit-identical: 884; differing: 2262.

Numeric differences: 2262; max abs 0.942
Non-numeric differences (hashes/strings/flags): 0

Largest numeric differences:

| key | Mac | Linux | abs diff |
|---|---|---|---|
| `runs[2].eval.ood_rotation.general_meta_frozen.200.p90` | -1.57017 | -0.628019 | 0.942 |
| `runs[2].eval.ood_rotation.general_meta_frozen_spdhyper.200.p90` | -1.57017 | -0.628019 | 0.942 |
| `runs[2].meta_general.last10` | -2.0759 | -1.15763 | 0.918 |
| `runs[2].meta_general_spdhyper.last10` | -2.0759 | -1.15763 | 0.918 |
| `runs[4].eval.ood_rotation.general_meta_frozen.100.p90` | -0.471352 | -1.34958 | 0.878 |
| `runs[4].eval.ood_rotation.general_meta_frozen_spdhyper.100.p90` | -0.471352 | -1.34958 | 0.878 |
| `runs[4].eval.ood_rotation.general_meta_frozen.50.p90` | 0.519017 | -0.312504 | 0.832 |
| `runs[4].eval.ood_rotation.general_meta_frozen_spdhyper.50.p90` | 0.519017 | -0.312504 | 0.832 |
| `runs[2].eval.ood_spectrum.general_meta_frozen.200.p90` | -1.64575 | -0.867194 | 0.779 |
| `runs[2].eval.ood_spectrum.general_meta_frozen_spdhyper.200.p90` | -1.64575 | -0.867194 | 0.779 |
| `runs[1].eval.ood_rotation.general_meta_frozen.100.p90` | 0.0698263 | -0.655776 | 0.726 |
| `runs[1].eval.ood_rotation.general_meta_frozen_spdhyper.100.p90` | 0.0698263 | -0.655776 | 0.726 |
| `runs[3].eval.matched.general_meta_frozen.200.p90` | -1.93633 | -1.28628 | 0.65 |
| `runs[3].eval.matched.general_meta_frozen_spdhyper.200.p90` | -1.93633 | -1.28628 | 0.65 |
| `runs[4].eval.ood_rotation.general_meta_frozen.200.p90` | -1.18288 | -1.80424 | 0.621 |

Pilot selection: Mac {'beta': 0.3, 'dmax': 0.002, 'bmax': 1.0, 'eps': 0.01, 'b0': 0.2} vs Linux {'beta': 0.3, 'dmax': 0.002, 'bmax': 1.0, 'eps': 0.01, 'b0': 0.2}

## Headline metric (log10 test MSE at 200 labels, mean over seeds)

| condition | arm | Mac | Linux |
|---|---|---|---|
| matched | spd_meta_frozen | -2.457 | -2.457 |
| matched | general_meta_frozen | -2.293 | -2.251 |
| matched | nlms_tuned | -2.210 | -2.210 |
| matched | scalar_sgd_tuned | -2.145 | -2.145 |
| matched | spd_offdiag_ablated_frozen | -2.313 | -2.313 |
| ood_rotation | spd_meta_frozen | -1.990 | -1.990 |
| ood_rotation | general_meta_frozen | -1.925 | -1.978 |
| ood_rotation | nlms_tuned | -2.176 | -2.176 |
| ood_rotation | scalar_sgd_tuned | -2.144 | -2.144 |
| ood_rotation | spd_offdiag_ablated_frozen | -2.257 | -2.257 |
| ood_spectrum | spd_meta_frozen | -2.197 | -2.197 |
| ood_spectrum | general_meta_frozen | -2.179 | -2.139 |
| ood_spectrum | nlms_tuned | -2.248 | -2.248 |
| ood_spectrum | scalar_sgd_tuned | -2.157 | -2.157 |
| ood_spectrum | spd_offdiag_ablated_frozen | -2.248 | -2.248 |

Pilot `selected`: Mac `{"beta": 0.3, "dmax": 0.002, "mean_log10_mse_at_100_labels": -2.213724831685678, "diverged_tasks": 0, "diverged_meta_episodes": 0}`; Linux `{"beta": 0.3, "dmax": 0.002, "mean_log10_mse_at_100_labels": -2.2137248113448043, "diverged_tasks": 0, "diverged_meta_episodes": 0}`

Linux tests: Ran 5 tests in 0.093s OK
