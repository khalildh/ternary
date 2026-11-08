# Linux rerun vs official Mac run

Box: Linux x86-64 container, Python 3.11.18, NumPy 2.4.3, SciPy 1.17.1 (isolated venv), one BLAS thread, sequential, same `run.sh` and source.
The Mac run is authoritative; this rerun is a separate reproducibility check. Differences are reported, not explained (cause unestablished).

`out/results.json`: 229 comparable leaves (timing/env leaves skipped: 26; present on one side only: 0); bit-identical: 217; differing: 12.

Numeric differences: 12; max abs 8.88e-16
Non-numeric differences (hashes/strings/flags): 0

Largest numeric differences:

| key | Mac | Linux | abs diff |
|---|---|---|---|
| `runs[1].replay.W_max_abs_change` | 0.928647 | 0.928647 | 8.88e-16 |
| `runs[1].no_replay.W_max_abs_change` | 0.956989 | 0.956989 | 6.66e-16 |
| `runs[2].no_replay.W_max_abs_change` | 1.11334 | 1.11334 | 6.66e-16 |
| `runs[2].replay.W_max_abs_change` | 1.23177 | 1.23177 | 6.66e-16 |
| `summary.no_replay.W_max_abs_change.min` | 0.956989 | 0.956989 | 6.66e-16 |
| `summary.replay.W_max_abs_change.max` | 1.23177 | 1.23177 | 6.66e-16 |
| `summary.no_replay.W_max_abs_change.mean` | 1.08054 | 1.08054 | 4.44e-16 |
| `summary.replay.W_max_abs_change.mean` | 1.00066 | 1.00066 | 4.44e-16 |
| `runs[0].no_replay.W_max_abs_change` | 1.17131 | 1.17131 | 2.22e-16 |
| `runs[0].replay.W_max_abs_change` | 0.841552 | 0.841552 | 2.22e-16 |
| `summary.no_replay.W_max_abs_change.max` | 1.17131 | 1.17131 | 2.22e-16 |
| `summary.replay.W_max_abs_change.min` | 0.841552 | 0.841552 | 2.22e-16 |

Linux tests: Ran 5 tests in 0.091s OK
