# Linux rerun vs official Mac run

Box: Linux x86-64 container, Python 3.11.18, NumPy 2.4.3, SciPy 1.17.1 (isolated venv), one BLAS thread, sequential, same `run.sh` and source.
The Mac run is authoritative; this rerun is a separate reproducibility check. Differences are reported, not explained (cause unestablished).

`out/results.json`: 447 comparable leaves (timing/env leaves skipped: 50; present on one side only: 0); bit-identical: 403; differing: 44.

Numeric differences: 24; max abs 3.78e-11
Non-numeric differences (hashes/strings/flags): 20

Largest numeric differences:

| key | Mac | Linux | abs diff |
|---|---|---|---|
| `grad_check.mlp.max_abs_err` | 2.33745e-10 | 1.95904e-10 | 3.78e-11 |
| `runs[1].readout.no_replay.sleep_loss_first_last[0]` | 3.99044 | 3.99044 | 8.88e-16 |
| `runs[0].mlp.replay.sleep_loss_first_last[0]` | 2.46206 | 2.46206 | 4.44e-16 |
| `runs[0].readout.replay.sleep_loss_first_last[0]` | 2.32234 | 2.32234 | 4.44e-16 |
| `runs[1].mlp.replay.sleep_loss_first_last[0]` | 2.28062 | 2.28062 | 4.44e-16 |
| `runs[1].readout.replay.sleep_loss_first_last[0]` | 2.09338 | 2.09338 | 4.44e-16 |
| `runs[3].readout.replay.sleep_loss_first_last[0]` | 2.42601 | 2.42601 | 4.44e-16 |
| `runs[0].readout.wake_loss_first_last[1]` | 0.627967 | 0.627967 | 1.11e-16 |
| `runs[2].readout.wake_loss_first_last[1]` | 0.689989 | 0.689989 | 1.11e-16 |
| `runs[4].readout.wake_loss_first_last[1]` | 0.635276 | 0.635276 | 1.11e-16 |
| `grad_check.readout.max_rel_err` | 5.61305e-09 | 5.61305e-09 | 7.31e-17 |
| `runs[2].readout.no_replay.sleep_loss_first_last[1]` | 0.31542 | 0.31542 | 5.55e-17 |
| `runs[1].mlp.no_replay.sleep_loss_first_last[1]` | 0.00596344 | 0.00596344 | 6.94e-18 |
| `runs[0].mlp.replay.sleep_loss_first_last[1]` | 0.016473 | 0.016473 | 3.47e-18 |
| `runs[1].mlp.replay.sleep_loss_first_last[1]` | 0.0184539 | 0.0184539 | 3.47e-18 |

Example non-numeric differences:

- `runs[0].mlp.no_replay.checkpoint.state_sha256`: Mac `d0c1b7e7d47564d38548` vs Linux `88fed78caeee8bb3e880`
- `runs[0].mlp.replay.checkpoint.state_sha256`: Mac `d0887cb247c0b58f391e` vs Linux `39dad843378c1c61dfe3`
- `runs[0].readout.no_replay.checkpoint.state_sha256`: Mac `751511c017d24daae19b` vs Linux `228c42ba51a0f489edae`
- `runs[0].readout.replay.checkpoint.state_sha256`: Mac `4d2b93102e183014015a` vs Linux `ecb489986b8801c3878f`
- `runs[1].mlp.no_replay.checkpoint.state_sha256`: Mac `38ee9510fccb521c529d` vs Linux `ee369f69b792f2a291fc`

Linux tests: Ran 6 tests in 0.093s OK
