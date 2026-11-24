# Linux rerun vs official Mac run

Box: Linux x86-64 container, Python 3.11.18, NumPy 2.4.3, SciPy 1.17.1 (isolated venv), one BLAS thread, sequential, same `run.sh` and source.
The Mac run is authoritative; this rerun is a separate reproducibility check. Differences are reported, not explained (cause unestablished).

`out/results.json`: 1014 comparable leaves (timing/env leaves skipped: 65; present on one side only: 0); bit-identical: 982; differing: 32.

Numeric differences: 32; max abs 2.22e-16
Non-numeric differences (hashes/strings/flags): 0

Largest numeric differences:

| key | Mac | Linux | abs diff |
|---|---|---|---|
| `runs[0].readout.cycles[2].lr0_replay.sleep_loss_first100` | 0.62351 | 0.62351 | 2.22e-16 |
| `runs[0].readout.cycles[0].lr0_replay.sleep_loss_last100` | 0.581767 | 0.581767 | 1.11e-16 |
| `runs[0].readout.cycles[1].lr0_replay.sleep_loss_first100` | 0.639195 | 0.639195 | 1.11e-16 |
| `runs[1].readout.cycles[0].lr0_replay.sleep_loss_last100` | 0.567083 | 0.567083 | 1.11e-16 |
| `runs[1].readout.cycles[1].lr0_replay.sleep_loss_first100` | 0.598273 | 0.598273 | 1.11e-16 |
| `runs[1].readout.cycles[2].lr0_replay.sleep_loss_last100` | 0.70122 | 0.70122 | 1.11e-16 |
| `runs[2].readout.cycles[0].lr0_replay.sleep_loss_first100` | 0.50341 | 0.50341 | 1.11e-16 |
| `runs[2].readout.cycles[2].lr0_replay.sleep_loss_first100` | 0.613025 | 0.613025 | 1.11e-16 |
| `runs[2].readout.cycles[2].replay.sleep_loss_first100` | 0.291628 | 0.291628 | 1.11e-16 |
| `runs[1].readout.cycles[2].no_replay.sleep_loss_first100` | 0.252784 | 0.252784 | 5.55e-17 |
| `runs[2].readout.cycles[0].no_replay.sleep_loss_first100` | 0.270481 | 0.270481 | 5.55e-17 |
| `runs[2].readout.cycles[0].replay.sleep_loss_first100` | 0.261716 | 0.261716 | 5.55e-17 |
| `runs[0].readout.cycles[1].replay.sleep_loss_first100` | 0.217815 | 0.217815 | 2.78e-17 |
| `runs[1].readout.cycles[0].no_replay.sleep_loss_first100` | 0.242648 | 0.242648 | 2.78e-17 |
| `runs[1].readout.cycles[2].replay.sleep_loss_last100` | 0.065267 | 0.065267 | 2.78e-17 |

Linux tests: Ran 6 tests in 0.050s OK
