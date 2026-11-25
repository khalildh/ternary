# Linux rerun vs official Mac run

Box: Linux x86-64 container, Python 3.11.18, NumPy 2.4.3, SciPy 1.17.1 (isolated venv), one BLAS thread, sequential, same `run.sh` and source.
The Mac run is authoritative; this rerun is a separate reproducibility check. Differences are reported, not explained (cause unestablished).

`out/results.json`: 406 comparable leaves (timing/env leaves skipped: 23; present on one side only: 0); bit-identical: 353; differing: 53.

Numeric differences: 47; max abs 4.44e-16
Non-numeric differences (hashes/strings/flags): 6

Largest numeric differences:

| key | Mac | Linux | abs diff |
|---|---|---|---|
| `runs[2].readout.after_wake.heldout.loss` | 1.2304 | 1.2304 | 4.44e-16 |
| `runs[2].readout.after_wake.new.loss` | 1.0865 | 1.0865 | 4.44e-16 |
| `runs[2].readout.commit_off.eval.heldout.loss` | 1.2304 | 1.2304 | 4.44e-16 |
| `runs[2].readout.commit_off.eval.new.loss` | 1.0865 | 1.0865 | 4.44e-16 |
| `runs[2].readout.reset_to_snapshot.eval.heldout.loss` | 1.2304 | 1.2304 | 4.44e-16 |
| `runs[2].readout.reset_to_snapshot.eval.new.loss` | 1.0865 | 1.0865 | 4.44e-16 |
| `runs[2].twolayer.after_sleep_commit_on.heldout.loss` | 1.16313 | 1.16313 | 4.44e-16 |
| `runs[2].twolayer.fresh_reload.eval.heldout.loss` | 1.16313 | 1.16313 | 4.44e-16 |
| `runs[0].readout.after_wake.heldout.loss` | 1.00061 | 1.00061 | 2.22e-16 |
| `runs[0].readout.commit_off.eval.heldout.loss` | 1.00061 | 1.00061 | 2.22e-16 |
| `runs[0].readout.reset_to_snapshot.eval.heldout.loss` | 1.00061 | 1.00061 | 2.22e-16 |
| `runs[0].twolayer.after_wake.heldout.loss` | 1.07589 | 1.07589 | 2.22e-16 |
| `runs[0].twolayer.commit_off.eval.heldout.loss` | 1.07589 | 1.07589 | 2.22e-16 |
| `runs[0].twolayer.reset_to_snapshot.eval.heldout.loss` | 1.07589 | 1.07589 | 2.22e-16 |
| `runs[1].readout.after_sleep_commit_on.heldout.loss` | 0.890762 | 0.890762 | 2.22e-16 |

Example non-numeric differences:

- `runs[0].readout.tensors.active_hashes_after_sleep.W`: Mac `4f6622e7c1eb26f4fddf` vs Linux `aaf41b9ddda011e09c42`
- `runs[0].readout.tensors.active_hashes_after_wake.W`: Mac `f86f662f38f076efe35a` vs Linux `33264bfb462cda6bceaa`
- `runs[1].readout.tensors.active_hashes_after_sleep.W`: Mac `f54afb165334cac906fe` vs Linux `a4429e1c1927cbac94d5`
- `runs[1].readout.tensors.active_hashes_after_wake.W`: Mac `979f806a766f6932d716` vs Linux `d72ca7993cf773509cde`
- `runs[2].readout.tensors.active_hashes_after_sleep.W`: Mac `73e1f734d005cb793b25` vs Linux `04114413d1603c364f8a`

Linux tests: Ran 6 tests in 0.048s OK
