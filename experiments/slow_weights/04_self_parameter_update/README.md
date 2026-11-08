# 04: Neural-computed updates written back into the ACTIVE predictor tensors

Stage 4 of 7. Each `SelfUpdatingModule` owns parameter tensors that its query path `predict(X)` uses directly. One step:
1. `parameter_read()` copies the active tensors into the stream.
2. A **protected** compiled residual-ReGLU graph proposes exact SGD updates.
3. `commit()` validates shape and finiteness, then calls `np.copyto` into the same array objects (ids and data pointers are verified). The commit does no arithmetic.

## External write boundary
The write is an explicit runtime action. A pure forward pass cannot mutate its own constants. The update graph is protected and never rewrites itself (constant hash).
This is a self-updating *predictor* with a fixed update engine, not a self-improving optimizer.

## Official Mac results (3 seeds; old/new accuracy)
| arm | readout old / new | two-layer old / new |
|---|---|---|
| after wake | 1.000 / 0.056 | 1.000 / 0.056 |
| after sleep, commit on | 1.000 / **1.000** | 1.000 / **1.000** |
| same schedule, commit OFF | 1.000 / 0.056 | 1.000 / 0.056 |
| reset to pre-sleep tensors | identical to after-wake (bitwise) | identical (bitwise) |
| fresh reload from checkpoint | identical to commit-on | identical |

A NaN proposal is rejected atomically. Held-out accuracy stays at chance. Both arms have 1,536 active parameters. Wall time 2.4 s.

## Validation (official)
- Proposal vs oracle: ≤1.1e-13. Commit is bitwise equal to the proposal, and the parameter objects are unchanged.
- 200-step active-tensor trajectory: ≤3.6e-15. The query-path prediction matches the graph prediction.
- The AST audit separates the neural evaluator from the read and commit ports. Tests: 6/6 OK.

## Limits
This is a mechanism demonstration: the learning numbers are those of SGD by construction. Synthetic recall only. Square hidden activation in the two-layer arm.
Shares verbatim helper files with stage 03 (self-contained PRs).

## Linux rerun (separate, not authoritative)
Linux rerun (matched NumPy/SciPy): every numeric result agrees within 4.4e-16. Some tensor hashes differ (float rounding). Linux wall time about 5 s.

## Scope labels (read first)
- **Synthetic toy data only.** Small, generated tasks. Nothing here was measured on real data, language models or the repository's models.
- **Not ternary, not a transformer, not tern.** CPU float64 Python/NumPy (plus SciPy sparse where noted). It doesn't import or change any repository code, and it makes no claim of general improvement or novelty.
- **Official results are the Mac run** in `official_mac/` (Apple Silicon arm64, macOS 26.1, Python 3.11.13, NumPy 2.4.3, SciPy 1.17.1, one BLAS thread, sequential). The Linux rerun in `linux_rerun/` is separate and never overwrites the Mac files. Its differences are reported in `linux_rerun/COMPARISON.md`, and their cause is not established.
- **Why Python and not tern:** this is a standalone NumPy research study, committed verbatim so the official run can be reproduced exactly (CLAUDE.md asks new code to be tern where possible; this is a recorded experiment, not new tooling).

## Reproduce
```sh
cd experiments/slow_weights/04_self_parameter_update
python3.11 -m venv /tmp/venv && /tmp/venv/bin/pip install -r requirements.txt
PY=/tmp/venv/bin/python sh run.sh      # tests + experiment (+ pilot/validation/summary where present), single-threaded
```
`run.sh` defaults to `PY=/opt/homebrew/bin/python3.11` (the official Mac interpreter). Set `PY` elsewhere. It writes
`out/`, `pilot_out/`, `*_output.txt` and `time.txt` inside this folder, and those are git-ignored. Tests alone: `$PY -m unittest -v test_self_update`.

## Files
- `compile_graphs.py`
- `evaluator.py`
- `experiment.py`
- `graphlib.py`
- `module.py`
- `oracle.py`
- `summarize.py`
- `test_self_update.py`
- `validate.py`
- `run.sh`
- `README_original_run.md`: the README written during the official run (verbatim)
- `official_mac/`: authoritative results, logs, pilot data and original checksums
- `linux_rerun/`: separate Linux reproduction plus `COMPARISON.md`

## Provenance
- Source files are byte-identical to the official Mac run. `official_mac/MAC_ORIGINAL_SHA256.txt` lists the sha256 of every original file in the stage folder, including generated `.npz`/`.npy` checkpoints that are **not** committed (`run.sh` regenerates them).
- Committed logs and JSON have only two redactions: the absolute Mac folder path became `<mac_run_root>`, and the hostname became `<mac-host-redacted>`. `official_mac/REDACTIONS.txt` lists the files where these changed the bytes.
- The Mac originals were checksummed before and after packaging and are unchanged.

## Series
The 7 stages under `experiments/slow_weights/` were opened as independent PRs: 01 manual NumPy (not compiled), 02 compiled readout rule, 03 compiled two-layer rule, 04 self-parameter update, 05 self-rule gains, 06 general full-matrix rule, 07 SPD rule.
