# 01: Manual NumPy slow-weight sleep consolidation (NON-compiled baseline)

Stage 1 of 7 in a standalone study of learning rules computed by fixed programs and circuits. **Nothing in this stage is compiled into
weights.** A fixed, immutable Python program `step(theta, state, x, y) -> (logits, new_state)` takes a mutable slow-weight state as
input and returns the updated state, using exact softmax-cross-entropy gradients written by hand in NumPy (no autograd).
The later stages (02-07) move this arithmetic into fixed neural circuits.

## Mechanism and boundary
- `theta` (fixed): key codes, a random ReLU encoder and hyperparameters. The arrays are read-only and SHA-256 hashed before and after.
- State (mutable, returned by `step`): a readout `W2,b2` (8,224 params) or a two-layer MLP `W1,b1,W2,b2` (24,864 params).
- External writes: the runner stores the returned state. A verified fast episodic store and the replay schedule live outside `step`.

## Official Mac results (5 seeds 0-4, mean [min, max]; accuracy with the fast store removed)
| model | sleep mode | old acc | new acc | held-out acc | forgetting of old |
|---|---|---|---|---|---|
| readout | replay | 0.984 [0.98, 0.99] | 0.944 [0.90, 0.98] | 0.013 | 0.010 [0.00, 0.02] |
| readout | no replay | 0.642 [0.52, 0.72] | 1.000 | 0.027 | **0.352** [0.28, 0.47] |
| MLP | replay | 1.000 | 1.000 | 0.013 | 0.000 |
| MLP | no replay | 0.920 [0.855, 0.97] | 1.000 | 0.020 | 0.080 [0.03, 0.145] |

Chance is 1/32 = 0.031. Held-out accuracy stays at chance, so the gains are **recall of trained facts, not generalization**. Wall time 2.9 s.

## Budgets
Same data, initialization, steps (wake 2,000, sleep 600, batch 32), learning rate and RNG for every condition. Hyperparameters were set once and not tuned.
**Parameters are not matched**: the MLP has about 3x the mutable parameters of the readout.

## Tests and checks (official: 6/6 OK)
The hand-written gradients match central finite differences (max relative error 6.6e-8). `step` is pure and `theta` is immutable. Checkpoints round-trip.
The fast store rejects unverified entries. Both models are identical at init. A seed-0 rerun reproduces the run deterministically.

## Limitations
This is the manual-gradient baseline the later stages replace. The update arithmetic costs ordinary compute ("forward" does not make it free). Toy scale, synthetic facts.

## Linux rerun (separate, not authoritative)
Linux rerun (matched NumPy): every numeric result agrees within 3.8e-11 and all accuracies are identical. Only the checkpoint sha256 values differ (float rounding). Linux wall time about 5 s.

## Scope labels (read first)
- **Synthetic toy data only.** Small, generated tasks. Nothing here was measured on real data, language models or the repository's models.
- **Not ternary, not a transformer, not tern.** CPU float64 Python/NumPy (plus SciPy sparse where noted). It doesn't import or change any repository code, and it makes no claim of general improvement or novelty.
- **Official results are the Mac run** in `official_mac/` (Apple Silicon arm64, macOS 26.1, Python 3.11.13, NumPy 2.4.3, SciPy 1.17.1, one BLAS thread, sequential). The Linux rerun in `linux_rerun/` is separate and never overwrites the Mac files. Its differences are reported in `linux_rerun/COMPARISON.md`, and their cause is not established.
- **Why Python and not tern:** this is a standalone NumPy research study, committed verbatim so the official run can be reproduced exactly (CLAUDE.md asks new code to be tern where possible; this is a recorded experiment, not new tooling).

## Reproduce
```sh
cd experiments/slow_weights/01_manual_numpy_sleep_consolidation
python3.11 -m venv /tmp/venv && /tmp/venv/bin/pip install -r requirements.txt
PY=/tmp/venv/bin/python sh run.sh      # tests + experiment (+ pilot/validation/summary where present), single-threaded
```
`run.sh` defaults to `PY=/opt/homebrew/bin/python3.11` (the official Mac interpreter). Set `PY` elsewhere. It writes
`out/`, `pilot_out/`, `*_output.txt` and `time.txt` inside this folder, and those are git-ignored. Tests alone: `$PY -m unittest -v test_slowweights`.

## Files
- `slowweights.py`
- `test_slowweights.py`
- `run.sh`
- `official_mac/`: authoritative results, logs, pilot data and original checksums
- `linux_rerun/`: separate Linux reproduction plus `COMPARISON.md`

## Provenance
- Source files are byte-identical to the official Mac run. `official_mac/MAC_ORIGINAL_SHA256.txt` lists the sha256 of every original file in the stage folder, including generated `.npz`/`.npy` checkpoints that are **not** committed (`run.sh` regenerates them).
- Committed logs and JSON have only two redactions: the absolute Mac folder path became `<mac_run_root>`, and the hostname became `<mac-host-redacted>`. `official_mac/REDACTIONS.txt` lists the files where these changed the bytes.
- The Mac originals were checksummed before and after packaging and are unchanged.

## Series
The 7 stages under `experiments/slow_weights/` were opened as independent PRs: 01 manual NumPy (not compiled), 02 compiled readout rule, 03 compiled two-layer rule, 04 self-parameter update, 05 self-rule gains, 06 general full-matrix rule, 07 SPD rule.
