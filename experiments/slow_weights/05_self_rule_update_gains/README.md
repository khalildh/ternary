# 05: Update circuit rewriting its own learning-rule weights (8 per-coordinate gains)

Stage 5 of 7. One composite residual-ReGLU circuit (11 blocks). Its **active rule tensor `A`** (8 gains) is stored once and is literally
the `Vm.data` of two blocks: one reads `A` into the stream and one applies `w ← w − A⊙g`. A **fixed, protected meta rule** (a one-step validation
hypergradient with bounded step and range clips, all built from ReLU and product rows) proposes `A'`. The runtime validates it, then calls `np.copyto(A, A')`,
so the next call uses the new rule.

## External writes and fixed parts
Per step there are exactly two writes, both copy-only: learner `w` and rule `A`. Fixed: structure, β = 0.1, dmax = 0.001, range [0, 1] and the meta computation.
This is a restricted self-modification of rule *parameters*. It is not recursive self-improvement, and the meta rule never modifies itself.

## Official Mac results (3 seeds, mean [min, max] test MSE)
| arm | phase-2 MSE @100 | frozen-rule transfer @100 | transfer @200 |
|---|---|---|---|
| meta (A commits on) | 0.080 [0.031, 0.144] | **0.090** [0.033, 0.127] | 0.031 |
| no-writeback / β=0 / start rule a0=0.05 | 0.092 | 0.170 | 0.047 |
| fixed scalar 0.1 | 0.023 | 0.060 | 0.0076 |
| fixed scalar 0.2 | 0.013 | 0.049 | 0.0042 |

**Negative relative to better scalar rates.** The learned rule beats its own start (a0) and the no-writeback control, but fixed scalar rates of 0.1 and 0.2 beat it.
No-writeback equals β=0 bitwise, and resetting reproduces a0. Wall time 6.6 s.

## Budgets
**Data is not matched**: each meta call uses a train example plus a separate validation example (2 labels), while the fixed-rate arms use 1. That favours the meta arm, which still loses to rates 0.1 and 0.2.
The scalar grid {0.02, 0.05, 0.1, 0.2} was fixed in advance and not tuned after evaluation.

## Pilot (seed 99 only; all configs in `pilot.json` / `pilot_output.txt`)
The first planned config (β = 0.05, amax = 2, no meta-step bound) diverged, and so did unbounded β ∈ {0.02, 0.01}. Unbounded β = 0.005 was stable but barely adapted.
Adding the bounded meta step made it stable. β = 0.1, dmax = 0.001 was selected by the pre-stated rule.

## Validation (official)
- One-step error vs the oracle: w 1.4e-14, A 1.2e-14. Hypergradient vs finite differences: 3.6e-7 (at magnitudes up to 67). 300-step trajectory error 4e-15.
- Fixed weights: 400 nonzeros, of which 16 are not ±1, so **not ternary**. The audit confirms the evaluator is allowlisted and the commit is copy-only. Tests: 5/5 OK.

## Linux rerun (separate, not authoritative)
Linux rerun (matched NumPy/SciPy): every numeric result agrees within 2.4e-14. The final active-A hashes differ (float rounding). Linux wall time about 12 s.

## Scope labels (read first)
- **Synthetic toy data only.** Small, generated tasks. Nothing here was measured on real data, language models or the repository's models.
- **Not ternary, not a transformer, not tern.** CPU float64 Python/NumPy (plus SciPy sparse where noted). It doesn't import or change any repository code, and it makes no claim of general improvement or novelty.
- **Official results are the Mac run** in `official_mac/` (Apple Silicon arm64, macOS 26.1, Python 3.11.13, NumPy 2.4.3, SciPy 1.17.1, one BLAS thread, sequential). The Linux rerun in `linux_rerun/` is separate and never overwrites the Mac files. Its differences are reported in `linux_rerun/COMPARISON.md`, and their cause is not established.
- **Why Python and not tern:** this is a standalone NumPy research study, committed verbatim so the official run can be reproduced exactly (CLAUDE.md asks new code to be tern where possible; this is a recorded experiment, not new tooling).

## Reproduce
```sh
cd experiments/slow_weights/05_self_rule_update_gains
python3.11 -m venv /tmp/venv && /tmp/venv/bin/pip install -r requirements.txt
PY=/tmp/venv/bin/python sh run.sh      # tests + experiment (+ pilot/validation/summary where present), single-threaded
```
`run.sh` defaults to `PY=/opt/homebrew/bin/python3.11` (the official Mac interpreter). Set `PY` elsewhere. It writes
`out/`, `pilot_out/`, `*_output.txt` and `time.txt` inside this folder, and those are git-ignored. Tests alone: `$PY -m unittest -v test_rule`.

## Files
- `circuit.py`
- `compile_rule.py`
- `experiment.py`
- `oracle.py`
- `pilot.py`
- `summarize.py`
- `test_rule.py`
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
