# 06: Full-matrix update map rewritten by its own circuit: cross-task test

Stage 6 of 7. The **active update map P** (full 6×6, or a 6-entry diagonal variant) is the `Vm.data` of two blocks of an 11-block residual-ReGLU circuit
(`read_P`, and `apply_P` for `w ← w − P g`). A fixed, protected one-step validation-hypergradient meta rule, bounded by dmax and pmax clips, is computed
in the circuit. The runtime copies `w'` and `P'` (copy-only commits). P carries no symmetry or PSD constraint (stage 07 adds one).

## Benchmark (5 eval seeds, 30 held-out tasks per condition per seed)
Rotated anisotropic linear regression, d = 6, spectrum geomspace(0.1, 2.5), 100 learner steps. Meta-training: 60 matched-family tasks (6,000 commits).
Tuning used train-split tasks only. Conditions: matched, unseen rotation and unseen spectrum. Metric: mean log10 test MSE (lower is better).

## Official Mac results at step 50 (mean over seeds [seed min, max])
| arm | matched | unseen rotation | unseen spectrum |
|---|---|---|---|
| full meta, frozen | −1.153 [−1.50, −0.84] | −0.766 | −0.944 |
| full meta, off-diagonals ablated | −1.236 | −1.002 | −1.075 |
| scalar, tuned (same learner steps) | −1.017 | **−1.100** | −1.036 |
| scalar, data-matched (2 calls/step) | **−1.748** | **−1.810** | **−1.727** |
| diagonal meta, frozen | −1.050 | −0.939 | −0.954 |
| oracle c·Σ⁻¹ (privileged, not fair) | −2.104 | −2.162 | −2.146 |

**Negative.** The full map beats the tuned scalar only in the matched family (63% of paired tasks), loses on unseen rotation and spectrum, and loses
everywhere to the **data-matched** scalar baseline. Ablating the off-diagonals does not hurt, and the learned off-diagonals align weakly with Σ⁻¹ (cosine 0.13).
Wall time 112 s.

## Budgets
The meta arms use one extra labeled validation example per step (2× the data of `scalar_best`), plus meta-training data and compute. `scalar_best_data2x` is the data-matched baseline.

## Pilot (seeds 900/901 only; `pilot.json`)
dmax = 0.01 diverged for every β (4-10 divergences). β = 0.3, dmax = 0.002 was selected. No test tuning.

## Validation (official)
- One-step error: w 3.6e-15, P 1.9e-13. Meta-gradient vs finite differences: 3.7e-7. 300-step trajectory error 1.2e-13.
- Fixed weights: 925 nonzeros, of which 72 are not ±1. Tied views verified, audit OK. Tests: 4/4 OK.

## Cross-platform note
- An earlier exploratory Linux run of this stage (NumPy 2.5.4) gave different full-map numbers, with a bad seed 0. The Mac run was deterministic on rerun.
- The packaged Linux rerun with matched versions agrees on every scalar and diagonal arm. It differs on the full map: matched −1.163 vs −1.153, unseen rotation −0.872 vs −0.766.
- That rerun's pilot picked β = 0.1 instead of 0.3. `experiment.py` hard-codes β = 0.3, so this changes nothing downstream.
- The full map's sensitivity to platform floating point is part of the result. Its cause is not established, and the Mac run is official.

## Linux rerun (separate, not authoritative)
Linux rerun (matched NumPy/SciPy): the scalar and diagonal arms are identical. The full-map arms differ by up to 0.87 per task. The pilot selected a different β, which is unused because the experiment hard-codes β = 0.3. Linux wall time about 153 s. See linux_rerun/COMPARISON.md.

## Scope labels (read first)
- **Synthetic toy data only.** Small, generated tasks. Nothing here was measured on real data, language models or the repository's models.
- **Not ternary, not a transformer, not tern.** CPU float64 Python/NumPy (plus SciPy sparse where noted). It doesn't import or change any repository code, and it makes no claim of general improvement or novelty.
- **Official results are the Mac run** in `official_mac/` (Apple Silicon arm64, macOS 26.1, Python 3.11.13, NumPy 2.4.3, SciPy 1.17.1, one BLAS thread, sequential). The Linux rerun in `linux_rerun/` is separate and never overwrites the Mac files. Its differences are reported in `linux_rerun/COMPARISON.md`, and their cause is not established.
- **Why Python and not tern:** this is a standalone NumPy research study, committed verbatim so the official run can be reproduced exactly (CLAUDE.md asks new code to be tern where possible; this is a recorded experiment, not new tooling).

## Reproduce
```sh
cd experiments/slow_weights/06_general_rule_update_full_matrix
python3.11 -m venv /tmp/venv && /tmp/venv/bin/pip install -r requirements.txt
PY=/tmp/venv/bin/python sh run.sh      # tests + experiment (+ pilot/validation/summary where present), single-threaded
```
`run.sh` defaults to `PY=/opt/homebrew/bin/python3.11` (the official Mac interpreter). Set `PY` elsewhere. It writes
`out/`, `pilot_out/`, `*_output.txt` and `time.txt` inside this folder, and those are git-ignored. Tests alone: `$PY -m unittest -v test_general`.

## Files
- `circuit.py`
- `compile_general.py`
- `experiment.py`
- `oracle.py`
- `pilot.py`
- `summarize.py`
- `test_general.py`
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
