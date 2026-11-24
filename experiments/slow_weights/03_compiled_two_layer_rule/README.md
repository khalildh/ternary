# 03: Two-layer learner trained by a fixed compiled graph (overwrite and replay cycles)

Stage 3 of 7. Each call of an immutable residual-ReGLU graph computes the prediction and exact simultaneous SGD updates for **both** layers
of a two-layer learner (`z = W1 x`, `h = γ z²`, `p = W2 h`). The hidden nonlinearity is a **square**, chosen so its derivative is exact with
multiplication alone (a ReLU derivative would need a step function the primitive lacks). The comparison arm is a linear readout on a fixed random encoder.

## External write boundary
The runtime packs inputs, calls the generic evaluator, commits the returned weights and takes the argmax. The graph constants are hashed and unchanged.
The fast store admits only offers that match the authoritative table, and the replay buffer is refreshed to current labels before sleep.

## Official Mac results (3 seeds, means; after cycle 3 of new facts plus overwrites)
| learner | sleep | unaffected old | all overwrites current | earlier-cycle new facts |
|---|---|---|---|---|
| two-layer | replay | 0.989 | 1.000 | 1.000 |
| two-layer | no replay | **0.471** | 0.722 | 0.875 |
| readout | replay | 1.000 | 1.000 | 0.972 |
| readout | no replay | 0.781 | 0.833 | 0.703 |
| either | lr0 graph | 1.000 | ≈0 (no learning) | ≈0.1 |

Held-out accuracy stays at chance (1/16). Full per-cycle tables are in `official_mac/summary_output.txt`. Wall time 5.6 s.

## Budgets
**Mutable parameters are matched** (1,536 each). **Capacity is not matched**: the readout gets 96 fixed nonlinear features (3,072 fixed encoder weights) for free.
lr = 0.5 for both arms, chosen before evaluation. The stability pilot used seed 99 only (`pilot.json`) and passed with no retries.

## Validation (official)
- One-step error vs the oracle on 30 dense cases: ≤1.8e-15. Finite differences agree to ≤3.1e-9. 300-step trajectory error ≤3.3e-16.
- lr0 graph identity holds, and the AST allowlist audit passes.
- Not ternary (for example, the readout graph has 9,216 non-±1 nonzeros). Tests: 6/6 OK.

## Limits
Square activation, not ReLU. Not a transformer, and there's no generalization (recall only). Persistence and replay are runtime actions outside the graph.
`graphlib.py`, `compile_graphs.py`, `evaluator.py` and `oracle.py` are also copied verbatim in stage 04 so each PR stays self-contained.

## Linux rerun (separate, not authoritative)
Linux rerun (matched NumPy/SciPy): every numeric result agrees within 2.2e-16. Linux wall time about 9 s.

## Scope labels (read first)
- **Synthetic toy data only.** Small, generated tasks. Nothing here was measured on real data, language models or the repository's models.
- **Not ternary, not a transformer, not tern.** CPU float64 Python/NumPy (plus SciPy sparse where noted). It doesn't import or change any repository code, and it makes no claim of general improvement or novelty.
- **Official results are the Mac run** in `official_mac/` (Apple Silicon arm64, macOS 26.1, Python 3.11.13, NumPy 2.4.3, SciPy 1.17.1, one BLAS thread, sequential). The Linux rerun in `linux_rerun/` is separate and never overwrites the Mac files. Its differences are reported in `linux_rerun/COMPARISON.md`, and their cause is not established.
- **Why Python and not tern:** this is a standalone NumPy research study, committed verbatim so the official run can be reproduced exactly (CLAUDE.md asks new code to be tern where possible; this is a recorded experiment, not new tooling).

## Reproduce
```sh
cd experiments/slow_weights/03_compiled_two_layer_rule
python3.11 -m venv /tmp/venv && /tmp/venv/bin/pip install -r requirements.txt
PY=/tmp/venv/bin/python sh run.sh      # tests + experiment (+ pilot/validation/summary where present), single-threaded
```
`run.sh` defaults to `PY=/opt/homebrew/bin/python3.11` (the official Mac interpreter). Set `PY` elsewhere. It writes
`out/`, `pilot_out/`, `*_output.txt` and `time.txt` inside this folder, and those are git-ignored. Tests alone: `$PY -m unittest -v test_multilayer`.

## Files
- `compile_graphs.py`
- `evaluator.py`
- `experiment.py`
- `graphlib.py`
- `oracle.py`
- `pilot.py`
- `runtime.py`
- `summarize.py`
- `test_multilayer.py`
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
