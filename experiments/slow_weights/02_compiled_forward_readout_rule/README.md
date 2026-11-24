# 02: Linear-readout SGD rule compiled into a fixed residual-ReGLU graph

Stage 2 of 7. A fixed 3-block residual ReGLU graph (`s <- s + U @ (relu(G s + bg) * (Vm s + bv))`) receives the learner matrix `W`,
an input code and a target **as activations**, and outputs `p = W x` and `W_next = W - lr (W x - y) x^T`. The update rule lives in
the graph's constant matrices. Signed products are computed exactly as `relu(a)b - relu(-a)b`.

## External write boundary
The graph never changes (its hash is constant). Learning persists only because the runtime stores `W_next` and feeds it back.
Persistence, the replay schedule and fact storage stay outside the graph. `oracle.py` (analytic SGD) is used only for validation.

## Official Mac results (3 seeds, mean [min, max])
| sleep mode | old acc | new acc | held-out | forgetting of old |
|---|---|---|---|---|
| replay | 0.975 | 1.000 | 0.083 | 0.025 |
| no replay | 0.800 [0.675, 0.90] | 1.000 | 0.095 | **0.200** [0.10, 0.325] |
| zero-lr graph control (replay) | 1.000 | 0.083 (no learning) | 0.107 | 0.000 |

Chance is 1/16 = 0.0625. Held-out accuracy stays near chance (recall, not generalization). Wall time 11.3 s.

## Validation (official)
- One-step error vs the oracle over 50 cases: prediction 3.6e-15, `W_next` 2.2e-15. A 300-step trajectory diverges by at most 2.2e-15.
- The zero-lr graph leaves `W` unchanged, and the graph hash stays constant.
- AST audit: the evaluator uses only `@ + * np.maximum`.
- Fixed weights: 16,512 nonzeros, of which 6,144 are not ±1, so the graph is **not ternary**. Tests: 5/5 OK.

## Budgets and limits
Same data, steps and learning rate in every arm, with no tuning. The learner is a single linear readout on fixed random features: there is no multi-layer backprop here (stage 03 covers that).

## Linux rerun (separate, not authoritative)
Linux rerun (matched NumPy): every numeric result agrees within 8.9e-16 and all accuracies are identical. Linux wall time about 51 s.

## Scope labels (read first)
- **Synthetic toy data only.** Small, generated tasks. Nothing here was measured on real data, language models or the repository's models.
- **Not ternary, not a transformer, not tern.** CPU float64 Python/NumPy (plus SciPy sparse where noted). It doesn't import or change any repository code, and it makes no claim of general improvement or novelty.
- **Official results are the Mac run** in `official_mac/` (Apple Silicon arm64, macOS 26.1, Python 3.11.13, NumPy 2.4.3, SciPy 1.17.1, one BLAS thread, sequential). The Linux rerun in `linux_rerun/` is separate and never overwrites the Mac files. Its differences are reported in `linux_rerun/COMPARISON.md`, and their cause is not established.
- **Why Python and not tern:** this is a standalone NumPy research study, committed verbatim so the official run can be reproduced exactly (CLAUDE.md asks new code to be tern where possible; this is a recorded experiment, not new tooling).

## Reproduce
```sh
cd experiments/slow_weights/02_compiled_forward_readout_rule
python3.11 -m venv /tmp/venv && /tmp/venv/bin/pip install -r requirements.txt
PY=/tmp/venv/bin/python sh run.sh      # tests + experiment (+ pilot/validation/summary where present), single-threaded
```
`run.sh` defaults to `PY=/opt/homebrew/bin/python3.11` (the official Mac interpreter). Set `PY` elsewhere. It writes
`out/`, `pilot_out/`, `*_output.txt` and `time.txt` inside this folder, and those are git-ignored. Tests alone: `$PY -m unittest -v test_compiled`.

## Files
- `compile_graph.py`
- `evaluator.py`
- `experiment.py`
- `oracle.py`
- `runtime.py`
- `test_compiled.py`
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
