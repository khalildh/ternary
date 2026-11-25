# 07: SPD update map P = B Bᵀ + εI, rewritten by its own circuit, at equal label budgets

Stage 7 of 7. Learner step `w' = w − (B Bᵀ + εI) g`. `B` (6×6) is the circuit's only active weight array: a single buffer that is the `Vm.data` of
4 tied blocks (read B, `v = Bᵀg`, `z = Bᵀxv`, `w −= Bv`). The fixed, protected meta rule (the one-step validation hypergradient dLv/dB with dmax step and
bmax factor clips) is serialized in the read-only, hashed arrays. The runtime evaluator uses only `@ + * np.maximum`. Commits are a shape/finiteness check plus `np.copyto`.
Per step there are exactly two writes: learner `w` and `B`.

**What is proved:** P is symmetric with eigenvalues ≥ ε for any finite B. The factor clip gives only λmax ≤ ε + d²·bmax² = 36.01, which is loose. **No stability guarantee is claimed.**
The objective is the same one-step greedy objective as stage 06, so only the parametrization changes. The pilot picked β = 0.3, dmax = 0.002, the same as stage 06's general arm, so that comparison is hyper-matched.

## Equal budgets
Every arm gets 200 labels per held-out task. Frozen arms and baselines train on all 200. Online meta arms use 100 to train and 100 for validation.
Meta-trained arms also used 60 tasks × 200 labels and 6,000 circuit calls per seed (disclosed extra data and compute). Tuning (scalar rate, NLMS μ, Adam lr, oracle c) used train-split tasks only.
NLMS and Adam in `baselines.py` are ordinary NumPy optimizers, **not neural circuits**.

## Official Mac results: log10 test MSE at 200 labels, mean ± seed sd (paired fraction of 150 tasks SPD wins)
| arm | matched | unseen rotation | unseen spectrum |
|---|---|---|---|
| SPD frozen | **−2.46 ± 0.02** | −1.99 ± 0.19 | −2.20 ± 0.20 |
| general full-P frozen | −2.29 ± 0.07 (85%) | −1.93 (51%) | −2.18 (63%) |
| NLMS tuned (strongest ordinary baseline) | −2.21 ± 0.03 (93%) | −2.18 (41%) | −2.25 (57%) |
| scalar SGD tuned | −2.15 ± 0.06 (97%) | −2.14 (41%) | −2.16 (59%) |
| Adam tuned | −2.05 | −2.13 | −2.12 |
| SPD, off-diagonals ablated | −2.31 (84%) | **−2.26** (29%) | −2.25 (55%) |
| SPD online (100 train + 100 validation labels) | −2.17 | −1.53 | −1.78 |
| oracle c·Σ⁻¹ (privileged) | −2.48 | −2.48 | −2.48 |

**In-family gain only.** At 100 labels on matched tasks, SPD (−2.08) is tied with NLMS (−2.11, 48% wins). It is worse than scalar and NLMS on unseen rotations, and shows no gain on unseen spectra.
The learned off-diagonals help in-family and hurt on unseen rotations. Online adaptation is a net loss at equal budget. Across all tasks and arms there were 0 divergences.
Learned P: cosine to Σ⁻¹ 0.82–0.89, eigenvalues in [0.027, 0.47]. Total wall time on the Mac was about 180 s (experiment 159 s).

## Pilot and cross-platform note
Pilot seeds 900/901 only, a 3×3 β×dmax grid with bmax = 1, ε = 0.01, B0 = 0.2I fixed beforehand and the selection rule stated in advance. None of the 9 settings diverged.
- A pre-official Linux trial (NumPy 2.5.4) picked dmax = 0.005 instead, because a single grid cell scored −2.32 there vs −2.11 on the Mac.
- The packaged Linux rerun with matched NumPy/SciPy picked the same setting as the Mac. Its SPD, NLMS, scalar and ablated arms agree to 3 decimals.
- Its general full-P arm differs (matched −2.251 vs −2.293), the same full-matrix sensitivity seen in stage 06. The cause is not established.

## Validation (official)
- Tests: 5/5 OK. One-step error vs the oracle: w 7e-15, B 1.4e-13. dLv/dB vs finite differences: 3.8e-7.
- 300-step trajectory error 3.3e-15. Minimum eigenvalue of P along it: 0.033. P exactly symmetric.
- Audit checks all true. Writes-off control: active hash unchanged. Reset equals B0 bitwise, and the checkpoint reload is identical.
- `prior_checksums_*.txt` show that stages 01-06 results were unchanged by this run.
- `compile_general.py` here is a patched copy of stage 06's (its manifest adds `kind`/`out_slot`).

## Linux rerun (separate, not authoritative)
Linux rerun (matched NumPy/SciPy): same pilot selection. The SPD and ordinary-baseline arms agree to 3 decimals, while the general full-P arm differs. Linux wall time about 344 s. See linux_rerun/COMPARISON.md.

## Scope labels (read first)
- **Synthetic toy data only.** Small, generated tasks. Nothing here was measured on real data, language models or the repository's models.
- **Not ternary, not a transformer, not tern.** CPU float64 Python/NumPy (plus SciPy sparse where noted). It doesn't import or change any repository code, and it makes no claim of general improvement or novelty.
- **Official results are the Mac run** in `official_mac/` (Apple Silicon arm64, macOS 26.1, Python 3.11.13, NumPy 2.4.3, SciPy 1.17.1, one BLAS thread, sequential). The Linux rerun in `linux_rerun/` is separate and never overwrites the Mac files. Its differences are reported in `linux_rerun/COMPARISON.md`, and their cause is not established.
- **Why Python and not tern:** this is a standalone NumPy research study, committed verbatim so the official run can be reproduced exactly (CLAUDE.md asks new code to be tern where possible; this is a recorded experiment, not new tooling).

## Reproduce
```sh
cd experiments/slow_weights/07_spd_rule_update
python3.11 -m venv /tmp/venv && /tmp/venv/bin/pip install -r requirements.txt
PY=/tmp/venv/bin/python sh run.sh      # tests + experiment (+ pilot/validation/summary where present), single-threaded
```
`run.sh` defaults to `PY=/opt/homebrew/bin/python3.11` (the official Mac interpreter). Set `PY` elsewhere. It writes
`out/`, `pilot_out/`, `*_output.txt` and `time.txt` inside this folder, and those are git-ignored. Tests alone: `$PY -m unittest -v test_spd`.

## Files
- `baselines.py`
- `circuit.py`
- `compile_general.py`
- `compile_spd.py`
- `experiment.py`
- `oracle.py`
- `pilot.py`
- `summarize.py`
- `test_spd.py`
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
