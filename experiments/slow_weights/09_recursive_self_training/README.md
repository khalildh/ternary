# 09 — recursive_self_training: one learned updater applied to the learner and to its own parameters (synthetic; recursion shown, no benefit, persistent φ degrades)

Stage 9 of the `experiments/slow_weights` series. It is a standalone synthetic study and touches no repository code.
CPU float64 NumPy/SciPy-sparse. **Not ternary, not a transformer, not tern.** There is no claim of novelty or general improvement, and no claim of unlimited self-improvement.

## Mechanism (defined before the benchmark)
U_φ(s,p) = Σₖ uₖ relu(Aₖ·f)(Vₖ·f), with f=(s,p,1). A is a set of fixed gates {1, s, −s, p, −p}, and φ = (V 5×3, u 5) is 20 numbers. Each step computes everything from φ_t first, then commits:
1. g=(x·w−y)x (train label).
2. w'=clip(w+U_φ(gᵢ,wᵢ),±30).
3. e=(xv·w'−yv)xv (validation label).
4. H = exact one-step truncated dLv/dφ.
5. Δφ_q = U_φ(H_q, φ_q): the **same U with the same φ_t**.
6. φ' = clip(φ+clip(Δφ,±dmax),±2).

φ' is the active array read by the next call, so it governs both the next learner update and the next self-update.

## Boundaries
- **Compiled in the ReGLU circuit:** g, the w update, e, the hand-derived hypergradient formula (fixed derivative machinery), U applied to φ, and the clips.
  `circuit_rst.py` run uses only `@ + * np.maximum`; commit is validate + `np.copyto`.
- **External:** labels (data).
- **Box-only torch:** pretraining of the *initial* φ0 (300 iters × 16 tasks; `rec` = recursion on in episodes, `frz` = φ constant).
- **Control arm only:** `external_adam_phi`, a NumPy Adam writing φ from the circuit's H. No external optimizer touches φ in the recursive arms.

## Official Mac results
Mean log10 test MSE at 50/100/200 labels, mean ± seed sd over 5 seeds × 30 tasks.

| arm | matched | unseen rotation | unseen spectrum |
|---|---|---|---|
| recursion on | −1.157±.027 | −1.206±.023 | −0.175±.272 |
| same φ0, frozen (= proposals discarded, bitwise) | −1.165±.057 | −1.214±.052 | −0.055±.296 |
| feedback cut (self-update weights frozen at φ0) | −1.180±.019 | −1.236±.017 | −0.177±.277 |
| external Adam on φ (control) | −1.175 | −1.226 | −0.134 |
| pretrained without recursion, frozen | **−1.282±.028** | **−1.297** | −0.352 |
| same, all 200 labels as training | −1.759 | −1.761 | −0.407 |
| untrained initial φ, recursion / frozen | −0.763 / −0.739 | −0.790 / −0.749 | **−0.595** / −0.561 |
| SGD / NLMS / Adam tuned | −1.74 / −2.06 / −1.52 | −1.71 / −2.06 / −1.51 | +2.06 (35 diverged) / −1.77 / −1.10 |
| NLMS 80-pass compute reference / OLS | −2.21 / −2.57 | −2.21 / −2.58 | −2.17 / −2.57 |

**What the recursion part proved (all seeds):**
- At generation 1, φ' is identical to a counterfactual whose self-update weights are frozen at φ0, from the same state.
- From generation 2 on, the Δφ proposals differ (about 2e-4 to 0.22), with w and H bitwise equal. The next call reads the committed array.
- The same input gives different updates under φ0 and under φ_T.
- Reset and checkpoint are identical.

**Negatives:**
- **No clip-free self-update:** 91–98% of Δφ entries hit ±dmax, so the committed update is mostly sign-like.
- **Recursion vs frozen:** no consistent effect (per-seed matched diffs +.06…−.04).
- **Cutting the feedback** is slightly better in matched and rotations.
- **Pretraining without recursion** is better on every seed in matched and rotations.
- **Unseen spectrum:** pretraining transfers negatively.
- **Persistent φ** (carried across 10 tasks, 1000 generations) degrades badly: matched goes from −1.18 to +2.28 and the last-5 mean is +1.63±1.02. Resetting each task gives −1.20, and external Adam carried stays stable at −1.21.

## Budgets
- **Labels:** 200 per test task. Online arms use 100 train + 100 validation labels.
- **Outer exposure** per arm per seed: 960k labels, 307k held-out points and 480k unrolled steps. Baseline tuning used 16–24k labels.
- **Compute:** MACs/call are 6110 with self-update rows and 2970 without.

## Pilot and protocol
- **Pilot:** seeds 900/901 with a pre-stated grid. The dmax grid {3e-4, 1e-3} was set after an untrained-init sanity check on training geometries, where the init diverged under recursion at dmax 1e-2 and 3e-3.
- **Selected:** rec lr 3e-3, dmax 3e-4 (the smallest dmax; grid edge); frz lr 3e-3. The pilot already favoured frz (−1.26 vs −1.18).
- **Grid edge:** external Adam picked lr 1e-4, the bottom of its grid, on 4 of 5 seeds.

## Validation
- **Tests:** 6/6 pass, including a finite-difference check of H.
- **Errors:** circuit vs reference ≤ 2.3e-13 per step, torch fixtures ≤ 4e-13, and a 100-step trajectory ≤ 4.5e-14.
- **Audit:** all checks true.

## Layout
- **Sources:** `*.py` and `run.sh`, byte-identical to the official Mac run except one `run.sh` line (a Linux `python3` fallback for `PY`).
- **Inputs used by evaluation:** `trained/seed*.json` (outer-trained parameters, about 13–29 KB each) and `pilot_out/pilot.json` (pre-registered pilot selection).
- **`official_mac/`:** the official Mac outputs (Python 3.11.13, numpy 2.4.3, scipy 1.17.1, arm64, 1 thread) (copied unchanged except the redactions below).
  - It also holds `REDACTIONS.txt`, `MAC_ORIGINAL_SHA256.txt` and `prior_checksums_before/after.txt`.
  - Earlier experiments' `results.json` hashes were identical before and after this run.
- **`linux_trial/`:** a separate pre-official box trial of the same code. See `COMPARISON.md`.
- **`train_log.txt`:** the outer-training log from the box (CPU torch). The Mac never trained.
- **`README_original_run.md`:** the README written with the run.
- **Not committed:** `out/`, `*.npz` (evaluator circuit dumps and the tokenized corpus), raw corpus text and caches.

## Reproduce
Evaluation, tests and validation need only NumPy/SciPy. **torch is not required.**
```sh
python3.11 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python -m unittest -v test_rst   # unit tests only
sh run.sh                       # official evaluation: tests, evaluate, validate, summarize -> out/
```
- **Mac run time:** `sh run.sh` took 193 s single-threaded on the Mac. The Linux trial time is in `linux_trial/run_wall_time.txt`.
- **Re-creating `trained/`:** this is the outer training. It uses ordinary PyTorch autograd and is separate from the deployed NumPy evaluator.
  - Install: `pip install -r requirements-train.txt`. The CPU torch 2.15.0 build was used on a Linux box; the Mac never ran torch.
  - Commands: `python pilot_train.py` then `python train_all.py`. See `README_original_run.md`.
  - This was not re-run for this PR.

Metric: log10 MSE AUC (lower is better).
