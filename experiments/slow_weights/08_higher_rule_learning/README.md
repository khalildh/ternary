# 08 — higher_rule_learning: a trained network as the rule that updates B (synthetic; negative vs learned fixed P and ordinary optimizers)

Stage 8 of the `experiments/slow_weights` series. It is a standalone synthetic study and touches no repository code.
CPU float64 NumPy/SciPy-sparse. **Not ternary, not a transformer, not tern.** There is no claim of novelty or general improvement.

## Question
Can a small *trained* network φ be the rule that proposes ΔB, where the learner uses the preconditioner P = BBᵀ + εI?
We compare it with stage 07's hand-written hypergradient rule, a learned *fixed* P, and tuned SGD/NLMS/Adam on future held-out loss at equal labels.

## Levels and boundaries
- **Level 0:** learner `w` (d=6 linear regression), committed by copy every step.
- **Level 1:** `B` (6×6), the circuit's active weights (tied `Vm.data` of 4 ReGLU blocks), committed by copy every step.
- **Level 2:** φ, the rule. It computes D = u·(relu(Wg f+bg)*(Wv f+bv))+c from the per-entry features f = (eᵥxvᵢvⱼ, eᵥgᵢzⱼ, Bᵢⱼ, [i=j]), with H=8,
  then B' = clip(B+clip(D,±dmax),±bmax). It is compiled as **protected read-only constants** of one ReGLU block, and **φ is frozen at test**.
- **Level 3, external:** box-only torch Adam (`train_outer.py`). It trains φ, β and fixed-B offline with the objective "mean over all 100 steps of log10 held-out MSE",
  with full BPTT through the w and B trajectories. **This is ordinary autograd and is not a compiled self-update.** There is no recursion here.
- **Deployed evaluator** (`evaluate.py`, official on the Mac): NumPy only, generic ReGLU runtime (`circuit.py`: `@ + * np.maximum`), and copy-only commits.
  `rules_np.py` (the reference) is used only by tests and validation.

## Official Mac results
Mean of log10 test MSE at 50/100/200 labels, lower is better. Mean ± seed sd over 5 seeds × 30 tasks. Paired = share of the 150 tasks the learned rule wins.

| arm | matched | unseen rotation | unseen spectrum |
|---|---|---|---|
| learned rule φ* | −1.044±.043 | −1.069±.028 | −0.599±.113 |
| hand rule, β outer-trained identically | −0.885±.038 (learned wins 82%) | −0.893 (85%) | −0.782 (learned wins 29%) |
| learned fixed P (100 train steps) | **−1.279±.028** (learned wins 23%) | −1.145 (35%) | +0.303±.35 (1 diverged) |
| learned fixed P, 200 train labels | −1.864 | −1.749 | +0.271 (7 diverged) |
| no B write = B0 (bitwise) | −0.729 | −0.741 | −0.712 |
| random-initial φ0 | −0.727 | −0.740 | −0.711 |
| NLMS tuned / 58-pass compute reference / OLS | −2.06 / −2.21 / −2.57 | −2.06 / −2.21 / −2.58 | −1.77 / −2.17 / −2.57 |

**Negatives:**
- The learned rule beats the hand rule in-family but transfers negatively to the unseen spectrum, where it is worse than not updating B.
- A learned constant P beats the learned update function in-distribution.
- Tuned NLMS and OLS beat every rule arm in every condition (NLMS by ≥0.78 log10, OLS by ≥1.29). Tuned SGD and Adam also beat them in matched and rotation; SGD diverges on 35 unseen-spectrum tasks.

## Budgets
- **Labels:** 200 per test task for every arm. Rule arms use 100 train + 100 validation labels; baselines see all 200 as training labels.
- **Outer-training exposure** per arm per seed: 960k labels, 307k held-out points and 480k unrolled steps. Baseline tuning used 20–24k labels.
- **Compute:** circuit MACs/step are 4400 (learned), 2024 (hand) and 1448 (no rule). Exact compute matching is impossible: online arms are single-pass, while the references revisit data.

## Pilot and protocol
- **Pilot:** seeds 900/901 with a pre-stated grid. The grid axis changed from H to lr before any pilot run.
- **Selected:** learned lr 3e-3, dmax 5e-3; hand lr 1e-2, dmax 5e-3; fixedP lr 3e-3.
- **Grid edge:** the NLMS optimum of 1.0 is at the edge of its grid.
- **Training:** there were no non-finite skips. The hand-rule outer training curves are flat or slightly worse.
- **Pilot scores:** see `pilot_out/pilot.json` and `train_log.txt`.

## Validation
- **Tests:** 5/5 pass. Max error vs the reference is 1.4e-12, torch fixtures about 2e-14, and a 100-step trajectory about 6e-15. The minimum eigenvalue of P is ≥ ε.
- **Audit:** all checks true.
- **Controls:** reset, checkpoint and no-write controls all hold.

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
python -m unittest -v test_higher   # unit tests only
sh run.sh                       # official evaluation: tests, evaluate, validate, summarize -> out/
```
- **Mac run time:** `sh run.sh` took 90 s single-threaded on the Mac. The Linux trial time is in `linux_trial/run_wall_time.txt`.
- **Re-creating `trained/`:** this is the outer training. It uses ordinary PyTorch autograd and is separate from the deployed NumPy evaluator.
  - Install: `pip install -r requirements-train.txt`. The CPU torch 2.15.0 build was used on a Linux box; the Mac never ran torch.
  - Commands: `python pilot_train.py` then `python train_all.py`. See `README_original_run.md`.
  - This was not re-run for this PR.

Metric: log10 MSE AUC (lower is better).
