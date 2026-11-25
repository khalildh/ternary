# higher_rule_learning (synthetic, bounded, standalone)

Question: can a *trainable* higher-level rule network (phi) that maps causal local signals to dB on the
update-rule parameters B (P = B B^T + eps I preconditions the w update) beat the hand-written SPD
hypergradient rule, a learned *fixed* P, and tuned SGD/NLMS/Adam on future held-out loss under matched labels?

## Levels (explicit)
- Level 0: learner w (d=6 linear regression). Committed by copy every step inside the deployed circuit.
- Level 1: B (6x6), active circuit weights tied as Vm of 4 ReGLU blocks. Committed by copy every step.
- Level 2: phi, the learned rule: per-entry features f=(e_v*xv_i*v_j, e_v*g_i*z_j, B_ij, [i==j]) ->
  D = u.(relu(Wg f+bg)*(Wv f+bv))+c (H=8), B' = clip(B + clip(D,+-dmax), +-bmax). Compiled into ONE ReGLU block
  of protected (read-only, hashed) constants. phi is FROZEN at test; it changes only in offline outer training.
- Level 3 (external, fixed): torch Adam, objective = mean over all 100 steps of log10 held-out MSE (64 held-out
  points/task), full BPTT through w and B trajectories, 300 iters x 16 tasks, 8 training geometries.
  This is ordinary autograd on the box and is NOT a compiled self-update; no recursion, and the outer level writes phi externally.

## Boundaries
- Box (train_outer.py, pilot_train.py, train_all.py; isolated venv with torch): outer training only. Exports JSON.
- Mac (evaluate.py, validate.py, tests): NumPy only, single thread. Rule arms run the serialized circuit through the
  generic ReGLU evaluator (circuit.py: run = matmul/add/mul/np.maximum only; commit = validate + np.copyto only).
  Baselines are plain NumPy optimizers, not circuits. rules_np.py (reference) is used only in tests/validation.

## Pre-stated protocol
- Pilot seeds 900, 901 only; grid lr {3e-3,1e-2} x dmax {0.002,0.005} (learned, hand), lr {3e-3,1e-2} (fixedP);
  score = mean log10 test MSE at labels {50,100,200} on 20 matched pilot tasks/seed; lowest finite wins.
  (Grid axis changed from H to lr before any pilot run.) Main seeds 0-4, eval tasks disjoint seeds; no test tuning.
- Baseline lr grids tuned on 20 training-geometry tasks per seed (never eval tasks). NLMS optimum (1.0) is at grid edge.
- 200 labels per test task for every arm: online rule arms = 100 train + 100 validation (rule uses validation);
  baselines and fixedP_learned_200train see all 200 as training labels.
- Conditions: matched (training geometries), ood_rotation (new rotations), ood_spectrum (wider unseen spectrum); 30 tasks each.

## Controls
learned_random_init (phi0), learned_no_B_write (== B0_fixed bitwise), B0_fixed, hand_outer_trained (beta trained
with identical procedure/objective/exposure), hand_stage07 (beta 0.3), fixedP_learned (constant B learned with identical
exposure), reset, checkpoint reload, generic-evaluator equality vs reference and torch fixtures.

## Compute
Circuit MACs/step: learned 4400, hand 2024, no-rule 1448. NLMS compute reference: 58 passes over the first L labels
(~= learned circuit MACs/task). OLS is a ~7.4k-flop closed form reference. Outer-training exposure per arm per seed:
960k labels + 307k held-out points + 480k unrolled learner steps (vs 20-24k tuning labels for each baseline).
Exact compute matching is impossible: online arms are causal single-pass; multipass/OLS revisit data.

Run: `sh run.sh` (PY defaults to /opt/homebrew/bin/python3.11). Outputs in out/.
