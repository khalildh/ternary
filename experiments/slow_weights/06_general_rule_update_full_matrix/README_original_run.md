# General (full-matrix) update map rewritten by its own circuit: cross-task test (synthetic)

## Mechanism
11-block residual-ReGLU circuit. **Active update map P** (full 6×6 = 36 entries; `diag` variant has 6)
is stored once and is the `Vm.data` array of two blocks: `read_P` (copies P into the stream) and
`apply_P` (`w ← w − P g`, giving cross-coordinate mixing). Learner: `p = w·x`, `g = (p − y)x`.
Fixed, protected meta rule using one separate validation example per step:
`dLv/dP_ij = −(w'·xv − yv)·xv_i·g_j`, `P' = clip(P + clip(−β dLv/dP, ±dmax), ±pmax)`.
This is computed entirely in the circuit. The runtime copies `w'` into the learner and `P'` into the circuit's own
P (`np.copyto`, after validation). There is no symmetry/PSD constraint (P is a general bounded matrix).
Fixed: structure, β = 0.3, dmax = 0.002, pmax = 2, and the one-step greedy meta objective. This is a
restricted rule family (linear preconditioner) with a fixed meta optimizer, not unconstrained self-rewriting.

## Benchmark (5 eval seeds; each seed = new random rotation R and spectrum assignment)
Inputs x = R·diag(√s)·z with s ∈ geomspace(0.1, 2.5) (ratio 25), noise 0.05, d = 6, 100 learner steps per task.
- Meta-training: 60 tasks (new targets) from the matched family, P carried across tasks (6,000 commits).
- Tuning (train split only, 20 tasks, validation sets, step 50): scalar rate grid {0.02, …, 0.5};
  data-matched scalar (uses the validation example as a 2nd training example per step); privileged
  oracle c·Σ⁻¹ (uses the TRUE task covariance, so it is not a fair baseline).
- Held-out: 30 fresh tasks each for matched, ood_rotation (unseen R), and ood_spectrum (permuted spectrum).
- Arms: P0, scalar_best, scalar_data2x, diag_meta_frozen, full_meta_frozen, full_meta_offdiag_ablated,
  full_meta_online (keeps adapting on the test task), full_P0_online (no meta-training), oracle, and
  reset_learned_to_P0. Metric: mean log10 test MSE (lower is better).
- Hyperparameters: pilot seeds 900, 901 only (pilot.json, 6 configs; dmax = 0.01 diverged for every β).

## Budget
The meta system consumes one extra labeled validation example per learner step (2× the data of the
scalar baseline), plus the meta-arithmetic. scalar_data2x is the data-matched baseline (2 learner calls/step).

Run: `sh run.sh` (about 1–2 min single thread).
