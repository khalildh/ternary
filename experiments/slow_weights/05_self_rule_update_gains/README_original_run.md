# Update circuit rewriting its own learning-rule weights (restricted, synthetic)

## What changes
One composite residual-ReGLU circuit (11 blocks, stream dim 92). Its **active learning-rule tensor
`A` (8 per-coordinate gains)** is stored once. It is literally the CSR `Vm.data` array of two blocks:
- `read_gains`: hidden_j = relu(1)·A_j·1, which writes A into the stream (the circuit reads its own weights);
- `apply_gains`: hidden_j = relu(1)·A_j·g_j, then w ← w − A⊙g (the circuit USES them as its update rule).

Learner: linear regression, `p = w·x`, `g = (p−y)x`, `w' = w − A⊙g`.
Fixed meta rule (protected, hashed): with a separate validation example (xv, yv),
`dLv/dA_j = −(w'·xv − yv)·xv_j·g_j`, `m = −β dLv/dA`, `A' = clip(A + clip(m, −dmax, dmax), amin, amax)`.
All of this is computed by the circuit with products via `relu(a)b − relu(−a)b` and clips via ReLU.
The runtime `commit_A` validates, then `np.copyto(A, A')`. That write changes the circuit's own
matrices, so the next call's `apply_gains` uses the new rule. The learner `w` is committed by copy too.

## What stays fixed
The structure, routing, β = 0.1, dmax = 0.001, amin = 0, amax = 1, and the meta-rule computation. This is
a restricted self-modification of rule *parameters* (per-coordinate step gains), not discovery of an
arbitrary optimizer, not self-rewriting code, and not recursive self-improvement. The meta rule does not
modify itself. Not ternary, not a transformer, not Tern.

## Protocol (SYNTHETIC; seeds 0,1,2)
d = 8, input scales geomspace(0.3, 1.5) permuted per task (curvature ratio 25), noise 0.01.
Phase 1: 1,500 calls (each call is 1 train + 1 separate validation example). Phase 2: new task, re-permuted
curvatures, w reset, A carried over, 1,500 calls. Test MSE on 500 separate examples.
Transfer: new task with phase-2 curvatures, w = 0, rule FROZEN (no A commits), 200 calls.
Arms: meta (A commits on); no_writeback (same circuit, A proposals discarded); beta0_control (β = 0
circuit); fixed scalar-rate baselines {0.02, 0.05, 0.1, 0.2} (same number of mutable rule entries,
not tuned after evaluation; a0 = 0.05 is the meta start).

## Hyperparameter selection (pilot seed 99 only; see pilot.json)
The first planned config (β = 0.05, amax = 2, no meta-step bound) diverged: early large errors pushed
A to amax, then the learner blew up and A collapsed to 0. Unbounded β ∈ {0.02, 0.01} also diverged; 0.005
was stable but barely adapted. Adding the bounded meta step (dmax) was stable; I selected β = 0.1,
dmax = 0.001, amax = 1 by the pre-stated rule (stable, highest pilot correlation). All tried configs
are reproduced by `pilot.py`.

Run: `sh run.sh`.
