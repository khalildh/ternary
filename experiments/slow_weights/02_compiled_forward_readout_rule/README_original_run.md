# Learning rule compiled into fixed network weights (synthetic, standalone)

**Claim tested:** a fixed, immutable residual network with ReGLU activations, given the learner
matrix `W`, an input code `c` and a teacher target `y` as *activations*, outputs the prediction
`p = W x` and the updated learner `W_next = W - lr (W x - y) x^T` (one squared-error SGD step for
a **linear readout** on fixed features `x = relu(scale·E c)`). The update rule lives in the graph's
constant matrices; the runtime only packs inputs, calls a generic evaluator, and commits `W_next`.

## Graph (`out/graph.npz`, hashed, read-only after load)
Block primitive: `s <- s + U @ (relu(G s + bg) * (Vm s + bv))` (ReGLU + residual).
Stream (dim 1152) = `[W (16x64=1024) | c (32) | y (16) | x (64) | p (16)]`.
- block 0 (width 64): `x = relu(scale·E c) * 1` — fixed random encoder.
- block 1 (width 2048): each `W_ij x_j` as `relu(W_ij)x_j − relu(−W_ij)x_j`; U sums into `p_i`.
- block 2 (width 2048): each `lr(p_i−y_i)x_j` the same way; U subtracts it from `W_ij`.
Signed products via ReGLU are exact in real arithmetic, so no bounded input domain or
piecewise-square approximation is needed; float64 rounding is the only error.
Multiplication of two activations (ReGLU's gate×value) is the declared primitive.
3 blocks, 14,385,280 dense entries, 16,512 non-zero. **Not ternary**: 10,368 non-zeros are ±1,
6,144 are other values (lr=0.5 gate coefficients and the Gaussian encoder × scale).

## Files
- `compile_graph.py` compile time only: computes the constants, serializes the graph.
- `evaluator.py` generic runtime: only `@`, `+`, `np.maximum(.,0)`, `*` (AST-audited).
- `runtime.py` packs/unpacks stream slots; `experiment.py` sleep experiment.
- `oracle.py` analytic reference SGD — **validation only**, never imported by the experiment.
- `validate.py` one-step & 300-step equivalence, zero-lr control, weight stats, source audit.
- `test_compiled.py` unit tests. `run.sh` runs everything single-threaded.

## Experiment (SYNTHETIC facts, 3 seeds)
80 entities (±1 codes, D=32) with arbitrary values out of 16; 40 old, 12 new, 28 held-out.
Wake: 1,500 online graph calls on old facts. Fast store admits new facts only if they match the
generated table (one corrupted candidate each is rejected). Sleep: 600 graph calls; modes
no-replay (new only), replay (50/50 new/old), zero-lr control graph with replay. Evaluation
with the fast store removed. Learner checkpoints saved/reloaded as `.npy`.

## What this does and does not show
Shows: the update of a linear readout learner can be computed entirely by a fixed neural graph;
the fixed weights never change; learning persists only because the runtime stores `W_next` and
feeds it back (external persistence, replay schedule and fact storage remain outside the graph).
Does not show: backprop through multiple learner layers, transformer training, ternary circuits,
or any integration with the Tern repository. Held-out accuracy ~chance: recall, not generalization.
