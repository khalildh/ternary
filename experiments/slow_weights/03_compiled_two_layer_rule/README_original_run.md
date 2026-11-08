# Fixed neural circuit that trains a TWO-LAYER learner (synthetic, standalone)

Each forward call of an immutable residual-ReGLU graph takes the learner's weights as activations
plus one input `x` and teacher target `y`, and outputs the prediction `p` (pre-update weights)
and the next weights for **both** learner layers. All error and derivative arithmetic is in the
graph's constant sparse matrices; the runtime only packs inputs, calls a generic evaluator,
commits the returned weights, and takes argmax for scoring.

## Learners (matched mutable budget: exactly 1,536 parameters each)
- **two-layer** (`graph_twolayer.npz`, 6 blocks): `z = W1 x` (W1 32×32), `h = γ z²` (γ = 1/√96),
  `p = W2 h` (W2 16×32). SGD on `0.5‖p−y‖²`, both layers updated simultaneously from PRE-update
  weights: `e=p−y; dh=W2ᵀe; W2 −= lr e hᵀ; dz = 2γ z⊙dh; W1 −= lr dz xᵀ`. **Architecture change:**
  the hidden nonlinearity is a square, not ReLU/tanh, so its derivative `2γz` is exact with
  multiplication only (a ReLU derivative would need a step function the primitive lacks).
- **readout baseline** (`graph_readout.npz`, 3 blocks): `f = relu(s·E x)` with a FIXED random
  encoder (96 features), `p = W f` (W 16×96 = 1,536). Capacity difference: the baseline gets 96
  fixed nonlinear features for free (3,072 fixed encoder weights); the two-layer learner has
  to learn its 32 features.
- `*_lr0.npz`: the same graphs compiled with lr = 0 (zero-learning controls).
Block primitive: `S ← S + U @ (relu(G S + bg) ⊙ (Vm S + bv))`. Signed products use
`a·b = relu(a)b − relu(−a)b`, which is exact in real arithmetic. Matrices are stored as static
CSR (scipy.sparse); same semantics as dense.

## Protocol (SYNTHETIC facts; 3 seeds 0,1,2; nothing tuned per arm)
84 entities (±1/√32 codes), labels out of 16. 40 old facts learned during wake (3,000 calls).
Then 3 cycles, each with 8 new facts and 4 overwrites of previously learned facts (new label ≠ old).
The fast store admits an offer only if it equals the current authoritative table (stale and
corrupted offers rejected). The replay buffer is updated to the current label BEFORE sleep (a
stale label is never replayed, which is asserted). Sleep: 800 calls; modes replay (50% fast / 50%
buffer), no_replay (fast only), lr0_replay (zero-learning graph). Evaluation after each cycle with
the fast store removed. Planned hyperparameters: lr = 0.5 for both arms, chosen before any
evaluation; stability pilot on seed 99 (wake loss only) passed, no retries.

## Validation (separate from learning quality): `validate.py`
One-step comparison with the analytic oracle on 30 dense random (non-one-hot) cases; finite
differences of the loss against the graph-implied gradient; 300-step trajectory; lr0 identity; graph
hashes; weight value audit (not ternary); AST allowlist audit of evaluator.run; forbidden
identifiers in runtime sources. `oracle.py` is imported only by validation and tests.

## Limits
Shown: a fixed neural graph can compute exact simultaneous SGD for a 2-layer (square-activation)
learner and a linear readout, and sleep replay with current labels consolidates overwrites with little
forgetting. Outside the graph: the persistence of learner state, the replay schedule and storage,
target encoding, and argmax decoding. Not ternary, not a transformer, no ReLU-derivative backprop,
not integrated with Tern. Held-out accuracy is chance (1/16): this measures recall, not generalization.
