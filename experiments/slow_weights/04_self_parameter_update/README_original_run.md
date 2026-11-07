# Self-parameter update: neural-computed updates written back into ACTIVE predictor tensors

**Distinction tested.** Previous folders passed the learner weights into a fixed circuit as
activations. Here each `SelfUpdatingModule` owns real parameter tensors (`W`, or `W1`,`W2`) that
the query path `predict(X)` uses directly as its layer matrices (`X @ W1.T`, square, `@ W2.T`).
There is no learner-state argument and no hidden carried copy.

During wake/sleep, one step is:
1. `parameter_read()` copies the current active tensors and the example into the update graph's stream.
2. `propose()` runs the PROTECTED compiled residual-ReGLU update graph (exact squared-error SGD,
   both layers simultaneously from pre-update values). The evaluator uses only `@`, `+`,
   `np.maximum`, and `*`.
3. `commit()` validates the shape and finiteness, then `np.copyto` writes the proposal into the SAME
   array objects (the ids and data pointers are verified unchanged). No arithmetic is done on values.

**What this is:** a self-updating *predictor* with a fixed, protected update engine. The memory
write is an explicit runtime action (`commit`). A pure fixed forward pass cannot mutate its own
constants; something must perform the write, as in any trainer. The difference from an optimizer is
that all gradient arithmetic is done by the neural graph, and the commit only copies.
**What it is not:** the update graph does not rewrite its own weights (its hash is constant). There is
no self-improving optimizer, it is not ternary, not a transformer, and not Tern.

Square hidden activation (not ReLU) in the two-layer arm, as in `compiled_multilayer`, so the
derivative is exact with multiplication. Both arms have 1,536 active parameters.

## Protocol (SYNTHETIC facts; seeds 0,1,2)
72 entities, 16 labels: 40 old, 12 new, 20 held-out. Wake: 3,000 self-update steps on old facts.
The fast store holds verified new facts. Sleep: 800 steps, 50% replay of old facts.

## Controls
- commit OFF on the same schedule from the wake checkpoint (proposals computed but discarded);
- an invalid proposal (NaN) is rejected atomically;
- resetting the active tensors to the pre-sleep snapshot restores predictions bit-for-bit;
- a fresh module is loaded from a checkpoint that contains the active tensors.

`validate.py`: proposals vs the analytic oracle (validation only), commit equality, 200-step
active-tensor trajectory, query-path vs graph prediction, and an AST audit separating the neural
evaluator from the parameter_read/commit ports.

Run: `sh run.sh`.
