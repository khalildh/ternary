# Colored-marker memory: what a reset must preserve

This tiny controlled experiment follows the graph-loop comparisons in
[PR #490](https://github.com/khalildh/ternary/pull/490). The next move depends on
both the current node and an earlier red/blue marker. It tests the information
preserved by each feedback representation, not held-out language generalization.

## Task and model

Nodes 0 through 5 form a shared corridor. At junction 5, red selects terminal 6
and blue selects terminal 7. Both terminals self-loop. A neutral/missing cue
defaults to terminal 6. Only the initial embedding contains the cue: there is one
token, frozen zero attention, no history cache, and no later marker input.

The learned model is a shared integer triadic FFN with D=16 and F=8, unrolled for
eight steps. It has 2,736 parameter elements, including 1,296 learned FFN/gain
elements. Attention, node/cue embeddings and the joint readout remain fixed.
Training uses integer forward/backward and SRM updates for 2,000 updates, batch
24, with a shuffled exhaustive batch of every possible `(node, cue)` initial
state. Intermediate joint node/cue targets supervise all eight steps but never
replace the recurrent state. FFN residual scale is Q16 65536 throughout.

The cue has three values: neutral, red, blue. Neutral states are included during
training, so a node-only reset is not an unseen embedding. All feedback modes use
the same trained weights within each seed; no reset-aware retraining is used.

## Feedback comparison

- **Internal:** retain the evolving full 16-value vector.
- **Hybrid every four:** retain that vector for four steps, then replace it with
  the embedding of the predicted node and a neutral cue.
- **Node-only discrete:** perform that information-losing reset every step.
- **Richer discrete:** reset every step to the model's own predicted `(node, cue)`.

Resets use the joint readout's argmax. Node-only modes remove the cue field from
that prediction; richer modes retain it. No reset receives a ground-truth node
or marker. Predictions are recorded before resetting. Reset execution is an
explicit integer argmax/embedding lookup, not a compiled weight-only circuit.

Two timing cases use balanced red/blue inputs:

```text
Decision before reset:
start 3 → 4 → junction 5 → terminal 6/7 → terminal → RESET → ...
                             step 3

Decision after reset:
start 0 → 1 → 2 → 3 → 4 → RESET → junction 5 → terminal 6/7 → ...
                                                   step 6
```

## Results

All three independently trained seeds gave the following complete-trajectory
accuracy. Final-node accuracy was identical. Each timing case has two possible
inputs per seed, so 100% means 6/6 and 50% means 3/6; these are exhaustive finite
cases, not estimates from a large held-out benchmark.

| Feedback | Decision before four-step reset | Decision after four-step reset |
| --- | ---: | ---: |
| Internal | 100% | 100% |
| Hybrid every four | 100% | 50% |
| Node-only discrete | 50% | 50% |
| Richer discrete | 100% | 100% |
| Hybrid every two (earlier erasure control) | 50% | 50% |
| Richer hybrid every four (rescue) | 100% | 100% |

Across all six corridor starting nodes and both marker colors, each seed scores
12/12 for internal, 10/12 for hybrid-four, 7/12 for node-only discrete, 12/12 for
richer discrete, 8/12 for hybrid-two, and 12/12 for richer hybrid-four.
Node-only succeeds for both colors when starting directly at the junction,
because the decision happens before its first reset.

The paired trajectories expose the failure directly. In the delayed case,
node-only and hybrid-four both produce `1,2,3,4,5,6,6,6` for red and blue. Internal
and richer feedback instead produce terminal 7 for blue. Richer hybrid-four
rescues that failure using the model's own cue prediction.

## What this establishes

The trained model carries task-relevant cue information internally while
performing the learned transitions. Removing it
before the decision destroys the ability to distinguish otherwise identical
states. Keeping it until after the decision, or retaining it explicitly in the
discrete state, preserves correct behavior.

This is not evidence that latent state is inherently superior to discrete state:
the richer discrete interface matches internal execution exactly on this task.
It shows why a reset representation must include the information needed later.
The task and readout deliberately expose a cue field; this is a small learned
mechanism demonstration, not discovery of an unanticipated agent capability.

## Validation and reproduction

Tests verify paired routes, exact cue removal/preservation at reset boundaries,
zero frozen attention, unchanged predictions when all diagnostic targets are
replaced, unchanged weights during inference, and rejection of training with
resets enabled. The existing 24 CPU checks plus two marker checks pass (26 total).
The experiment also checks target non-leakage for every feedback mode in every
trained seed. All arithmetic in the model is integer; reported losses use floats.

[Raw seed results](results/colored_marker_feedback/) contain training histories,
every predicted node/cue trajectory, source hashes and final training-state
hashes. Checkpoint binaries remain local reproducible outputs.

```sh
TERN_NO_GPU=1 TERN_DEVICE=cpu python -m pytest -q -n0 \
  tests/test_marker_memory.py tests/test_step_loops.py \
  tests/test_hybrid_step_loops.py tests/test_looped_triadic_ffn.py
for seed in 0 1 2; do
  TERN_NO_GPU=1 TERN_DEVICE=cpu python -m triadic.marker_memory \
    --seed "$seed" --out "build/marker-memory/s${seed}.json"
done
```
# Follow-up: learned preservation

[Learning what a reset must preserve](learned_reset.md) removes explicit cue
supervision, records failed STE trials, and learns a one-bit codec from future
node behavior. All three seeds reach 100% with the new codec.
