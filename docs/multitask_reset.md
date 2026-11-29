# Shared reset codec across memory tasks

This experiment keeps looping the same learned integer triadic transition block.
Resets every one, two or four iterations replace its hidden state; they do not
replace recurrence with a one-shot lookup of the final answer.

## Protocol

One teacher handles four tasks on the same corridor: branch according to color,
shape, their XOR, or their joint value. The first three require two possible
futures; the last requires four. An independent nuisance bit never changes the
answer. The task instruction and cues appear only in the initial observation.
Attention is frozen to zero, so there is no history or external cue reread.
The teacher has a 24-dimensional state, triadic width 16 and eight shared-block
iterations. Only node targets supervise task learning.

The teacher trains for 3,000 integer CPU updates, minibatch 32, on all 320 initial
states. This deliberately separates task acquisition from codec transfer. For
codec training, the combination `2*color + shape == (node + task) % 4` is held out:
80 initial states, including both nuisance values. The remaining 240 initial
states and their internally generated trajectories provide discovery data.

Discovery receives only nodes, hidden states and the frozen teacher. Eight-step
predicted future traces define state classes at each node. An observed state
represents each class. One shared integer multiclass perceptron predicts the
class, with a linear attempt followed by quadratic features if needed. Unlike
the previous one-bit test, the number of classes is measured from observed
behavior rather than fixed at two. This is still a finite representative table,
not an unrestricted decoder for arbitrary new tasks.

Evaluation compares internal-only recurrence, learned resets at intervals 1/2/4,
constant-code resets, and node-only resets. It separately scores codec-training
and held-out initial combinations, and breaks held-out performance down by task.
A complete trajectory requires all eight node predictions to be correct.
Terminal-start cases are excluded from the headline accuracy, leaving 144
training and 48 held-out corridor cases per seed.

## Scope

These are held-out **initial combinations for the codec**, not unseen teacher
training data, new task definitions, or new nodes. Training and held-out
trajectories can converge on the same future states. Therefore success would
support codec transfer across starting combinations within a learned task
family, not broad task generalization. Failure can arise from the teacher,
future-class discovery, classifier fitting, or closed-loop reset execution;
separate internal accuracy and encoder fit statistics distinguish these stages.

All tensor and classifier arithmetic is integer CPU arithmetic. Timing and loss
reports use floating-point scalars. The shared production trainer is unchanged.

## Reproduce

```sh
export TERN_NO_GPU=1 TERN_DEVICE=cpu
for seed in 0 1 2; do
  python -m triadic.multitask_reset --seed "$seed" --steps 3000 \
    --out "build/multitask-reset/s${seed}.json"
done
python -m pytest -q -n0 tests/test_multitask_reset.py
```

The tasks all reduce to a later branch choice. A successful codec may therefore
retain an early branch commitment rather than separately preserve the original
cues. That is valid for these tasks, but does not establish a memory mechanism
for future questions whose requirements are unknown when the reset occurs.

## Completed results

All three teachers achieve 100% complete trajectories. On the 48 held-out
corridor combinations per seed, results are:

| Feedback | Seed 0 | Seed 1 | Seed 2 | Pooled |
| --- | ---: | ---: | ---: | ---: |
| Internal only | 48/48 | 48/48 | 48/48 | 100% |
| Learned reset every step | 46/48 | 46/48 | 48/48 | 97.2% |
| Learned reset every 2 steps | 48/48 | 48/48 | 48/48 | 100% |
| Learned reset every 4 steps | 48/48 | 48/48 | 48/48 | 100% |
| Constant code, every 2 steps | 30/48 | 30/48 | 30/48 | 62.5% |
| Node-only reset every step | 24/48 | 24/48 | 24/48 | 50% |

Every learned reset mode also achieves 144/144 complete codec-training
trajectories in every seed. The four held-out failures with every-step resetting
are all on the joint-cue task. This is evidence of a transfer gap despite perfect
encoder fit, not an underlying teacher error.

All seeds discover four future classes at nodes 1–5 and one at terminal nodes.
Node 0 has only three observed classes because its fourth joint combination is
held out and no trajectory enters node 0; runtime resets happen after a step.
The maximum four-way code corresponds to two bits. Linear encoder fitting leaves
66/73/36 training-state errors; quadratic features reduce these to zero after
146/265/137 epochs. These are shared encoders, not separately fitted task codecs.

This supports transfer of a behavior-derived reset across unseen initial
combinations within this task family. It does not show that resetting improves
accuracy over internal recurrence here: internal recurrence is already perfect.
Neither does it establish transfer to an unseen task family.

[Raw results and task breakdown](results/multitask_reset/README.md) include all
three seeds, failures and checkpoint hashes. Validation: 36 CPU tests passed.
Regenerate the results archive with:

```sh
python -m triadic.multitask_reset_report --runs build/multitask-reset \
  --out docs/results/multitask_reset
```

The [delayed-query comparison](delayed_query_reset.md) removes the single early
branch-answer shortcut and adds integer QBI and SR adaptations, with explicit
fidelity and training-budget limitations.
