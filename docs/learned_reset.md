# Learning what a reset must preserve

The colored-marker follow-up reaches **100% complete trajectories in all three
seeds**, with resets every one, two, or four steps. The reset retains the model's
predicted node plus one learned bit. Its code targets come from future model
behavior, without supplying color or shape labels to codec discovery.

This required changing the training method and decoder. The original hard-sign
straight-through estimator (STE) did not succeed; staging that same method alone
also did not solve the task.

## Task and failed trials

Eight nodes form a corridor followed by a color-dependent fork and two terminal
self-loops. An initial color cue matters at the fork; an independently varied
shape cue does not. The integer triadic model receives only node prediction
targets at eight successive steps. The 32 initial states exhaust all eight
nodes, two colors and two shapes. Scores below cover the 24 corridor states.
There is no held-out generalization claim.

The original jointly trained encoder, decoder and transition model reached
12/24 complete trajectories after 2,000 updates. Five of 32 cases were already
wrong before the first reset. Its first reset also erased the color distinction
at several nodes. Tests establish that future loss reaches the codec, so this
was not simply a disconnected gradient.

The hard bit used an identity STE. At the failed checkpoint we separately forced
each possible first bit and compared actual future node losses. The STE direction
disagreed with that finite-choice comparison in 10/16 delayed-decision cases,
including **8/11 cases with a correct prefix**. This measures a poor local
surrogate at this checkpoint; it does not establish an implementation bug or
prove that surrogate mismatch is the only cause.

Pretraining the internal transition for 2,000 updates gave 24/24 correct internal
trajectories. Freezing it and training only the original codec for another 2,000
updates reached 17/24. Separating the learning stages helped but was insufficient.

## Successful behavior-derived codec

1. Freeze the node-trained transition model.
2. During codec training, run observed hidden states forward for eight steps.
   Group states at the same node by their predicted future node sequences.
3. Retain an observed representative state for each group as its decoder output.
4. Train an integer perceptron to choose the group from the current normalized
   hidden state. At inference, use only the predicted node and this learned bit
   to select the representative state.

Discovery receives states, nodes and model predictions, not color, shape or
correct future labels. It finds two behavioral classes before the fork and one
after it. A linear encoder separates all 84 ambiguous-state training vectors in
each seed (34, 40 and 2 epochs respectively). The quadratic fallback is unused.
Inference performs no lookahead or oracle call; future rollouts are a training
procedure. The codec is fitted offline rather than through the recurrent STE.

The decoder is now a learned table of representatives per node and bit, rather
than the original shared linear bit decoder. Both retain one additional bit,
but the new decoder is more expressive. The node field, one-bit capacity and
eight-step discovery horizon are still designed choices. This is not autonomous
discovery of an arbitrary memory schema.

## Results and causal controls

| Evaluation | Seed 0 | Seed 1 | Seed 2 |
| --- | ---: | ---: | ---: |
| Learned reset every step | 24/24 | 24/24 | 24/24 |
| Learned reset every 2 steps | 24/24 | 24/24 | 24/24 |
| Learned reset every 4 steps | 24/24 | 24/24 | 24/24 |
| Replace learned code with constant code | 16/24 | 16/24 | 16/24 |
| Swap first code: original trajectory | 8/24 | 8/24 | 8/24 |
| Swap first code: opposite-cue trajectory, delayed cases | 12/12 | 12/12 | 12/12 |

Swapping codes between paired colors at the same node and shape redirects all
12 delayed cases to the opposite branch. Thus the bit causally carries relevant
information, rather than merely correlating with success. Post-hoc inspection
shows that it distinguishes color and ignores shape before the fork; the decoder
does not need the bit after the decision.

Seed 0 reuses the frozen transition from the staged trial, improving 17/24 to
24/24 by replacing its codec. Seeds 1 and 2 use independent 2,000-update internal
teachers. This establishes a successful alternative, not repaired STE learning.

All model, gradient, optimizer and codec arithmetic runs on CPU integers.
Floating-point values report loss/timing. The reset lookup is Python reference
execution, not a claim that this codec is already compiled into model weights.
Tests cover future-gradient flow, label non-leakage, codec inference-only guards,
and frozen weights. Raw successful and failed results are in
[results/learned_reset](results/learned_reset/); checkpoint binaries remain local.

## Reproduce

Use fresh output paths and the repository Python environment.

```sh
export TERN_NO_GPU=1 TERN_DEVICE=cpu
python -m triadic.learned_reset --seed 0 --mode learned --steps 2000 --out build/learned-reset/learned-s0.json
python -m triadic.learned_reset_staged --seed 0 --pretrain 2000 --reset-steps 2000 --out build/learned-reset/staged-s0.json
python -m triadic.reset_diagnostics --seed 0 --checkpoint build/learned-reset/learned-s0.npz --out build/learned-reset/failed-diagnostics.json
python -m triadic.behavior_reset --seed 0 --checkpoint build/learned-reset/staged-s0.npz --out build/learned-reset/behavior-s0.json
for seed in 1 2; do
  python -m triadic.learned_reset --seed "$seed" --mode internal --steps 2000 --out "build/learned-reset/internal-s${seed}.json"
  python -m triadic.behavior_reset --seed "$seed" --checkpoint "build/learned-reset/internal-s${seed}.npz" --out "build/learned-reset/behavior-s${seed}.json"
done
python -m pytest -q -n0 tests/test_learned_reset.py tests/test_behavior_reset.py
```

## Shared-codec follow-up

The [multi-task codec test](multitask_reset.md) trains one encoder across four
memory requirements and holds out starting combinations from codec fitting.
Three seeds reach 100% with resets every two/four steps; every-step resets reach
97.2%. The report separates codec transfer from teacher task acquisition.
