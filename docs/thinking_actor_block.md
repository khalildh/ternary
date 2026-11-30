# Internal transformer iterations before actor requests

This follow-up adds a second, inner loop to the [joint actor block](joint_actor_block.md).
The outer loop advances through tool calls. The inner loop repeatedly applies
the same attention + triadic FFN weights **before emitting any request tokens**.

```
stable instructions + current actor working state + actual previous result
                                  │
                       initialize nine query states
                                  │
                 ┌── shared attention + triadic FFN ──┐
                 │                                    │
                 └── normalized latent query states ──┘  repeat K times
                                  │
                        last iteration's predictions
                         ├─ next PC / root working state
                         └─ request tokens
                                  │
                       compiled actor and tool execution
                                  │
                          actual returned result ↺
```

There are **1, 2 or 4 internal iterations**, fixed per condition. Intermediate
PC/token predictions are not executed, fed back as discrete tokens, or used to
select an instruction row. The internal state consists of all nine latent query
rows. Each iteration rereads the same complete instruction memory. Original
input features are retained as an anchor; normalized latent query outputs are
added before the next application of the shared block. Fixed value, codebook,
role, mode and memory-key ports are not overwritten by that carry. The memory
rows themselves remain unchanged.
Attention retains the original causal ordering, with the PC query before the
eight output queries; this is not unrestricted bidirectional slot attention.

The last iteration's PC-query vector becomes the root's working state for the
next tool call. The same K-iteration computation also generates child replies,
with a private child state and actual compiled result. All conditions retain
369,408 learned matrix/gain entries: extra iterations add computation, not
separate layer weights. The CPU executor still drives both loops.

## What “hybrid versus discrete” means here

Both conditions use continuous latent states **inside** each request's thinking
loop. They differ only between completed tool calls:

- Discrete-only resets the root working vector from its own predicted PC after
  every call.
- Hybrid retains that latent vector between calls and resets every two calls.

Neither condition receives a gold PC, repaired request, or expected tool result
at evaluation. The existing compiled actor controller, permission masks,
filesystem and VM execute the final predicted requests.

## Controlled continuation pilot

All conditions start from the same seed-zero final checkpoint of the previous
joint model, including the one-iteration control. Each receives 1,000 additional
integer CPU updates with a fresh optimizer, identical minibatches and schedule,
and batch size four. This is a **single-initialization continuation pilot**, not
three independent training seeds or a from-scratch comparison. We chose seed
zero before evaluating this follow-up, not the best seed of the previous study.

Training unrolls two outer calls. Each call now contains K applications of the
shared transformer block. Only the final internal iteration receives output
labels; its loss propagates through earlier internal states, their normalization,
the repeated input anchor, and the previous call. This retains the previous
per-call supervision while allowing latent internal computation without
requiring intermediate answers to already be correct. PC gradients retain the
previous factor of four. True external result ports are supplied in supervised
training; free evaluation uses actual compiled returns.

Equal update counts give the looped conditions more compute. This experiment
measures the resulting behavior and reports training operation counts; it does
not establish an improvement per FLOP or compare against a wider compute-matched
model. Timing is recorded under concurrent CPU workloads and is not an isolated
speed benchmark.
The measured training matrix-call counts were 44,000, 88,000 and 176,000 for
K=1, 2 and 4. Recorded wall times were approximately 186, 351 and 915 seconds.
The supplied programs ask for one instruction lookup and protocol conversion
per request. They do not inherently require several reasoning steps before a
single tool call. Consequently, a negative result here would not establish that
internal recurrence is unhelpful on tasks that require such computation.

Simply adding loops at inference was not already reliable. Before continuation,
the development probe scored 45/45 second-call request frames at K=1, 5/45 at
K=2 and 15/45 at K=4. That probe uses training-source programs and correct external
result ports. We therefore train the looped conditions rather than presenting
extra untrained passes as extra reasoning ability.

## Results

All three conditions and all **2,688 free actor episodes** completed evaluation.
Each denominator below contains 64 programs at each of seven lengths, using
one trained checkpoint per internal-loop condition.

| Internal iterations | Discrete complete | Hybrid complete | Discrete correct request chains | Hybrid correct request chains |
|---|---:|---:|---:|---:|
| 1 | 218/448 | 205/448 | 435/448 | 414/448 |
| 2 | 168/448 | 126/448 | 376/448 | 264/448 |
| 4 | 190/448 | 111/448 | 398/448 | 246/448 |

**Extra internal iterations did not improve this continuation pilot.** Four
iterations performed better than two with discrete outer feedback, but both
were worse than the equally trained one-iteration control. Hybrid outer
feedback was worse at every internal depth, with additional request failures
on longer chains. The scores include correct final answer encoding, filesystem,
tool results and halt; correct request chains alone are reported separately.

Final-answer encoding remains a major weakness, but it is not the whole
explanation for the looped conditions. At K=1, 217 discrete and 209 hybrid
failures had correct requests, filesystem and halt but a wrong final answer.
The corresponding counts were 208/138 at K=2 and 208/135 at K=4. The decline in
correct request chains shows that extra iterations also harmed execution
reliability in this training regime.

The common checkpoint **before** this continuation scored 255/448 discrete and
252/448 hybrid complete successes. Even the one-pass continuation regressed.
Thus this is not an optimized training recipe, and these results should not be
read as a general verdict against looped transformers. They establish the
implementation and expose a training problem: simply adding repeated internal
computation and 1,000 supervised continuation updates did not improve this
already capable transition. No held-out score was used to choose a different
checkpoint or discard a condition.

The evaluator recorded **98,408 block iterations**, with exactly K iterations
per model call. All **27,721** calls in the K=2/4 conditions changed their internal
state across iterations. All **42,211** explicit actor-state checks passed,
with **zero cross-owner visibility violations**, and the runs executed 19,782
compiled tool events. These are implementation/isolation checks, not substitutes
for the lower task-success scores above.

Complete per-length results, all internal-state/episode traces, training
histories and before/after ablations are in
[the result archive](results/thinking_actor_block/README.md).

In the final development probe, first/second-call request-frame accuracy was
73/73 and 45/45 at K=1; 72/73 and 43/45 at K=2; and 70/73 and 44/45 at K=4.
Root-finish accuracy across both steps was 26/54, 22/54 and 26/54 respectively.
Child publication scored 29/29, 29/29 and 28/29. These probes use correct external
result inputs, so they do not replace the free complete-chain evaluation.

An inference ablation removes the extra internal iterations **without changing
the trained weights**. Truncating the K=2 model to one pass lowers its second-call
request accuracy from 43/45 to 39/45 and root-finish accuracy from 22/54 to 15/54.
Truncating the K=4 model to one pass changes those scores from 44/45 to 43/45 and
26/54 to 22/54. Thus the trained models make some use of their extra passes;
that is distinct from outperforming a separately trained one-pass model.

## Validation and reproduction

One-iteration training must match the original joint model bit for bit,
including gradients and optimizer state. Two- and four-iteration dense/sparse
integer paths must also match exactly. Tests verify that intermediate iterations
have no direct labels, still receive recurrent gradients, preserve external
ports, and reread unchanged instruction memory.
All **34 targeted and regression CPU tests passed**, including four tests of
the new internal-loop path.

The free evaluator reuses the original compiled actor execution and complete
chain judge. It records internal-state hashes at every iteration, verifies
exactly K block executions per model call, checks explicit actor state around
the complete refinement loop, and records owner-mask violations. Final outputs
are judged on all 64 programs at each of 2, 4, 5, 7, 8, 12 and 16 tool calls, for
both outer feedback modes. This remains the same bounded ten-operation supplied
program task, including four-slot in-model filesystem and compiled VM tables;
it is not open-ended language planning.

With `TERN_DEVICE=cpu`, `TERN_NO_GPU=1`,
`PYTHONPATH=build/step-loops-deps:.`, and BLAS/OpenMP threads set to one:

```sh
python -m tfs.thinking_actor --out build/thinking-actor-k2-s0 \
  --iterations 2 --steps 1000 --seed 0
python -m tfs.thinking_actor_eval \
  --checkpoint build/thinking-actor-k2-s0/model.npz \
  --out build/thinking-actor-eval-k2-s0 --count 64
```

Repeat K=1 and K=4. Use the existing fuzzer corpus and compiled bundle in
`build/actor-graph-curriculum-v2`; the common initialization is
`build/joint-actor-normalized-s0/model.npz`. The latter is reproduced by the
previous joint-block experiment.
