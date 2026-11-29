# Integer attention loops, transition supervision, and discrete state resets

The [colored-marker follow-up](colored_marker_feedback.md) tests a task where a
node-only reset discards information needed later, with richer discrete feedback
and reset-timing controls.

This follows [PR #485](https://github.com/khalildh/ternary/pull/485) and the earlier
[looped-hops work](https://github.com/khalildh/ternary/blob/looped-hops/docs/hops_loop.md).
The comparison separates repeated attention from intermediate supervision. All
18 scratch-training runs completed: six conditions, three seeds, 2,000 updates
each. The attention-plus-trace condition achieved 100% at the tested depths
1/2/4/8/12 in all three seeds. Neither ingredient alone achieved chained lookup.

At 50 transitions, uninterrupted latent recurrence degraded. The follow-up holds
the successful checkpoints fixed and inserts discrete prediction resets every
1/2/4/8 steps. Every reset interval recovered 100% correct complete 50-step
trajectories on all 512 cases in each of three seeds, without retraining. Resets
also work inside a single recurrent forward. See
[the recorded tables and raw data](results/step_supervised_loops/README.md).

## What the model receives and learns

Each example supplies a fresh directed cycle on 16 named nodes, represented as
16 memory cells plus a query cell. A memory cell's fixed source-ID coordinates
identify its node; its token encodes the successor. The query token encodes the
starting node. The target after r iterations is the node r edges away. Graphs
are generated afresh during training, rather than learned as facts in the weights.

This is a deliberately **structured transition task**, not raw-text parsing:

* D=32, two attention heads, triadic branch width F=16 (wider control F=19),
  vocabulary 16, sequence length 17, batch 8, integer KVQ=4 and CQ=45.
* Embeddings/readout are fixed node encodings. Query/value routing and the
  attention output projection are fixed. Source identity is explicit; RoPE is
  the identity. The graph memory is restored after each iteration, and backward
  does not propagate through these overwritten memory states.
* The learned parts are the 16×16 key-matching submatrix, the triadic FFN's
  projections and cube, and its normalization gain: 9,504 learned parameters
  within 13,920 master weight/gain elements. F=19 has 13,056 learned / 17,472 total.
* Q/V routes, embeddings, readout and other fixed parameters are protected from
  optimizer updates. The correct key match is **not** initialized as an oracle.
* Every recurrent iteration uses the same parameters. Internal query states are
  the model's own integer vectors. Intermediate target nodes never replace them.

The code uses the existing hybrid reference's full attention and triadic FFN.
Virtual layer indices share layer-zero parameters; backward sums their gradients
before one SRM update. Full attention is recomputed from the evolving query in
the block-loop conditions. FFN-only conditions read memory once and then repeat
the FFN, matching #485's recurrence exactly before the common structured wrapper.
FFN residual deltas use Q16 floor(1/sqrt(K)); K=4 uses 32768. Repeated attention
residuals retain the ordinary block rule. Thus this tests a particular loop
architecture, not every possible normalization/scaling scheme.

## Training controls

| Condition | Attention passes | FFN passes | Supervision |
| --- | ---: | ---: | --- |
| ffn-final | 1 | 4 | Fourth answer only |
| ffn-trace | 1 | 4 | Each of four answers |
| block-final | 4 | 4 | Fourth answer only |
| block-trace | 4 | 4 | Each of four answers |
| wide-ffn-trace | 1 | 4, F=19 | Each of four answers |
| onehop-trace | 1 | 1 | One-hop answer |

All conditions see identical graph/query streams for each seed and the same
evaluation cases. Trace loss gradients are averaged over the four steps, not
summed at four times the scale; trace supervision still supplies four times as
many labels, which is the intended experimental factor. Both recurrent variants
backpropagate through their own intermediate states; no teacher-forced states
are fed into the recurrent computation.

The wider FFN control approximates full-block compute: 56,256 versus 57,600 dense
matrix MACs per token (2.33% less). The ordinary FFN loop uses 42,048. These counts
include QKV/O, attention score/value products and FFN matrices, but exclude norms,
code formation, readouts, and backward. They are not latency matches. All four-step
conditions compute the same per-iteration diagnostic readouts, including a
redundant final readout in the reference. The one-hop control has a smaller
training compute budget and explicitly uses predicted-node feedback at inference.

Each condition trains from scratch for 2,000 updates, batch 8: 16,000 input tasks,
272,000 input positions; 16,000 labels for final-only/one-hop, 64,000 for trace.
Seeds 0/1/2 use data seeds 10000/10001/10002. SRM uses the reference's default
integer learning rate 8589935 (Q32), 20 warmup steps and its cosine schedule.
Evaluation seed 712345 produces 512 cases, checked disjoint from all training
cases in each run. Hashes verify matched streams and evaluation sets.

An unstructured development pilot failed one-hop learning. A separate structured
seed-99 pilot learned one hop at 100%, and a 500-update block-trace pilot reached
82.8% at four hops but failed longer chains. These pilots informed the structured
protocol; they are not included in the three-seed averages. No final checkpoint
was selected using held-out scores: every run uses its last scheduled update.

## Depth and causal checks

Training uses four hops (one for the one-hop control). Evaluations score depths
1,2,4,8,12 and the correctness of the entire intermediate trajectory. Longer
evaluation retains the **trained residual scale**, rather than changing it with
the requested depth.

For block-loop checkpoints, an intervention zeros the attention output projection
after the first iteration. It preserves the first read, FFNs and checkpoint.
Removing later attention reads collapses the successful block-trace models'
four-hop accuracy to 4.10%, 1.56%, and 0.20%, while one-hop stays at 100%.
This provides causal evidence that subsequent reads matter in this setup.

## Hybrid internal/discrete recurrence

The hybrid is **inference on the same block-trace checkpoints, with no retraining**:

```text
shared attention + FFN → shared attention + FFN → ...
                          every m iterations:
                          state := embedding[argmax(node scores)]
                          continue the same recurrent forward loop
```

The reset happens inside `HybridTrainer._ffn_forward`, not by asking an external
model to supply a correct answer. The readout is scored before resetting. Only
the query row is reset; graph memory stays unchanged. The reset is an explicit
integer argmax and embedding lookup in the executor, **not a newly compiled
weight-only circuit**, and no gradient through this hard selection is claimed.
Training with resets is explicitly disabled.

The independently implemented chunked version ends a model call at each reset,
feeds its own predicted token back, and starts the next chunk. Tests compare the
internal version against that implementation and verify that changing target
labels does not change predictions. A full paired run compares both on the same
checkpoints/cases. This isolates resetting from differences in training, weights,
initialization, total attention iterations, and FFN scale.

The 50-step follow-up uses 512 fresh-seed cases (913572), scoring **every** step.
These are repeated traversals of **16-node cycles**, not chains of 50 distinct
nodes. Final-node accuracy alone can hide an earlier error; complete-trajectory
accuracy is reported separately. This is evidence about long-execution stability
within the trained vocabulary and graph format, not arbitrary reasoning depth.

### Longer execution: 100 and 1,000 steps

The [long-execution follow-up](results/step_supervised_loops/long_execution/README.md)
compares uninterrupted internal recurrence, discrete-only feedback every step,
and hybrid resets every 2/4/8 steps using the same four-step-trained checkpoints.
It also retains the separately trained one-hop discrete control. Each condition
uses 512 cases per seed, all three seeds, unchanged trained residual scales and
integer CPU execution. Complete-trajectory scores accompany final-node accuracy;
the first 100 per-step counts are checked against the separate 100-step run.
These remain repeated traversals of 16-node cycles, with no further training.

All three hybrid intervals and same-checkpoint discrete-only feedback achieved
100% correct complete trajectories at both depths in all seeds. Internal-only
recurrence completed 0/103/30 of 512 trajectories at 100 steps and 0/3/0 at 1,000
steps (seeds 0/1/2). Periodic resets therefore extend reliable execution for these
checkpoints, but show no accuracy advantage over resetting every step on this
task. The intervention establishes the benefit of resetting; it does not directly
identify which latent-state components cause uninterrupted recurrence to fail.

## Integer execution and validation

The reference normally uses float64 BLAS for some exact integer products. #485's
original description of floats being used only for reports overstated its physical
execution path. Here `integer_matmuls()` replaces both shortcuts with int64 matrix
products, rejects floating matrix operands, and restores the original functions
after use. Tests compare full training-state hashes against the exact BLAS path.
Weights, activations, gradients and SRM updates use fixed-point integer arithmetic;
reported losses/timings use floating point. Weights have int16 masters/int8 forward
values, not an all-ternary parameter constraint. No GPU backend is used.

All 24 CPU tests passed. Checks cover previous-FFN parity at K=1/2/4, tied versus untied full-block gradient
aggregation, label non-leakage, immutable memory/fixed routes, one optimizer update
per batch, strict integer versus exact BLAS parity, and internal versus chunked
resets. The reference is Python/NumPy; timings are not native Tern kernel results.
Tests and experiments run in an isolated worktree; production trainer code is
unchanged. This PR builds on the FFN hooks introduced by #485.

## Reproduce

```sh
TERN_NO_GPU=1 TERN_DEVICE=cpu python -m pytest -q -n0 \
  tests/test_step_loops.py tests/test_hybrid_step_loops.py tests/test_looped_triadic_ffn.py
python -m triadic.step_loops_suite --out build/step-loops-main --steps 2000 --seeds 0 1 2
python -m triadic.hybrid_step_loops --checkpoints build/step-loops-main \
  --out build/step-loops-internal-hybrid50.json --execution internal
python -m triadic.hybrid_step_loops --checkpoints build/step-loops-main \
  --out build/step-loops-hybrid50.json --execution chunked
python -m triadic.hybrid_step_loops --checkpoints build/step-loops-main \
  --out build/step-loops-onehop50.json --pattern onehop-trace --intervals 1 --execution chunked
```

The suite saves local checkpoints and records their hashes; weights are not added
to git. Output paths must be fresh. Resumption requires an unchanged protocol and
source hashes. Results retain all seeds, including failed learning runs.

## Larger graphs and learned reset state

The [128-node, 1,000-step comparison](results/step_supervised_loops/nodes128/README.md)
is complete across three seeds and 512 graphs per seed. Discrete feedback and
hybrid resets every two steps achieve 100% complete trajectories. Internal-only
and reset intervals four/eight achieve 0% complete trajectories at 1,000 steps;
internal-only is already imperfect at four steps. These are separately retrained
128-node models, not size transfer from the 16-node checkpoints.

The [actor/tool integration](latent_actor_chains.md) reuses those frozen
128-node transition weights to select instructions in structured programs,
interleaving latent recurrence with compiled actor calls and stateful tools.

The [learned-reset experiment](learned_reset.md) diagnoses the failed hard-bit
surrogate and learns a replacement codec from future behavior. All three seeds
reach 100% on the exhaustive marker task without giving codec discovery color
labels. The report includes failed trials, the changed decoder, and code-swap
controls.
