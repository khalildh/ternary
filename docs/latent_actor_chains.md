# Latent/discrete graph recurrence with compiled actors and tools

The [neural instruction/request follow-up](neural_actor_requests.md) replaces
this experiment's fixed serializer with neural field reads and a trained request
decoder. This document records the original supplied-program baseline.

This experiment connects the **actual query-vector hybrid** from the
[128-node experiment](results/step_supervised_loops/nodes128/README.md) to the
existing compiled actor controller and combined skill bundle. It does not reset
or compact actor token caches. A suspended recurrent computation retains its
integer latent query while a child actor executes. When resumed, every second
transition replaces only that query with the embedding of its own predicted
instruction node.

## Completed results

All **4,032 integer-CPU episodes** completed. Complete-chain success:

| Calls | Internal only | Discrete every step | Hybrid every 2 |
|---|---:|---:|---:|
| 2 | 190/192 | 192/192 | 192/192 |
| 4 | 20/192 | 192/192 | 192/192 |
| 5, 7, 8, 12, 16 (each) | 0/192 | 192/192 | 192/192 |

Each denominator is 64 distinct cases repeated across three transition seeds,
not 192 independent programs. The hybrid executed 10,368 successful skill calls
across all ten operations, including filesystem persistence and both VM programs.
All 42,489 explicit-state preservation checks passed, with zero forbidden
cross-actor attention entries. Sixteen targeted CPU regression tests passed.

The actual latent/discrete hybrid therefore works in this structured actor/tool
executor without retraining. It **does not outperform discrete-only feedback**
here. This task does not require additional information to survive in the latent
vector: program identity is recoverable from the predicted node, and the actual
tool result and filesystem remain explicit state. The fixed request serializer
also makes this an easier interface than the previous learned token-by-token
root policy; the comparison below is between feedback modes, not those policies.

```
Fixed, randomly addressed program graph
                  ↓ attention each iteration
Latent root query → shared transition → predicted instruction / terminal
       ↑                                    │
       │                            fixed request serializer
       │                                    ↓
       │                        compiled actor spawn / private child
       │                                    ↓
       │                    learned child decoder + compiled skill
       │                                    ↓
       │                        compiled return / actual scalar
       │                                    │
       └─ retain latent, or re-embed own predicted node every 2 steps
```

## Protocol

Three frozen four-step-trained 128-node transition checkpoints are tested with
internal-only recurrence, discrete feedback every step, and hybrid feedback
every two steps. All three conditions within each seed use identical weights
and the trained residual scale (Q16 32768). The same frozen shared actor decoder
publishes the child results in every condition. **There is no new training.**

Each condition runs the existing 64 held-out graph-fuzzer cases at each of
2/4/5/7/8/12/16 calls. Input instruction addresses are randomly permuted within
a 128-node cycle, identically across conditions and seeds. The program provides
instruction payloads, a start node and a marked terminal node. The learned
transition must follow the supplied edges; it receives no intermediate node
targets. Completion depends on predicting the terminal, not on a host loop
counting the requested calls. A 33-transition ceiling only terminates failures.
An L-call success therefore requires **L+1 correct transitions**, including the
terminal prediction. This differs from scoring only L graph hops.

The executable payload contains only operation and right argument, **not** the
oracle result or expected filesystem. The next left argument is the actual
numeric payload returned by the preceding child through the compiled mailbox
protocol. All child responses use the raw numeric codebook; the fixed root
publisher maps the last actual return into the requested final codebook.

The child decoder generates its own publication tokens. The compiled skill
provides exact execution of calculator add/subtract/multiply, two-element
minimum/maximum, in-model filesystem write/read/delete, and the bounded VM's
sum/Fibonacci programs. The VM still executes instruction tables, not arbitrary
user-supplied bytecode. Filesystem slots persist across calls.

Success requires every ordered child request and argument, every compiled skill
result, the final filesystem, final published answer and halt to be correct.
Prediction paths are scored separately. Dataset oracle values are used only
after execution by the judge. Errors and unsuccessful trajectories are retained.

## What is and is not preserved

Only the root query vector is projected at a hybrid reset. Actor owner/depth,
serial IDs, mailbox/copy registers, permissions, token history, all child and
parent decoder K/V caches, and filesystem data/presence remain intact. Their
digest is checked before and after every resumed latent transition. The next
iteration cannot run until the child returns. The separate scalar accumulator
holds that actual return; resets do not discard it.

This is a serial chain through real bounded child actors, not a concurrent
scheduler or a test of learned per-child latent state. The program's control
flow is unconditional; tool results affect subsequent arguments, not branches.

## Scope of the result

The result table and full compressed episode records are in
[results/latent_actor_chains](results/latent_actor_chains/README.md).

This is a **structured program executor combining two frozen learned networks**:
the graph transition selects the next instruction, and the existing actor
decoder publishes child results. The fixed Python adapter serializes the selected
instruction into protocol tokens, carries the actual scalar return, and performs
the final codebook mapping. Actor transitions, isolation and skill semantics
remain the existing compiled circuits. The composed executor has **not** been
lowered into one exported recurrent network.

The root no longer learns to generate the multi-token request or final publication
from the original autoregressive prompt. Consequently, this is not a matched
accuracy comparison against the previous autoregressive actor policy, nor a
claim that it has learned arbitrary tool selection or natural-language planning.
It tests whether the successful latent/discrete transition contract survives
integration with actual actor calls and stateful compiled tools.

The transition weights were trained on four-hop graph following; the child
checkpoint came from the earlier mixed-skill curriculum with lengths up to eight.
Lengths 5/7/12/16 were held out in that curriculum. Node identities and fixed
query/value routes are supplied, as in the original hybrid experiment. Reusing
the existing cases provides continuity, but is not an untouched final benchmark.

## Validation and reproduction

The interleaved stream matches the full recurrent forward's integer logits at
every tested iteration for reset intervals 0/1/2. Existing tests also cover
0/1/2/4/8 at both 16 and 128 nodes. Model matrix operands are checked as integers;
the sparse CPU multiplication path is exact against dense integer reference.
Timings are descriptive because the three evaluation processes run concurrently.

Infrastructure tests use supplied node traces and exact publication of actual
circuit results to isolate actor/filesystem preservation. These are not counted
as learned successes. Causal controls force an incorrect terminal prediction
(which must really halt early) and alter an actual child return (which must
change the next argument). Poisoning all expected results leaves the executed
requests, events, filesystem, answer and latent states unchanged. All 17 latent
query states in the 16-call infrastructure test match a full recurrent forward.
No checkpoint is updated during evaluation.

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1 PYTHONPATH=build/step-loops-deps:.
for seed in 0 1 2; do
  python -m tfs.latent_actor_chains --seeds "$seed" --count 64 \
    --out "build/latent-actor-s${seed}"
done
python -m tfs.latent_actor_report --runs build/latent-actor-s{0,1,2} \
  --out docs/results/latent_actor_chains
env -u TERN_NO_GPU python -m pytest -q -n0 tests/test_latent_actor_chains.py \
  tests/test_large_graph_loops.py tests/test_hybrid_step_loops.py
```

Requires the three archived-protocol graph checkpoints, the compiled combined
skill dataset, and the earlier trained shared actor checkpoint at the command's
documented defaults. Regression tests construct their own small circuit fixture
when the dataset is absent; they do not require trained checkpoints.
