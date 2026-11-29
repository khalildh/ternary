# Selective resets at actor/tool boundaries

The [latent/discrete actor follow-up](latent_actor_chains.md) instead carries a
real query vector between tool calls and resets that vector from its own node
prediction. It does not compact or replay the actor caches described here.

This experiment compares **discrete result feedback with and without a parent
cache reset**. Both models use the shared-transition architecture, the same
combined calculator/list/filesystem/VM bundle and the same graph-fuzzer roots
and held-out cases as `actor_graph_curriculum.md`.

## Completed results

Both models finished 6,000 updates and **293,030 supervised tokens**. The final
sampled action-batch losses were **0.485285 without reset** and **0.202755 with
reset**. These are training losses, not held-out scores.

| Calls | Length status | No-reset training/inference | Reset training/inference |
|---|---|---:|---:|
| 2 | Trained; held-out shapes | 3/64 | 45/64 |
| 4 | Trained; held-out shapes | 0/64 | 18/64 |
| 5 | Held out | 0/64 | 0/64 |
| 7 | Held out | 0/64 | 0/64 |
| 8 | Trained; held-out shapes | 0/64 | 0/64 |
| 12 | Held out | 0/64 | 0/64 |
| 16 | Held out | 0/64 | 0/64 |

**Resets help the matched short-chain pilot, but do not solve length
generalization or reliable eight-call execution.** This does not support
replacing the earlier model: its original token-feedback protocol achieved
60/64, 64/64 and 57/64 at lengths 2, 4 and 8, respectively. That earlier run
used full-root supervision and 1,199,760 supervised tokens. The new explicit
memo and step-document curriculum are shared changes in both present arms,
so comparison against the earlier checkpoint is not an isolated reset effect.

Differences also occur before any reset: the reset-trained model chooses the
first request correctly in 64/64 cases at each trained length; the control
does so in 40/64, 56/64 and 30/64 at lengths 2, 4 and 8. Thus the result includes
effects on learned representations, not just removal of accumulated state at
inference. The experiment does not establish latent-state drift as the cause.

A supplementary crossover uses the fixed first 16 cases at each length,
without selecting cases by success. On that same subset:

| Trained context | Inference context | Two calls | Four calls | Each other length |
|---|---|---:|---:|---:|
| Full history | Full history | 0/16 | 0/16 | 0/16 |
| Full history | Reset | 0/16 | 0/16 | 0/16 |
| Reset | Reset | 11/16 | 6/16 | 0/16 |
| Reset | Full history | 0/16 | 0/16 | 0/16 |

The reset-trained model depends on its trained conditioning scheme. Applying
resets to the full-history model does not rescue this subset. This crossover
is small and includes a conditioning-distribution change; it is not a general
claim that resets or full history are intrinsically superior.

There are **896 primary free episodes and 224 supplementary crossover
episodes**. All checkpoint hashes are unchanged. The full reports, compressed
episodes, training logs, corpus hashes and paired subset summaries are in
`docs/results/actor_boundary_reset/`.

## Treatment and matched control

Both versions receive an explicit memo after the initial task and after every
trusted return to the root actor: a marker, the actual completed-return count,
and a delimiter. The compiled boundary circuit computes the count from actual
actor-controller return events. It does not provide the next operation, its
arguments, a correct result, or a stopping decision.

The control retains all parent K/V history. The reset variant retains:

* the original task tokens;
* the latest actual returned value and its result delimiters;
* the explicit progress memo and subsequent current-step tokens.

At a trusted return, the reset selects these parent rows, replays their token
IDs through a fresh numerical decoder, and scatters the recomputed K/V rows
back into the parent region. Earlier parent K/V rows are cleared and masked.
Logical positions restart for the compact retained context. The token log,
actor registers, mailboxes, filesystem and every other actor's K/V rows remain
unchanged. The complete log still exists for auditing; this is not a claim of
lower process memory usage.

The retained state is hand-specified and sufficient for these linear graph
chains together with the persistent filesystem. It is not a learned general
memory codec. The treatment combines history compaction and logical-position
renumbering. It cannot by itself identify which of those changes matters.

The boundary counter, forced memo tokens and row-visibility decisions execute
as compiled ReGLU circuits. A CPU adapter performs numerical cache replay;
this extension is **not yet lowered into the single recurrent tensor graph**.
Replay never executes actor or skill transitions, so it cannot duplicate writes
or calls. This is an experimental architecture comparison, not a new deployment
runner.

## Training

Both variants train afresh from identical seed-0 integer initialization, using
one shared attention/FFN parameter bank over four passes. The roots are exactly
the existing 2,816 graphs, with train lengths 1/2/3/4/6/8. Evaluation uses 64
cases at each of 2/4/5/7/8/12/16 calls, exclusively with discrete token delivery.

Each root is expanded into next-action training documents: predict the next
child request or the final publication, conditioned on the appropriate history.
Previous results are teacher-forced during training; free evaluation uses only
the model's own publications and actual compiled tool results. Both variants
receive exactly the same next-action labels in the same row order and draws.
The existing 3,107 paired leaf interfaces are identical across treatments.

Buckets have physical lengths 16/32/64/256, matched between treatments, including
padding. This keeps batch token count and gradient-clipping scale equal; reset
contexts are often shorter than their padded bucket. The native driver can
represent all-zero root injection ledgers implicitly instead of storing large
zero arrays. Nonzero leaf injection ledgers retain their original behavior.

Both runs use 6,000 updates, batch size eight (four paired documents), identical
initialization, optimizer schedule and PRNG seed. Unlike the previous full-root
training, only one action per root-step document is supervised. Consequently
these runs are a matched reset/control experiment, not a same-token-budget
comparison with the previous checkpoints. Adding explicit progress and changing
the document granularity are shared changes in both treatments.

## Verification

The tests check:

* identical target sequences, row order and padding across treatments;
* trusted-return counting, including rejection of ordinary model-written
  `DONE` markers as reset triggers;
* exact agreement between runtime retained context and each training prefix;
* exact logits versus a fresh integer decode of that retained context;
* unchanged filesystem, actor registers and non-parent/future cache rows;
* no-reset equivalence with the original actor decoder;
* a replay-all-history control that leaves logits and caches exactly unchanged;
* native gradients and optimizer state versus the independent integer reference
  for both paired datasets, including the 256-token bucket;
* the previous native trainer's non-bucketed behavior.

The supplied traces test infrastructure and numerical equivalence, not learned
success. Free-running success requires every ordered call, exact skill results,
final filesystem state, correct public answer and halt.

The completed checks include **15 targeted CPU tests**, the **29,760-case
boundary transition table**, and supplied sixteen-call traces through each
trained checkpoint. Both supplied traces execute all 16 tools, finish with the
expected filesystem, and match fresh-decoder logits for the final retained
context. The reset trace performs 16 resets and replays 880 token rows in
addition to the 442-token actor trace. The no-reset trace replays zero rows.
These supplied traces demonstrate infrastructure capability, not learned
success or a speed benefit.

The earlier [128-node graph-following result](results/step_supervised_loops/nodes128/README.md)
uses a different reset contract: predict a node, re-encode that discrete node
as the next query, and apply the shared transition to fixed graph memory again.
Discrete feedback every step and hybrid resets every two steps reached 100%
through 1,000 transitions in that task. This actor experiment instead compacts
an autoregressive parent's cache while it still generates multi-token requests
and publications. It does not reproduce that direct state-to-state transition
contract for tools, and its failures do not overturn the graph-following result.

## Reproduction

Set `TERN_DEVICE=cpu`, `TERN_NO_GPU=1`, and use the repository's NumPy-capable
Python environment. The source dataset comes from `actor_graph_curriculum.md`.

```sh
python -m tfs.actor_boundary_reset build \
  --data build/actor-graph-data --out build/actor-boundary-data
python - <<'PY'
from tfs.actor_graph_curriculum import prepare_training
prepare_training('build/actor-boundary-data/control', 'build/actor-boundary-native')
PY
TERN_THREADS=2 build/actor-boundary-native/train shared-actor-train \
  build/actor-boundary-data/control build/actor-boundary-native/init-s0 \
  build/actor-boundary-control 6000 1
TERN_THREADS=2 build/actor-boundary-native/train shared-actor-train \
  build/actor-boundary-data/reset build/actor-boundary-native/init-s0 \
  build/actor-boundary-reset 6000 1
python -m tfs.actor_boundary_reset evaluate --reset 0 \
  --checkpoint build/actor-boundary-control/step_06000 \
  --data build/actor-boundary-data/control --boundary build/actor-boundary-data/boundary \
  --out build/actor-boundary-control-eval
python -m tfs.actor_boundary_reset evaluate --reset 1 \
  --checkpoint build/actor-boundary-reset/step_06000 \
  --data build/actor-boundary-data/reset --boundary build/actor-boundary-data/boundary \
  --out build/actor-boundary-reset-eval
```

For the supplementary crossover, evaluate each checkpoint with the opposite
`--reset` setting and `--count 16`; the case order is unchanged. Full-history
replay equivalence is a separate numerical control in the unit tests.
