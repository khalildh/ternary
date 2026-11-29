# Selective resets at actor/tool boundaries

This experiment compares **discrete result feedback with and without a parent
cache reset**. Both models use the shared-transition architecture, the same
combined calculator/list/filesystem/VM bundle and the same graph-fuzzer roots
and held-out cases as `actor_graph_curriculum.md`.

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
