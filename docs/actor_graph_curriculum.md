# Variable-length graphs through the combined actor skill bundle

This follow-up replaces the earlier fixed two-call addition curriculum with a
capability-constrained profile of the repository's graph fuzzer. It compares the
same shared-transition and four-distinct-layer architectures on CPU, with
integer initialization, forward/backward, gradients and optimizer updates.
The experiment is the d128 recurrent toy, not M5c.

## What is combined

The controller, owner-local attention masks, mailboxes, explicit actor registers
and four separate iteration cache banks retain their existing meanings. The
skill bundle adds the following operations behind the same six-token child
request and scalar result port:

| Family | Compiled operations | Bounds |
|---|---|---|
| Calculator | add, subtract, multiply | Inputs/results 0–30; invalid results refused |
| List reducer | minimum, maximum | Two elements |
| In-model filesystem | write, read, delete | Four integer-valued slots, presence flags, session lifetime |
| VM/interpreter | sum and Fibonacci programs | Four registers, PC, set/add/sub/jz/jnz, 64 instruction ticks |

The VM executes instruction tables matching `graphs.PROGRAMS`; it does not use
an answer lookup. This interface selects two fixed programs. It does **not**
accept arbitrary submitted bytecode. The filesystem is persistent in-model
state shared between child calls, not access to the host disk, and does not
implement paths or byte-string files.

Inline delivery injects the compiled result after block 2, before blocks 3–4.
Token delivery supplies the result after the forward pass. Both are trained
and tested. Neither mode supplies correct requests during free-running tests.

Filesystem data/presence adds eight integer state entries to the recurrent
graph. Its write/read/delete logic, validity checks and permission gates are
compiled ReGLU circuits. The generic numeric executor evaluates their weights;
there is no host tool dispatcher or Python oracle in the exported graph.
Oracles are used for dataset construction and independent judging only.

## Curriculum and controls

Seed 62018 produces 2,816 root graphs and 3,107 distinct leaf interfaces.
Training chain lengths are **1, 2, 3, 4, 6 and 8**. Lengths 5 and 7 are held out
for interpolation; 12 and 16 are held out for extrapolation. Tests at lengths
2, 4 and 8 use held-out graph shapes. Every test length has 64 cases in each
delivery mode. Training and evaluation roots are disjoint; primitive leaf
interfaces may be shared deliberately.

Each graph uses the repository's `Graph`, `Node`, references, independent
oracles and shape hashing. The bounded profile supports the toy's ten
operations. Each call consumes the previous call's scalar result; filesystem
state is carried separately. Chains of length at least 4 include a write/read
pair and a VM call. The mandatory write/read motif is adjacent. Additional
operations are sampled, including further filesystem operations. The scalar
domain for root graphs is 0–9; interface anchors cover result codes 0–30.
At least one third of the chain's transitions must change the scalar value.
This remains a structured, bounded chain task, not arbitrary program synthesis.

Actor-local training documents mask prompts and forced result tokens. Targets
cover requests, arguments, publications and stopping. Inline leaf examples
carry the independently verified circuit result at the actual mid-pass site.
Short rows use **16/32/64/128-token buckets**, selected equally by update; there
is no full-128 padding of the short leaf examples. Each batch has four paired
inline/token documents (eight rows). Both models use the same initialization,
row draws, data and 6,000-update schedule. The shared variant sums gradients
from four uses before one optimizer update.

The 12/16-call evaluation also extrapolates actor-local context length. Its
failure would not isolate call count from positional/context generalization.
Global cache capacity is 512 for both models, enough for the complete supplied
16-call trace. Success requires all ordered requests, all exact skill results,
the final filesystem state, the public answer, and halt—not just a correct
answer reached through an incorrect chain.

## Verification

* 49,972 bounded circuit checks cover all 0–30 operand pairs, both result modes,
  enabled/disabled permissions, and two filesystem fixtures.
* Fast generic ReGLU execution matches the existing numerical circuit evaluator.
* Native integer training matches independent Python integer gradients and
  optimizer state through all four bucket sizes, for both architectures.
* Stateful supplied mixed-skill chains match the compiled recurrent graph in
  both modes, including caches, logits, actor registers and filesystem state.
* The saved graph runs with host skill/controller callbacks disabled.
* The 20 preceding shared-actor/recurrent-actor/trainer regression tests pass.

## Reproduction

Use the repository's NumPy-capable Python environment. Set `TERN_DEVICE=cpu`
and `TERN_NO_GPU=1`; native runs below additionally use `TERN_THREADS=2`.

```sh
python -m tfs.actor_graph_curriculum build/actor-graph-data
python - <<'PY'
from tfs.actor_graph_curriculum import prepare_training
prepare_training('build/actor-graph-data', 'build/actor-graph-native')
PY
TERN_THREADS=2 build/actor-graph-native/train shared-actor-train \
  build/actor-graph-data build/actor-graph-native/init-s0 build/actor-graph-shared 6000 1
TERN_THREADS=2 build/actor-graph-native/train shared-actor-train \
  build/actor-graph-data build/actor-graph-native/init-s0 build/actor-graph-control 6000 0
python -m tfs.actor_graph_eval --checkpoint build/actor-graph-shared/step_06000 \
  --data build/actor-graph-data --out build/actor-graph-shared-eval --shared 1
python -m tfs.actor_graph_eval --checkpoint build/actor-graph-control/step_06000 \
  --data build/actor-graph-data --out build/actor-graph-control-eval --shared 0
```

Evaluation records every episode, checks sampled free runs against the exported
recurrent graph, and executes a supplied 16-call mixed-skill trace as a separate
infrastructure control. Supplied traces are never counted as learned success.
