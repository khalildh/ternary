# Variable-length graphs through the combined actor skill bundle

This follow-up replaces the earlier fixed two-call addition curriculum with a
capability-constrained profile of the repository's graph fuzzer. It compares the
same shared-transition and four-distinct-layer architectures on CPU, with
integer initialization, forward/backward, gradients and optimizer updates.
The experiment is the d128 recurrent toy, not M5c.

## Held-out results

Each cell is a complete correct chain out of 64, including the final filesystem
state and halt. There are 1,792 free episodes across both models and modes.

| Calls | Length status | Four-layer inline | Shared inline | Four-layer token | Shared token |
|---|---|---:|---:|---:|---:|
| 2 | Trained; held-out shapes | 21/64 | 30/64 | 51/64 | 60/64 |
| 4 | Trained; held-out shapes | 7/64 | 10/64 | 45/64 | 64/64 |
| 5 | Held-out length | 0/64 | 0/64 | 0/64 | 0/64 |
| 7 | Held-out length | 0/64 | 0/64 | 0/64 | 0/64 |
| 8 | Trained; held-out shapes | 0/64 | 1/64 | 0/64 | 57/64 |
| 12 | Held-out length | 0/64 | 0/64 | 0/64 | 0/64 |
| 16 | Held-out length | 0/64 | 0/64 | 0/64 | 0/64 |

Shared token delivery generates all eight ordered requests and all eight exact
skill results correctly on **64/64** eight-call cases; seven fail at final
publication, leaving **57/64** complete successes. The four-layer model has
**0/64** complete eight-call cases. Mid-pass delivery is much weaker in both
models. This is a single-seed matched-budget result, not a general architecture
ranking.

Neither model generalizes to any held-out chain length. Shared always makes
four calls on five/seven-call requests and eight calls on twelve/sixteen-call
requests. Five and seven fit inside the trained context range, so context
length extrapolation alone cannot explain their failure. These observations
are consistent with learned length-specific call patterns; they do not locate
the responsible mechanism.

The publication traces give a concrete inline failure: compiled `2 + 7` returns
9, but the child publishes 7. The parent then uses 7 in its next request. The
same child fails standalone, and that leaf pair was present in the dataset and
selected three times during training. This is not a filesystem or arithmetic
oracle error. A token-mode eight-call failure executes all requests correctly,
including the last filesystem read, then publishes the wrong encoded result.
These examples support separating call selection, exact execution, and learned
publication when evaluating the system.

The [selective boundary-reset follow-up](actor_boundary_reset.md) compares two
fresh shared models with matched explicit progress and action supervision.
Resets improve short chains against that matched control, but do not solve
held-out lengths or surpass this experiment's earlier best token-mode model.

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

## Training fit and sampling coverage

Both completed runs used 6,000 updates and 1,199,760 supervised tokens.
The shared model has 88,192 independent matrix/gain parameters; the four-layer
model has 316,288 (both counts exclude row-scale entries). The final displayed losses are 0.00016056 and 0.04275353 respectively.
These are sampled **128-token root-batch training losses**, not held-out losses
or aggregate losses over the skill interfaces. The timed runs overlapped other
CPU verification work; their wall times are not an isolated speed benchmark.

A fixed probe of 16 training pairs per bucket finds the shared model correct on
all sampled root targets but only 15/16 exact leaf documents in each mode.
The four-layer model gets 13/16 inline and 15/16 token leaf documents exactly
right; its sampled long-root documents are exact in 3/16 cases. This probe is
training-set fit, not a validation benchmark. Reproduce it with
`actor_graph_eval --fit-only` using the same checkpoint/data/output arguments.
The fixed draw seed is 919 plus the bucket length.

The replacement sampler draws 6,000 logical pairs per bucket. It covers
2,634/3,107 leaf pairs, 256/256 single-call roots, 1,505/1,536 medium-root pairs,
and 1,023/1,024 long-root pairs. Thus **473 available leaf pairs receive no
training presentation**. The curriculum generator's example count is not the
same as actual training coverage. This budget and sampling policy are held
fixed for the matched comparison; these runs do not establish exhaustive
mastery of the generated corpus.

Training logs, the fit probe and exact sampling coverage are archived in
`docs/results/actor_graph_curriculum/`.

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

The completed checkpoint audit adds **28 sampled free-run** comparisons and
**four supplied sixteen-call traces** across the two models and modes. All match
exactly, including logits, private caches, actor registers and filesystem state.
Both checkpoint hashes are unchanged. The sixteen-call infrastructure succeeds
when supplied a correct trace even though the learned policies fail to produce
one. It is not counted as learned success.

At capacity 512, the inline graph stores 8,403,800 bytes of constants for shared
versus 10,244,312 for four-layer. Both have 618,136 bytes of recurrent state.
These are this generic graph's stored arrays, not packed weights or process RSS.
The fixed actor/VM/filesystem circuits explain why total constant savings are
smaller than the reduction in independently learned parameters.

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
