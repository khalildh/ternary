# Compiled actors using a skill between transformer blocks

This combines the [isolated actor toy](tfs_region_toy.md) and the
[mid-layer skill toy](tfs_mid_skill_toy.md). A learned parent writes a child
question; compiled control allocates a private region and copies the question;
that child executes a compiled addition skill after block 2 of its own forward
pass. Blocks 3 and 4 consume the result. The child learns to publish an answer,
and the parent learns what to do with it. There is one decoder and one flat K/V
cache, with a compiled ownership mask at every layer.

The final CPU model completes **424/424 held-out tasks with exact execution
traces** in both delivery modes. The 32 dependent-call interventions all
propagate correctly. Generalization to larger operands fails: **0/60** nested
tasks, because the learned actors write incorrect child arguments.

```text
Parent generates ASK + child question + GO
  │
  ├─ Compiled actor controller: new owner, private local positions
  └─ Fresh token-ID copy into child (no parent-contextualized K/V reuse)
       │
       └─ Child learns to emit PUBLISH
            │  Processing that marker's forward pass:
            ├─ Transformer blocks 1–2, attending only to child
            ├─ Compiled permission + compiled bounded addition
            ├─ Fixed signed Q16 result encoding added to residual
            └─ Transformer blocks 3–4
                  │
                  └─ Learned answer + RET
                       │
                       └─ Compiled copy of public IDs back to parent
                            └─ Parent can generate another dependent call
```

Actor transitions happen between token passes. The skill itself runs inside
`Decoder.forward_rows`, before block 3's normalization, QKV, and attention.
The entire actor conversation does **not** happen in one transformer pass.
The skill reads visible token IDs; this does not demonstrate invocation from
an arbitrary hidden-state representation. It is serial, bounded to two nested
child levels below the root, and implements one arithmetic skill.
The inline leaf protocol requires `PUBLISH` immediately after its question's
`EQ`; this is not general dispatch from arbitrary intermediate activations.

## Compiled policy and host execution

The actor circuit now exports `skill_publish`, the compiled decision that a
normal, unquoted `PUBLISH` opens a publication. Inline addition executes on that
marker, so the remaining blocks directly predict the value to publish.
`skill_live` permits the token baseline at the question's `EQ`, including the
last freshly copied child-prompt token. Neither permission allows invocation
in parent request text, quoted text, an already-open publication, or a copied
publication. The skill circuit separately checks the six-token question and
its delivery-stage marker, operand bounds, and sum bound. All of those decisions
are exported ReGLU weights with ternary coefficients.
The circuits are evaluated on every token; permission gates silence their
results outside valid calls rather than dynamically skipping circuit operators.

The Python CPU clock carries numeric controller registers, appends token IDs,
stores the cache, and applies the fixed result port. It does not compute sums,
select child questions, recursively dispatch actors, or look up answer labels.
The result port is the prior toy's frozen 31×128 signed matrix, scaled by Q16.
Neither the skill nor the port is trained; the backbone learns to consume it.

Only fresh token IDs cross actor boundaries. Questions are decoded afresh in
the child, and publications are decoded afresh in the parent. Owner-local RoPE
positions prevent private lengths from leaking through positional state.
Compiled provenance also protects the existing result registry.

## Tasks and baseline

Each leaf receives `BOS BOOK number + number =`. Addition is exact for operands
and sums in 0..30. The model must publish the corresponding label from one of
two learned random codebooks. A third book asks it to publish the number itself
so another actor can use it. The circuit does not know these codebooks and does
not force publication, the published value, return, child questions, or calls.

The curriculum covers direct leaves, one child, a child calling a grandchild,
two sibling calls, dependent calls, and depth-limit refusals. In a dependent
call, the first child publishes `a+b`; the parent uses that **returned number**
as the first operand of the second child's `(a+b)+c` question.

The token-mediated baseline uses the same checkpoint, actor controller, skill,
questions, and greedy policy. It evaluates the skill after `EQ`'s complete
forward and forces one numeric result token before the learned `PUBLISH`.
Inline execution waits for the learned `PUBLISH` and computes the result inside
that marker's forward, immediately before the learned answer prediction.
The inline path avoids the numeric-token pass. Forced
question copies and public result copies are present in both paths.

## Training and split

The fresh integer hybrid has d128, four blocks, four heads, F8, KVQ4, vocabulary
85. Seed 0, peak LR .003 in Q32, 10% learning-rate warmup per phase, and the
existing native integer trainer/schedule are used. Both delivery modes of each
sampled logical conversation always appear in the same batch.

There are 3,114 source task instances, 3,994 unique actor-local conversations,
and 7,988 paired training rows. A logical conversation is at most 37 tokens.
Rows contain one actor's conversation, padded to 41 stored tokens for 40
next-token positions. Prompt tokens, forced copies, and forced numeric skill
results are excluded from loss. Calls, their arguments, publications, and
stopping are learned. The final run uses 6,000 joint updates, batch 16 and
length 40: two sampled pairs are leaves and six are sampled from the complete
corpus. There is no separate warmup-training phase in this run. This is
3,840,000 input positions **including padding**, with individual conversations
rather than packed 8k windows. Optional leaf-only warmup and sampling controls
remain available to reproduce the earlier experiments.

The final run processed **965,818 supervised tokens in 699.6 seconds** on an
Apple M4 Pro, using two CPU threads. The last minibatch loss was 0.00003679;
generated execution traces, not that aggregate loss, establish the results.
Checkpoint: `build/actor_mid_final/trained/step_06000`.

Training supplies precomputed frozen input-only circuit shifts through the
native `set_latent` hook after block 2. Inference evaluates the circuit live.
Tests compare every native forward block residual and logit against the live
composed execution, for all three actors of a dependent call in both modes.

Arithmetic unordered pairs use the prior toy's fixed train/test split. Chain
training is restricted so neither child introduces a held-out arithmetic pair.
Chain test cases hold out complete `(a,b,c,book)` requests; constituent questions
can have been seen in training. The OOD nested subset is chosen before
evaluation and contains 60 cases, balanced across the two codebooks, with at
least one operand above the training range. These are new operand roles and
combinations, not new codebook labels.

## Measured CPU results

Both columns below require the **complete expected execution trace**, including
child questions, publications, number of calls, and halting. Answer-plus-halt
scores are identical in this run.

| Held-out family | Inline, after block 2 | Token-mediated |
|---|---:|---:|
| Direct arithmetic leaves | 72/72 | 72/72 |
| One child | 72/72 | 72/72 |
| Nested child and grandchild | 72/72 | 72/72 |
| Depth-limit refusals | 72/72 | 72/72 |
| Dependent two-child calls | 64/64 | 64/64 |
| Two siblings | 72/72 | 72/72 |
| **Total, training operand range** | **424/424** | **424/424** |
| Nested calls with larger operands | **0/60** | **0/60** |

Changing only the first child's numeric result port by +1 changes both the
second child's question operand and the final answer correctly in **32/32**
cases in each mode. Zeroing the inline result port gives **0/64** correct
answers across 32 nested and 32 dependent tasks. The result is causally used
by the learned model and propagated between actors.

Every larger-operand nested failure already starts before arithmetic execution. For the request
`nested(0 + 16, book A)`, the root writes a child question with **4 instead of
16**. The circuit then correctly computes 0+4. Across all 60 cases, neither
mode sends the intended sum's arguments to the leaf. The exhaustive circuit
tests cover operands 0..30; those guarantees do not repair a learned caller's
incorrect question. The complete counterexample is in the evidence.

A post-evaluation diagnostic removes delegation from those same 60 requests.
Direct leaves score **35/60 inline** and **60/60 token-mediated**. This exposes
an additional generalization limit in the learned inline readout. No training
was changed after this diagnostic; the exact arithmetic circuit itself remains
correct over its tested bounds.

| Warm matched timing, 48 pairs | Inline | Token-mediated |
|---|---:|---:|
| Total CPU time | 10.867 s | 10.979 s |
| Median per execution | 223.36 ms | 227.96 ms |
| Processed token positions | 2,496 | 2,568 |
| Transformer block-position evaluations | 9,984 | 10,272 |

Inline removes **one complete transformer pass per skill call**: 72 passes in
this timing set. Elapsed time was 1.02% lower in this shared-machine reference
measurement. That small difference is descriptive; it does not establish a
production or GPU speedup. Raw paired timings and background load averages
are included.

Final verification: **22 CPU tests passed**, including native-forward parity
and byte-identical native circuit exports. Four generated traces were also
replayed under the final source, matching every controller record and logit
hash. [All evidence](results/actor_mid_cpu/) includes the final report, episode
records, training log, curriculum, traces, failed attempts, and dataset hashes.

## Validation

An initial 4,000-update run sampled uniformly over all 3,994 logical pairs. Its
aggregate loss was 0.02065, but the inline path scored 0/72 on held-out leaves
and only 5/32 on sampled training leaves, unchanged when its result port was
zeroed. The token path scored 67/72 and 30/32 respectively. The controller and
mid-layer mechanics passed structural tests; the backbone had not learned to
use the inline port. Evaluation was stopped after this failure was clear.
A second run kept injection at `EQ`, used 2,000 leaf-only warmup updates, and
then 4,000 joint updates with four leaf pairs and four full-corpus pairs per
batch. It reached only 17/72 inline leaves and 11/72 nested answers; token
mediation also regressed. More skill practice alone did not solve this setup.

The final layout moves inline execution to `PUBLISH`, immediately before the
answer prediction, and uses the joint sampling described above. This is a
development experiment: the original held-out arithmetic split informed the
revisions and is not a fresh blind benchmark. It is also not a controlled study
separating placement, sampling, and training duration. All attempts are retained.
The earlier placement is supported by `--inline-stage eq`; the first schedule
is `--steps 4000 --warmup-steps 0 --balance 0`, and the second is
`--steps 4000 --warmup-steps 2000 --leaf-slots 4` with balancing enabled.

Structural checks exercise live compiled actors and skills, independently of
learned-policy accuracy:

- Holding the communicated question fixed, changing parent secrets and their
  lengths preserves every child logit and K/V cell. Holding published IDs fixed,
  changing child scratch and its length preserves the parent's state.
- Lower-block K/V is unchanged by the result injection; upper-block K/V, final
  residuals, and logits change, establishing an actual mid-forward effect.
- Parent request text, quoted request syntax, and published/copied request
  syntax cannot spuriously invoke the skill.
- Nested calls, siblings, dependent calls, and depth refusal replay exactly.
  Every logit and cache cell matches independent fresh per-owner decoders with
  the recorded result-port ledger. Forbidden attention probabilities are zero.
- All bounded operand pairs and all three books are checked against arithmetic.
  Both changed circuits export byte-identical artifacts under the interpreter
  and native CPU compiler.

Free-generation evaluation scores both final-answer-plus-halt correctness and
the stricter exact execution trace. No teacher supplies child questions during
these runs. A causal control changes only the first child's skill result port
by +1 and checks whether the parent changes the second child's operand and the
final answer accordingly. A separate control zeros the inline result port.

Timing uses warm, randomized, matched teacher execution traces so both modes
perform the same logical work even when a learned policy errs. There are two
repeats of 24 preselected nested/dependent tasks. Decoder construction is
excluded equally; compiled control, masking, skill execution, result copying,
and diagnostics are included. These are instrumented NumPy CPU timings, not
GPU or production-kernel throughput measurements.

## Reproduce

```sh
TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=2 \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
python -m tfs.actor_mid_toy --out build/actor_mid_repro

TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=2 \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
python -m pytest -n0 -q tests/test_actor_mid.py tests/test_mid_skill.py \
  tests/test_tfs_region.py
```

`TERN_ACTOR_MID_DATA` can point to an existing generated dataset, and
`TERN_ACTOR_MID_CHECKPOINT` to a trained checkpoint, to run the combined checks
on trained weights. The default fixture generates a dataset and random model.
The reproduction command refuses existing output directories and runs the
native CPU training job and evaluation sequentially.
