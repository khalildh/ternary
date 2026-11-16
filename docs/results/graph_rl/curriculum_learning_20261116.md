# M5c continuation rate, retention controls, and dependent-chain curriculum

The new focused curriculum is improving development chain completion, but long
chains remain weak and final evaluation is pending. Original M5c remains the
recommended checkpoint. These are full M5c Metal training/inference runs with
six CPU C compiled circuits; they do not evaluate the complete filesystem,
actor, or browser workflow set.

## Remaining forgetting and the continuation rate

After the numerical fixes in [the prior investigation](learning_fix_20261116.md),
restoring parameter families in the rejected balanced-update-32 checkpoint
localized the remaining behavioral change to the transformer trunk:

- E had **zero changed weights**. Restoring it left all 64 development tapes
  identical to the trained checkpoint.
- Restoring E and the output-head parameters left 63/64 tapes identical.
- Restoring the whole trunk reproduced **all 64 original M5c tapes exactly**.
- Restoring only normalization gains scored 17/64, below both original and
  trained 19/64; the regression is not fixed by reverting gains alone.

The native original training schedule reports a final Q32 learning rate of
**1677**, whereas our earlier continuation used 8389, about five times as much.
The separate embedding-reference peak is 67109. The runner now asks the native
schedule for the actual saved-step learning rate; it no longer substitutes a
peak or guessed continuation rate. An explicit rate remains available. This
schedule mismatch is established; its isolated causal effect has not been
measured, since later runs also change batching/curriculum settings.

## Original-tool replay did not solve retention

Built a checkpoint-bound retention corpus from complete original training
conversations: 512 documents each from M4 skills, M4 tools and M5c graphs,
1,536 documents / 188,732 tokens / 46,780 supervised targets. Original masks are
preserved, used token IDs are checked against the checkpoint, and split documents
are never truncated into fabricated conversations.

Two matched 32-update runs start from original M5c, reset moments, use LR 1677,
eight graphs/update, four sampled attempts/graph, hint weight .5 and language
replay weight .2. They differ only in original-tool replay coefficient (.5 or
zero). The zero-weight arm retains identical rows, padding, microbatch boundaries
and random choices to make the comparison meaningful.

| Model | Broad development exact | Multi-call subset | OOD development exact | Language CE |
| --- | ---: | ---: | ---: | ---: |
| Original M5c | 53/128 | 24/92 | 19/64 | 3.674947 |
| Original-tool CE replay .5 | 56/128 | 29/92 | 16/64 | 3.674895 |
| Matched zero-replay control | **62/128** | **34/92** | 17/64 | 3.674137 |

Hard tool-label replay was worse than its control and stays disabled for the
focused run. Neither arm is promoted: both lose OOD tasks. These are consulted
development panels, not final scores. The broad panel uses the generator's
training partition/wording distribution but does not guarantee a repeated
training structure: only 52/128 structures occur anywhere in the random 4,096
training cases, and 36 occur within the first 256 actually used.

## Repeated structures with genuinely dependent calls

The fuzzer supplies 48 graph families: four per starting skill (calc/sort/big/VM)
and chain length (2/3/4). Every call after the first consumes the immediately
preceding result; some also consume older results. There are no literal nodes
masquerading as calls. Constants, references and domain bounds are checked at
every node. Each family has 64 training, four development, and eight reserved
final examples with disjoint constant assignments, operand keys and prompts.

Totals: 3,072 training, 192 family development, 384 reserved family-final cases.
The old 64-case OOD development panel and broad 128-case panel are retained as
separate regression checks. All **3,648 teacher traces**, including reserved
cases' data construction, passed the actual C compiled circuits and independent
specifications: **281,056 forced tokens**. This is dataset verification, not
model scoring on the reserved set.

The predeclared checkpoint-selection rule requires no net loss versus original
M5c on broad128 or OOD64 and language CE within +.01, then maximizes family192
exact completion. The previous rejected 512-case final panel is retired and is
not reused for selection or evaluation. New reserved final cases remain unscored
by the model until selection.

The focused run preserves the original optimizer, inherits LR 1677, uses eight
graphs/update, four attempts/graph and the same .5/.2 graph/language auxiliary
coefficients. Training rollout budget is 256 (longest teacher is 234); evaluation
budget remains 384. Each conversation retains its own context. The runner can
stop cleanly after a durable checkpoint for GPU sharing and resume with unchanged
training arguments. No incomplete run is labeled complete.

## Development results so far

| Checkpoint | Family chains | Two calls | Three calls | Four calls | Broad128 | OOD64 | Language CE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original M5c | 38/192 | 31/64 | 5/64 | 2/64 | 53 | 19 | 3.674947 |
| Update 32 | 49/192 | 39/64 | 8/64 | 2/64 | 57 | 20 | 3.676284 |
| Update 64 | 50/192 | 43/64 | 7/64 | 0/64 | 54 | 18 | 3.673527 |

Update 32 gains 17 and loses six family cases; broad128 gains eight and loses
four. Family explicit stopping rises 190→192/192. All accepted backward passes
have zero reported saturation; saturated attempts are discarded and retried
before updating. These results support continuing the unchanged run. They do
not establish a general tool-use improvement or an RL-specific gain: the
objective includes graph-teacher CE and has no matched auxiliary-only control
for this focused run yet.

Update 64 fails the OOD retention gate (18 versus 19). Its overall family gain
is concentrated in two-call chains; four-call completion declines to zero. It
is not selected over update 32. The planned indexed run remains unfinished.

A separate teacher-lowering experiment is being prepared. The existing compiled
binder can read the latest result through `<|arg_rk|>`; immediate dependencies
need not require the policy to count absolute call indices. The optional lowering
preserves explicit older-result references and excludes ask/literal sources and
injected error-recovery traces. The paired corpus has identical prompts,
computations, resolved calls, values, masks, sequence lengths and forced tokens;
only 6,848 written reference tokens change across 3,072 training documents.
The same reserved final cases remain reserved. All 3,648 lowered teacher traces
passed actual C-circuit and independent-spec verification, including exact
written/forced masks and 281,056 forced tokens, with `TERN_NO_GPU=1` set. Twelve
CPU graph/curriculum tests also pass, including mixed latest/older references,
list-element references, literal/ask exclusions and error-recovery rejection.
A matched training comparison remains pending; equivalence does not establish
improved learning.

The failure tapes expose incorrect result references and omitted/incorrect
later calls. In the four-call family panel, update 32 gets the first call right
on 58/64 and the first two on 39/64, but the first three on only 6/64. A concrete
failure chooses `<|arg_c1_1|>` twice where the third call requires
`<|arg_c2_1|>`, then again references call 1 instead of call 3. This is policy
selection failure; the compiled circuits execute the supplied references.

Across the first 256 training graphs, sampled full-task success is 99/340 for
two calls, 17/328 for three calls, and **0/356 for four calls**. All 89 four-call
groups have no complete successful rollout; 25 also have zero centered reward
advantage. Partial-prefix reward remains available in other groups, and the
verified full teacher trace provides supervised decisions. A lower teacher loss
alone must not be reported as autonomous chain competence.

**59 tests passed** across CPU and Metal. New coverage includes saved-schedule
LR inheritance, complete-document mask/token checks, deterministic retention
selection/resume, monitor leakage rejection, evaluation process-block ordering,
short-budget fit checks, dependency-preserving resampling and independent
oracles, alongside existing native gradient/optimizer parity tests.

[Raw results, configurations and validation](curriculum_learning_20261116.json)
include failed controls and the parameter-restoration attribution. Raw rollout
tapes/checkpoints remain under the referenced local run directories. Final
checkpoint selection and untouched evaluation are still pending.
