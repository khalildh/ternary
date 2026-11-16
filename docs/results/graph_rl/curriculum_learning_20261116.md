# M5c continuation rate, retention controls, and dependent-chain curriculum

The completed 128-update curriculum improves exact completion on a reserved
dependent-chain panel from **76/384 to 119/384**. Three-call completion rises
8/128→26/128, but four-call completion remains only 8/128. Broader final panels
show smaller exact-completion gains; unfamiliar-structure answer accuracy
declines 216/512→204/512. This establishes learning of the trained chain families,
not elimination of forgetting or general tool competence. No checkpoint is
automatically promoted. These are full M5c Metal training/inference runs with
six CPU C compiled circuits. A separate native Metal filesystem/binding audit
is described below; neither experiment establishes actor/browser coverage.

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
not reused for selection or evaluation. New reserved final cases were not scored
by either model until checkpoint selection was frozen.

The focused run preserves the original optimizer, inherits LR 1677, uses eight
graphs/update, four attempts/graph and the same .5/.2 graph/language auxiliary
coefficients. Training rollout budget is 256 (longest teacher is 234); the
development evaluation budget is 384. Each conversation retains its own context. The runner can
stop cleanly after a durable checkpoint for GPU sharing and resume with unchanged
training arguments. No incomplete run is labeled complete.

## Completed development and checkpoint selection

| Checkpoint | Family chains | Two calls | Three calls | Four calls | Broad128 | OOD64 | Language CE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original M5c | 38/192 | 31/64 | 5/64 | 2/64 | 53 | 19 | 3.674947 |
| Update 32 | 49/192 | 39/64 | 8/64 | 2/64 | 57 | 20 | 3.676284 |
| Update 64 | 50/192 | 43/64 | 7/64 | 0/64 | 54 | 18 | 3.673527 |
| Update 96 | 60/192 | 39/64 | 17/64 | 4/64 | 54 | 17 | 3.673135 |
| Update 128, selected | **63/192** | 42/64 | 15/64 | 6/64 | 55 | 21 | **3.671108** |

Update 32 gains 17 and loses six family cases; broad128 gains eight and loses
four. Family explicit stopping rises 190→192/192. All accepted backward passes
have zero reported saturation; saturated attempts are discarded and retried
before updating. Across all 128 updates, 221 saturation events occurred in
discarded attempts, with zero in accepted passes. These results do
not establish a general tool-use improvement or an RL-specific gain: the
objective includes graph-teacher CE and has no matched auxiliary-only control
for this focused run yet.

Updates 64 and 96 fail the OOD retention gate. Update 128 passes all development
gates and wins the predeclared selection rule. The run processed 1,024 training
graphs and 4,096 sampled attempts. Its language CE improves slightly on the same
30,898 targets; that is a language-loss retention check, not an assessment of
open-ended conversational quality.

A separate matched 32-update teacher-lowering experiment was completed. The
existing compiled binder can read the latest result through `<|arg_rk|>`; immediate dependencies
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
The latest-result arm scores 40/192 family tasks, 53/128 broad tasks and 16/64
OOD tasks, compared with 49/192, 57/128 and 20/64 for indexed references at the
same update. It fails selection and is stopped after 32 updates. Its directory
contains `latest128` because 128 was the configured maximum, not completed work.
The first training batch has identical sampled attempts, rewards, advantages,
replay choices and row weights; only 12 teacher inputs and 12 targets differ.
Initial CE on those reference decisions is much higher for latest-result aliases
(5.086 versus .560), so a simpler notation is not automatically easier for this
checkpoint. Indexed references remain the default. This negative control is
reported rather than promoted.

## Reserved final evaluation

The checkpoint and selection record were frozen before scoring. All panels and
both models use the same 512-event budget, selected before any reserved model
evaluation: the longest OOD gold trace needs 388 events and would not fit the
384-event development budget. No training or selection uses these final scores.

| Reserved panel | Exact task: original → selected | Correct answer: original → selected | Paired gains / losses |
| --- | ---: | ---: | ---: |
| Repeated families, fresh constants (384) | **76 → 119** | 95 → 140 | 53 / 10 |
| Broad generator distribution (256) | 106 → 115 | 144 → 155 | 22 / 13 |
| Unfamiliar structures/wording (512) | 135 → 142 | **216 → 204** | 18 / 11 |

Exact task success requires the requested resolved calls in order, the final
answer, and stopping. An answer alone can be correct despite skipped or incorrect
intermediate operations. No compiled/spec discrepancies occurred in these runs.
Family exact completion by chain length is 66→85/128 for two calls, 8→26/128 for
three, and 2→8/128 for four. Stopping improves 380→384/384 on the family panel.

Family-cluster bootstrap gives a +11.20 percentage-point exact-completion gain
with a 95% interval of [+5.47, +17.19]. Shape-cluster intervals for the broader
panels include zero: broad +3.52 points [−.84, +8.08]; OOD +1.37 points
[−1.31, +3.62]. These intervals are conditional on the generated panels, not
replicate training seeds. The strong evidence is for the repeated chain families.

The OOD answer regression is real: 18 answers are gained and 30 lost. Ten of
those lost answers were previously fully correct tasks; twenty had correct
answers without the exact requested calls. Trace inspection finds wrong result
references, skipped later calls, and unnecessary calls after reaching the answer.
The focused curriculum has no zero-/one-call tasks and places VM only first
(its current generator has literal operands), so its procedural coverage is
narrow. This is a plausible source of remaining specialization, not an isolated
causal proof. The final panels are now consumed and must not become tuning data.

Selected local checkpoint:
`runs/m5c-family128-20261116/step_0128`.
Selection, panel hashes, full saved model tapes, budgets and paired statistics:
`runs/m5c-family-final-20261116/{selection,evaluation,panels,result}.json`.
Original `runs/tools-unified-m5c/step_05860` remains intact. This checkpoint is a
chain-learning candidate, not an established replacement across all skills.

## Native filesystem and binding retention audit

A separate frozen prompt-only set exercises actual model-selected continuations
through the Session2 native Metal runner. It loads the current 24-component
package with `binding_v2`; loading components does not mean invoking all of them.
Twelve cases request in-model filesystem operations, and eight request bound
arithmetic/sort chains. No gold assistant actions are prefilled. Both models use
the same 128-event budget, fresh session and Calls ledger per case, and pinned
binary, package, corpus and model files. Execution is five four-case blocks per
model; all ten processes completed. The original-model budget-specific cache
also passed an exact full-M5c GPU parity check against the 2,048-position cache.

| Native workflow group | Original | Selected |
| --- | ---: | ---: |
| In-model filesystem | 0/12 | 0/12 |
| Bound arithmetic/sort | 1/8 | 2/8 |
| Total | 1/20 | 2/20 |

Both models stop correctly on 19/20 and remain within budgets on 20/20. One case
per model is protocol-blocked. The filesystem failures already occur in original
M5c and cannot be attributed to this continuation. They still prevent any claim
of reliable natural-prompt full-workflow use. Component gold verification and
mask compatibility checks are separate from autonomous model success. This
small authored set is not claimed exhaustively deduplicated against historical
training corpora; it has not been used in this continuation.

An evaluation defect initially scored both models 0/20: the scorer treated the
pure output-copy companion as an extra requested operation. Scorer v2 exempts
only unrequested `echo.copy_latest` with a successful ledger entry, MODEL opener,
contiguous forced copy and consumed successful terminal. Failed/incomplete copies
and other extra calls still fail. Raw actions, all ticket statuses, charged calls,
event budgets and clean stopping remain checked. Eight scorer tests cover the
exemption and its failure cases. The exact v1 scores are preserved; re-scoring
the same frozen traces produced the table above without model reruns. Every
trace/ledger hash, status and budget was checked unchanged.

Native results and original scores:
`runs/m5c-family-workflow-retention-20261116/{result,result.v1,plan}.json`.
Scorer v2 SHA-256:
`fcbce4c5f2ec55685025468c9e9d40d8ccb2fa1fb2eef226f1ba631be4c1dbe2`.
The integration/scorer work is in [PR #420](https://github.com/khalildh/ternary/pull/420).
Actor dispatch, external providers and browser execution are outside this test.

## Failure mechanism and validation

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
tapes/checkpoints remain under the referenced local run directories. The JSON
also preserves the completed final evaluation and the rejected latest-result
pilot. Workflow retention is reported separately because it uses a different
native runtime and prompt distribution.
