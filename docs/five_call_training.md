# Five-call training work in progress

Target: at least95% exact held-out completion of five requested calls, separately
for every callable tool, with shorter-chain and language retention checks. This
target is **not achieved**. Loaded components, supplied-action proofs and optional
copy companions do not count as autonomous five-call skill coverage.

The numeric continuation starts from `m5c-family128-20261116/step_0128` and uses
8,192 training cases:4,383 contain five actual calls. Each eight-graph update
mixes four dependent-five cases, two previously verified shorter-family training
cases and two fresh broad cases. It retains graph teacher and language replay
losses; half the eligible training groups use verified completed calls as context
to learn the remaining suffix. All development/final generations are unassisted.
The initial five-call development score is0/128. A maximum1,024-update run is
configured, with a first64-update checkpoint/evaluation boundary; this number is
not a completed-update count. Numeric coverage is calc/sort/big/VM with bind/echo.

`tfs.graph_curriculum --lengths 5` supports longer dependent families without
silently changing the old2/3/4 defaults. `tfs.graph_verify` checks every teacher
against actual C circuit weights and independent specifications, including exact
MODEL/forced provenance. The new numeric corpus's8,896 total traces passed,
with872,583 forced tokens checked. Prior final panels remain excluded/retired.
Local dataset: `build/m5c_five_balanced_20261116`; run:
`runs/m5c-five1024-20261116`.

Long runs can use `--prune-inference`: only their own marked inference-only
snapshots behind a durable optimizer checkpoint are removed. All durable
checkpoints, training arrays and rollout tapes remain. Deletion intent is
journaled for recovery. Original checkpoints and previous experiment directories
are untouched. This prevents thousands of temporary snapshots filling the drive.

Full native integration uses `tfs.native_rollouts` and
`examples/native_session2_rollout.tern`, with private conversation state and
Calls budgets. It samples raw policy proposals and records native admission;
rejected proposals never execute. This matches the existing unmasked signed
policy-gradient objective. Successful completion requires idle MODEL END4,
not BOS/USER/ASSISTANT tokens. Native GPU smoke is required before RL use.

`tfs.workflow_curriculum` builds explicitly reference-only five-call cases for
numeric, spelling, filesystem, JSON→filesystem, dictionary→filesystem and hashing
workflows. Five repeated hashes are a separate long-history stress family;
the ordinary hash pipeline has five dependent calls and one SHA invocation.
No record is training-ready until `stage1_verify_workflow_candidates.py` and its
per-component capacity/source/mask checks pass. Its worker reports verify disjoint
index partitions and must be aggregated before declaring the full corpus verified.
Twelve initial cases passed the full compiled-artifact verifier (60 closed calls).
All1,536 larger training candidates now pass, including the256 SHA retries after
correcting verifier resource selection. Their original resource-limit failures
remain preserved. Another1,792 varied-operation and shorter-chain cases pass.
The materialized union contains3,328 verified training cases and76 development
cases with no exact complete-program or prompt overlap. Four repeated-SHA
development cases exceed the1,024-event rollout budget and remain separately
pinned stress cases. No final model evaluation was used to build this union.

`tfs.workflow_score` compares requested capabilities, operations, requests and
consumed forced results. Filesystem fields compare bytes across equivalent BPE
segmentations. JSON regions complete on MODEL terminals without a forced result.
Successful terminal-observed output-copy companions are excluded from requested
operation counts, but still consume call budget. Free-form English is not scored.
Replaying the prior frozen40 traces agrees with the corrected scorer:1/20 original,
2/20 selected. This is scorer regression validation, not new model improvement.

The separately hashed history extension retains all24 identities and expands
SHA/echo/FIND/FIND-mask histories to8192; it does not pad every model conversation
to that length. [Coverage inventory](skill_all_tools_coverage.md) lists remaining
provider, FIND-page, actor, ask/msg and real latent-module integration gaps.
The all-tools target cannot pass while those capabilities remain unimplemented.

## Completed128-update boundary

Unassisted five-call development improved0/128→3/128. Shorter-family exact
completion changed63/192→63/192 overall (two calls42→40, three15→18,
four6→5). Fresh broad development changed29/128→27/128; language
cross-entropy improved3.671108145846218→3.667625205016335. No accepted
backward saturation was reported. This is a development result, far below
acceptance.

At128 additional updates, five-call exact completion is9/128. Shorter-family
completion is69/192 (two calls39/64, three20/64, four10/64), compared with63/192
initially. Fresh broad development is29/128, matching its starting score.
Language cross-entropy is3.667751711034815, slightly below the starting3.671108.
No accepted backward saturation was reported. These are development results;
the reserved final panel has not been evaluated. The original selected128
checkpoint remains available; this continuation is not promoted. The next
native phase will use the saved continuation while extending actual callable
tool coverage and retaining shorter examples.

`tfs.workflow_rl` adds proof-gated native training and prompt-only evaluation,
reusing the signed integer trainer and group-baseline loss. Its loader requires
complete exact-case compiled proofs, disjoint development prompts, pinned package
identities and budgets that fit the actual reference. It preserves teacher source
masks, language replay and optional original-training retention documents.
Its training updates have not run yet. The rollout binary's version2 removes
checkpoint padding-mask renormalization, matching the trainer's full-vocabulary
objective; version1 was tested for execution only and never used for RL updates.

The [GPU smoke evidence](verification/native_rollout_smoke_20261116.json) records
four deterministic/repeated-seed attempts, fresh private ledgers, and resume
without relaunch. An opt-in generic executor reads compiled enable flags and
clears disabled outputs without changing their private state. Another opt-in
batches consecutive compiled forced tokens through causal decoder prefill before
the next policy decision. On one identical greedy44-event trace, generation
changed11.42s→4.36s; full trace, admission decisions, ledger and status match.
This is an illustrative measurement, not an all-tools throughput benchmark.
The subsequent [version2 GPU comparison](verification/native_rollout_parity_20261116.json)
passes exact trace, decision, admission-mask, ledger and status equality on five
fixed probes: one greedy binding request, two repeated-seed stochastic binding
requests, and two SHA requests with850 forced events each. Generation changes
261.79s→86.69s and265.69s→86.74s on the SHA probes; the complete five-probe
process changes610.24s→196.92s. These remain runtime measurements, not a
held-out accuracy benchmark. This qualification enables the optimization in the
new native training run, whose baseline evaluation starts before any update.

The first native run stopped after generating all76 baseline attempts because
the Python reader incorrectly required binary deny masks. The native executor
uses nonzero denial; overlapping restrictions produced valid int8 counts of2.
The reader now accepts nonnegative int8 counts, still checks every admission
against the actual mask, and preserves raw arrays/hashes. All76 original GPU
attempts revalidate without regeneration. The failed run remains unchanged;
`runs/m5c-native-varied-maskfix-20261116` records a fresh run identity, the reader
change and the exact reused baseline evidence before resuming from zero updates.
The strict native baseline is0/76 exact chains (7 two-call,7 three-call,7 four-call,
55 five-call); all76 stop, but48 include unsuccessful ledger calls. This broader
panel differs from the numeric9/128 panel. No native learning improvement is
claimed. The objective still mixes policy gradients, teacher CE and replay.

The dense CPU verifier's work budget can be exceeded by a single SHA history
shorter than1024 positions. Evaluator selection now uses its exact allocation
estimate as well as history length, falling back to the existing streaming C
executor for compatible fixed inputs. All48 new native development teachers
pass after this correction. The eight original resource-limit failures remain
preserved in the combined evidence; they are not model or circuit failures.
