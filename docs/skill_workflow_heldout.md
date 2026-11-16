# Fresh filesystem and binding workflow retention set

`scripts/stage1_heldout_fs_binding.py build STEP PACKAGE OUT` creates 20 authored
heldout prompts: 12 filesystem cases and eight bound arithmetic/sort chains.
Use this data only for evaluation. It has not been used for policy or adapter
training; the report does not assert exhaustive deduplication against every
historical training corpus.

The DATA directory fits both `tryte_hnet_baseline_workflow.tern` and
`tryte_hnet_workflow.tern`: `legacy_ids.npy`, `legacy_mask.npy`, `documents.npy`,
and `controls.npy`. Each document contains BOS, USER, natural request, END,
ASSISTANT, and one masked END sentinel. The sentinel marks the first generation
position and is **not prefilled**. There are no supplied tool calls or assistant
answers in model input. `gold/` and `cases.json` are independent verification and
scoring targets; drivers must never load these as continuations or training data.
The driver's `wholetraceexact` against the sentinel is not a workflow score.

Examples include write/read with UTF8 or quoted control text, overwrites,
list/delete/read-missing, retained files after deleting a neighbor, and fresh-case
reads of paths written in earlier cases. Each case requires a fresh Session2
context and **fresh Calls ledger**. Reinitializing an already active ledger with a
new epoch does not reset its budget. There is no model-controlled child dispatcher
in these drivers, so this set claims fresh-context isolation rather than actor
spawning or provider support.

Binding cases request actual compiled expansion for two-operation arithmetic or
sort-to-smallest-result chains. Prompts contain operands, not computed answers.
The current package and `binding_v2` hashes are pinned in the corpus manifest.

Run gold verification with:

```sh
TERN_NO_GPU=1 TERN_DEVICE=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHONPATH=. python scripts/stage1_heldout_fs_binding.py verify DATA
```

This uses the existing exact integer `tfs.native_verify.Circuit` evaluator on the
serialized binder, calculator, sort, and real canonical filesystem graphs.
Expected tokens come from independent reference specifications. The verifier
checks each component's actual private input history and every forced-next token.
It does not run native binaries or load a language model. This is component-graph
CPU gold validation, not a new full Session2 controller replay or model-policy
success result. Native explicit `launch` would use Metal despite `TERN_DEVICE=cpu`;
therefore this command also requires `TERN_NO_GPU=1`.

After either complete model workflow driver runs, execute:

```sh
PYTHONPATH=. python scripts/stage1_score_workflows.py DATA RUN_OUTPUT
```

The scorer separately reports operation multiset, operation order, call count,
canonical arguments, exact forced results with consumed terminals, requested
binding usage, successful tickets, valid conversation stop, and event/call budget
status. Bound arguments are taken from the actual forced expansion, not skeleton
reference IDs. Filesystem arguments compare exact UTF8 bytes across equivalent
BPE segmentations. Incorrect arguments cannot pass merely by producing the same
answer. English wording and the sentinel comparison are not used. Model-selected
accuracy remains unmeasured until actual workflow traces are scored.

Both drivers persist each completed case before beginning the next. Partial runs
can therefore be scored without treating unexecuted cases as failures. Report
the actual evaluated count and remaining cases. Status counts distinguish a
completed continuation from protocol rejection, malformed frames, and event or
cache exhaustion. A completed but semantically wrong workflow remains a failure
in the operation/argument/result scores. The original blocked proposal is retained
in `symbols_N.npy`, after the consumed events, for protocol diagnosis.

The separate CPU mask audit runs as follows, with a fresh output directory:

```sh
TERN_NO_GPU=1 TERN_DEVICE=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHONPATH=. python scripts/stage1_audit_gold_masks.py DATA AUDIT_OUTPUT
```

For the pinned 20-case set, it checks 12,960 exact router conditions, excluding
all grammar/mask components from the filesystem/calculator/sort paths. An input
dependency audit of the actual composition graph establishes that its relevant
deny cells depend only on those masked components and force bits. Together with
the independently verified component force schedules, this permits evaluation
of the force-free native masks. The production `Bind.finish` kernel then runs in
the Python Tern interpreter with GPU disabled, checking its complete mask copy
and binder overlay in idle and skeleton phases. All 251 gold MODEL positions
(55 distinct token IDs) are admitted, including skeleton references and final
END. Forced-only GO/ERR and result terminals remain denied as negative controls.
The quoted-control filesystem payload consists entirely of ordinary BPE IDs.

This is a compositional deny-mask compatibility proof, not full sequential
Session2 admission replay or model-selected accuracy. The report pins the
corpus, package, prior component proof, runtime source, and resulting masks.

Structured scorer version 2 permits an unrequested successful `echo.copy_latest`
companion without adding it to the requested-operation comparison. Extraction
must observe its MODEL RES opener, contiguous forced copy, and forced END with a
successful terminal event; its ledger status must also be successful. Failed,
incomplete, missing-result, and other extra calls remain failures. Explicitly
requested echoes remain part of the comparison. Bound arguments still come from
the actual expansion and must match the requested values and operation order.

`call_count` now compares the requested operations after that narrow exemption.
Every raw action remains in `actual_actions`; ticket success, charged-call and
event budgets, driver status, and clean-stop checks still use the full run. This
is an evaluation correction, not a change to model behavior or policy accuracy
on newly generated samples. Before replacing a version-1 score file, the writer
preserves its exact bytes in `structured_scores.v1.json` and refuses a conflicting
backup. Frozen traces are re-scored separately by the evaluation owner.
