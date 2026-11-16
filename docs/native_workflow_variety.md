# Dependent native workflow variety and retention

Eight additional families extend the existing seven five-call recipes. All new
plans contain five effectful requests. Selecting a shorter prefix produces a
complete two-, three-, or four-call task with its own prompt and final answer.
No echo/copy companion counts toward a chain.

| Family | Dependency and variety |
| --- | --- |
| `numeric_varied` | VM sum/factorial/GCD/Fibonacci → calculator → big integer → list aggregate → calculator |
| `list_chain` | Ascending/descending/reverse/unique list → another list transform → min/max/kth/count → calculator → big integer |
| `spelling_varied` | Spell/reverse → spell/reverse/at → length/count → calculator → big integer |
| `filesystem_varied` | Write → list → read listed path → copy returned text to a derived new path → list both files |
| `json_varied` | Boolean/array/object JSON → write compact text → read → delete → list |
| `big_text_filesystem` | Division with remainder or comparison → write exact result text → read → delete → list |
| `dictionary_varied` | Lookup → write exact definition → read → delete → list |
| `sha_retention` | SHA-256 followed by hashing each preceding digest as 32 raw bytes |

The scalar stages vary all four calculator operations and big add/subtract/
multiply. Combined with `big_text_filesystem`, all five big operations appear.
List and spelling recipes cover all eight and five operations respectively.
The independent protocol tests check each requested prefix, result, dependency,
and successful terminal. A fixed 96-seed inventory verifies supported variety;
that inventory is not a claim that every small generated corpus covers every
operation or that a model succeeds.

Build with the existing module, adding `--call-counts 2 3 4 5` and explicit new
family names under `--families`. `--per-family N` means N records for each
family/call-count pair. Legacy families remain five-call-only. Their existing
recipe logic and identity formula are unchanged.

Every accepted teacher receives exact-router/per-component capacity preflight,
including sibling observers and physical FS byte expansion. The builder also
requires spare history for the rollout driver's conservative full-clock guard.
It does not mark the corpus `compiled_verified`: full component/controller/
Calls verification remains a separate CPU step. Binder-extension histories,
provider ingress, actors, FIND pages, ask/msg, and latent reasoning are not
claimed by these recipes.

New case IDs partition and deduplicate the actual published request tape, so
unused later stages cannot create duplicate short examples. `plan_id` preserves
the underlying full plan for inspection but does not control the split.
Dictionary aliases remain grouped by immutable definition-token identity.
Use `--exclude-cases PATH...` to exclude pinned prior case sets. Both numeric
`native_program` records and the retired20's named `program` records are
supported; the latter already contain expanded binding request tokens.
Exclusions compare complete ordered capability/operation/request-token
signatures, independent of family names, answers, or binding skeletons.

This does not establish disjoint individual tool arguments, semantically equal
but differently tokenized fields, or disjoint arbitrary subchains. New training
must exclude the chosen development/final corpora too. Existing immutable
training/development datasets are never rewritten by the generator.

Validation: 44 CPU tests passed, including all prefix lengths, independent
protocol/oracle agreement, data/state dependency invariants, operation variety,
short-case deduplication, and retired binding-signature normalization. Fresh
bounded development/final smoke manifests and their separate gold-artifact
proofs are reported independently. Final-model evaluation must wait until model
selection is frozen; no model or GPU is used by this work.

For repeated validation of one immutable package, construct
`TeacherHistoryValidator(package / "session", expected_manifest_sha256)` once
and call it on each fresh trace. Construction verifies every artifact hash and
loads the exact router; each call resets all counts, source routes and physical
FS accounting. Returned capacity dictionaries are copies. The one-shot
`validate_teacher_history(trace, bundle)` API remains available. Keep the package
immutable for the validator's lifetime; instantiate a new validator for new pins.

The reusable validator matched all 32 pinned development preflights over 34
replays, including long→short transitions and repeated endpoints. Initialization
took 2.85 seconds and replay 9.95 seconds in this CPU run. The proof is archived in
`verification/workflow_history_reuse_20261116.json`. Curriculum generation now
uses this validator instead of rehashing the 2.27 GB package for every teacher.

Fresh gold panels are `build/stage1/workflow_variety_development_v2_20261116`
and `workflow_variety_final_v2_20261116`: each contains 32 cases, one per new
family and call count. Separate `*_v2_proof_20261116/report.json` reports verify
all 112 requested calls in each panel through exact compiled components,
controllers, masks, canonical FS and Calls. These are supplied-action CPU proofs;
the final panel remains model-unevaluated until selection is frozen.

The final proof's source metadata has an explicit correction: one process ran
both panels and retained the old imported `native_history` module while its disk
file was refactored. The first final report hashed that newer disk file. The
corrected report pins the executed old module, preserves the original report as
`report.provenance-v1.json`, and records both hashes. Gold results are unchanged;
the reusable validator has its own independent equivalence proof.

`build/m5c_native_varied_train_20261116` contains 1,792 new reference candidates:
seven varied families excluding SHA retention, 64 cases for each of 2/3/4/5 calls.
The maximum teacher continuation is 215 events (prompt positions are additional). They retain per-component preflight, but are
not training-ready until their separate sharded compiled proof completes. The
existing 256 hash-pipeline teachers supply ordinary five-call SHA coverage;
repeated 2–5 SHA chains remain stress cases, without a model-training claim.

`verification/workflow_variety_split_audit_20261116.json` pins these datasets and
the gold reports. The reproducible `stage1_audit_workflow_splits.py` audit found
zero complete-program overlap between all seven sets: old 1,536 training,
48 development, 12 candidates, retired 20, fresh 32 development, fresh 32 final,
and new 1,792 training. Every set is internally unique under that same expanded
request-token signature. It does not assert individual-argument or arbitrary
subchain separation. No old dataset, frozen harness, or model was changed.

`tfs.workflow_union.build_union` materializes already-proved sources for the
existing native training loader. Its `sources` list contains `{directory,
proofs}` objects. It requires complete disjoint proof coverage, matching dataset
and package pins, successful compiled calls, and the requested source split.
Duplicate complete requested programs fail; none are silently dropped.

Original case objects and IDs are retained. `origins.json` maps each union row
to the source dataset index and source proof. The manifest pins every source
case file, manifest and proof, while the union proof remaps only row indices and
adds the same origin. This is evidence aggregation, not a new circuit run.

For the configured native RL pilot, selection requires teacher length ≤1,024
and prompt length +1,024 <2,048. The helper preserves all excluded proved cases
in an explicitly separate `stress` dataset, whose split prevents accidental
ordinary development/training admission. Repeated SHA chains can fit the total
context limit yet exceed the generation budget; both constraints are checked.
A new output directory is required, and source files remain unchanged. The
helper does not modify training, scoring, runtime masks, or GPU behavior.
Source checkpoint paths may differ because these are reference-only teachers.
Their tokenizer and tool metadata hashes must agree; each original path and
both vocabulary hashes are retained. No checkpoint weights are read by union
construction, and the union records that explicitly.

Completed union evidence is pinned in
`verification/workflow_unions_20261116.json`. All 1,792 new cases passed compiled
CPU checks (6,272 requested calls) and the existing `verified_cases` loader.
The materialized `build/m5c_native_train_union_20261116` contains 3,328 cases and
13,952 requested calls; `build/m5c_native_dev_union_20261116` contains 76 cases and
338 calls. Maximum teacher lengths are 983 and 973 respectively; maximum
prompt-plus-1,024 allocation is 1,131 and 1,118. No training case was excluded.
Four repeated-SHA development cases remain in
`build/m5c_native_dev_union_stress_20261116` with their proofs and origins.
Both ordinary unions pass the existing loader and are internally unique, with
zero complete-program intersection. The old training aggregate still preserves
its 256 resource-limit failure witnesses and successful SHA retries. These
results establish teacher/runtime agreement, not learned success.
