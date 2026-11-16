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
