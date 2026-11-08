# Versioned native binding adapter for training

Status: local ordinary-SFT archive and explicit evaluation launcher implemented;
Focused CPU fixtures pass. After a stopped first copy, the streaming preflight
and second actual materialization passed complete current-archive integrity and
unchanged-input checks (package `f58fd037…`). The stopped output is preserved.
Native compilation and one full-model Metal probe through the eight-argument
entry point passed, with exact effective trace parity against a trusted raw run.
This is local current-state inference evidence, not broader quality promotion.
No initializer, donor job admission
or serving admission is enabled.
Branch base is PR315 head `1c43df704f3a480627e2f49e98f88fde5be18567`, which includes
main `93cd16946e73ac3fdfe778c3002e3dd6cb9a2336`. PR315's flat positive-K format
continues to reject sealed native sources and mixed K0. No schema is relaxed.

PR315 has since merged as `a271177a772415bfe6521dd14645e3a7d152a015`.
Main `6385f29` also includes PR318's ordinary-K0 numerical helpers. Its documented
tiny Metal proof covers direct-HM parity, all98 serialized arrays CPU/GPU equal,
all eight latent files unchanged and saturation/resume controls. Those upstream
results are recorded in `latent_ordinary_numeric.md`; this design work does not
rerun them. Mixed schedules/data admission and full-model N256/N512 remain gated.

## Trust roots and observed source

The selected local-native source is
`build/stage1/local_native_prepared_v2/step_00224`. Main supplied its externally
trusted initial binding SHA:

```text
4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6
```

Bounded metadata inspection reproduced that raw `native_binding.json` SHA and
found the declared1066-file inventory and454 preserved source files. This design
work did **not** rehash/copy the model inventory. The selected source has no
latent, bucket or schedule state. Its runtime is the restricted local-native-v3
profile: runtime manifest `7bd117c1…`, call manifest `400716e3…`, operator identity
`4ba50f2c…`. Actor, common, provider/live-I/O and latent serving remain disabled.

The original seal authenticates an immutable **initial** state. It cannot be
current authority after adding latent state, changing a weight, adding a flat
package manifest or rewriting a relative tool location. Its `trained=false`,
unchanged-weight flags and preserved old-state hashes remain historical facts.
Do not edit that old receipt or copy those claims into the new current state.

## Proposed separate layout

Agreed shared outer format: `tern-agent-bound-native-training-package-v1`.
Its state-profile selector must be explicit: local ordinary SFT reuses the native
base SRM/E-U serializer without latent state; joint initialization/mixed training
uses `integer-hybrid-joint-mixed-buckets-v1` and its separate validator. Exact
ordinary profile is `integer-hybrid-ordinary-sft-continuation-v1`, with counter
profile `ordinary_hybrid_session_v1`; the root owner approved these names.
Sharing immutable-asset materialization does not make those update/counter/data
profiles interchangeable or enable an existing full-v1 browser executor.

```text
package/
  training-package.json              current full identity and typed roles
  provenance/
    initial-native-binding.json      original native_binding.json, exact bytes
    initial-BOUND.sha256              original BOUND.sha256, exact bytes
    initialization.json              pinned native initialization evidence
    updates/…                        immutable parent/job/replay evidence
  checkpoint/
    cfg.npy, tokenizer.json, …        selected base and authoritative current state
    native_bundle.json               original relative tool_sources pointer
    tools.json                       original bound runtime metadata, exact bytes
    operator_profile.json
    canonical_fs_profile.json
    native_session/…
    native_calls/…
    tool_sources/…
    native_binding.json              NEW fixed v2 marker; requires outer verifier
    latent/…                         mixed profile only; never a donor graft
    bucket.meta.npy, …               mixed profile only
```

Preserve all existing relative references by moving the complete checkpoint
layout together. Do not flatten components, rename tool directories, rewrite
`tools.json` or remove its now-local `native_bundle.json`. Immutable historical
metadata outside `checkpoint` does not duplicate the old large learned tensors.

The new checkpoint marker declares only a fixed new layout/executor requirement;
it is not a self-authenticating current-weight seal. It contains no parent-path
locator or circular current-package hash. The outer verifier receives the package
root and independently expected ID explicitly. Old `native_binding.verify` fails
because there is no old root BOUND seal, and PR315 rejects the root binding marker.
Keep both negative compatibility tests. Raw research CLI execution does not
constitute qualified package loading.

The outer manifest inventories every file except itself, including the marker
and provenance. Every entry has an explicit typed role. It fixes `checkpoint`
as the source subdirectory and pins all runtime/call/operator/canonical-FS assets,
tokenizer, vocabulary/schema/registry and permitted execution flags. No path is
absolute, contains dot segments, traverses a symlink or resolves outside its
declared package root. New native dispatch receives checked `checkpoint` paths;
existing flat job validators are never made to infer this layout.

## Current-state receipt

Current authority binds the complete new inventory and separately trusted parent
identity. Distinguish an initial-native-seal parent, a current-training-package
parent and a raw checkpoint inventory with explicit identity kinds; do not
overload their SHA domains. The main owner approved
`raw-native-checkpoint-inventory` for the v3 run whose actual source was raw
checkpoint32 (inventory `118f9eaec6356f228950ee9687d8369156223f5206c107a36788c343e27fbed7`).
That source kind requires pinned `source-state.json` evidence and a trusted
observer that authenticates the complete raw snapshot, explicitly resolved fixed
RUN metadata, common initial binding and actual invocation/configuration. An
inventory alone does not qualify a package or establish exact data-RNG resume.
Every carried clock domain must be checked against that actual source, not just
the earlier initial binding. Settings changes and a fresh objective/data RNG
session must be declared explicitly rather than called an exact resume.
The immutable initial seal remains the protected-asset/comparison baseline,
even when a later run actually starts from a different raw checkpoint.

The metadata-only extractor `scripts/local_native_source_witness.py` preserves
that source context from an independently pinned prior preflight. The concrete
checkpoint32 witness is
`verification/native_raw_step32_source_state_20261108.json`, raw SHA
`dcd346213ddc186bda1fdf392928102b77dffd7a38df5b643b4c084c700ac31f`.
It binds all443 checkpoint file pins, seven effective fixed RUN metadata pins,
every observed base counter and E-U313733 to the original successful preflight.
It reads metadata only, and explicitly records no new source rehash, new-run
authentication, current-package qualification, numerical replay or data-RNG
resume. Five extractor tests pass; altered ready/inventory bytes or independently
supplied source/initial identities fail. A later actual local observer must
verify the live source bytes/effective metadata against this witness and bind
the actual new configuration/execution receipts before creating an archive.
It records, without recursive hashes:

- Outer format, training ABI, numeric executor and initializer profile IDs.
- Immutable initial raw binding SHA and relative historical receipt locations.
- Actual source parent with its explicit identity kind, independently of the
  initial protected-asset baseline.
- Current protected asset pins and current learned/optimizer/continuation hashes.
- Exact source and target schedule/mapping/data identities and qualification.
- Native initializer or replay executable/source pins and independently verified
  operation receipt references, kept outside trainable parameters.
- Actual operation-scoped base-weight/optimizer changes, latent initialization
  and training status. First fresh initialization preserves all base learned and
  optimizer bytes; it adds new latent state without claiming a training update.
- `promoted=false` and unchanged disabled serving features until separate gates
  prove a permitted change. Current learned policy evidence is package-specific.

Use one canonical contract encoding, browser-safe integers or explicitly typed
decimal strings for larger seed/counter fields. Do not reinterpret a raw initial
binding SHA as a semantic hash produced by a different JSON serializer. Its raw
bytes remain the trust input.

A post-training binder must not reuse old preserved-weight hashes as its current
inventory or retain an inaccurate unchanged-state claim. A donor result requires
independent native replay. A trusted local run may instead authenticate origin
through a separately supplied local observer, while explicitly recording
`independent_numerical_replay_verified=false`. Both preserve fixed bytes and
issue a new current receipt. Neither establishes improved quality or permission
to advertise a service.

## Local ordinary-SFT output rebinding

The same immutable-asset/current-state layer must support the root owner's local
ordinary-SFT path. It starts from the immutable selected base/runtime package and
writes fresh current model state. Its ordinary native CLI counter profile is
declared separately from the mixed `phase_stride65_global_v1` profile. Do not add
latent state or mixed counters merely to fit a package container.

Take the actual candidate learned/U/SRM bytes from the explicitly selected native
checkpoint. Do not replace them with parent arrays, average them, zero moments or
reconstruct counters. Rebinding does not by itself authenticate a numerical update;
the job's independent validation/replay and fixed quality gates remain separate.
Reject unsupported extra optimizer families or adapters rather than assigning
them protected roles and then changing the training mode silently.

Native training output may copy canonical `tools.json` and write a borrowed-parent
`native_bundle.json`; that locator is audit metadata, not materialization authority.
Resolve all runtime/call/operator/canonical raw-tool assets from the separately
trusted parent. The writer's pointer may name the parent checkpoint rather than
its `tool_sources` subdirectory. Do not follow it to choose weights. Emit the
already-proven local relative pointer and layout in the new checkpoint, recording
that explicit metadata relocation and the raw incoming pointer hash.

Compare incoming tool metadata against the trusted parent's **canonical bound**
tools identity. The older `7370c6…` raw source-tools pin is historical provenance,
not the expected canonical post-training tools bytes. Preserve runtime, calls,
operator, tokenizer, schema, token IDs, grouped mapping and all fixed circuit
assets exactly. Candidate metadata incompatible with those fixed interfaces
requires an explicit different profile, not a quiet rebind.

`HT.run_file` can leave optional tokenizer/configuration files at the training
RUN parent. The adapter receives the explicit job/run roots and pinned inventories;
it never searches arbitrary filesystem ancestors or the host working directory.
For each fixed metadata member, record its approved source (checkpoint, the
explicit job-run inventory, or the trusted parent) and verify the expected pin.
If a step/run copy differs, reject it rather than silently prefer a parent copy
that conceals the effective training configuration. Missing required metadata
fails. Training preflight must also record effective input metadata resolution;
post-training packaging cannot retroactively prove what an ambient fallback did.

One narrowly specified cfg transition is permitted: a native save can emit a
different NPY header while retaining the identical twelve int64 configuration
values. Check dtype, complete shape/order/length, absence of trailing bytes and
every known/unknown vector value against the trusted profile. If and only if
the values agree exactly, an explicit receipt may canonicalize the cfg file to
the parent's exact bytes. Record incoming/outgoing raw hashes and the exact-value
check. Do not normalize other learned/optimizer arrays, ignore B/T or extension
slots, or conceal a changed model configuration as a header repair.

Current modification flags describe the actual operation, with byte-serialization
changes distinguished from tensor-payload changes when that distinction matters.
Do not claim effective learned updates solely because an NPY header changed.
Preserve candidate learned/optimizer files byte-for-byte and record their hashes;
cfg canonicalization and runtime-pointer relocation are explicit metadata
transitions. Keep the initial raw binding and its unchanged-weight flags only
as historical evidence. The new current receipt records accurate training and
modified-state facts while `promoted=false` until the fixed judge passes.

## Explicit fresh-zero initialization

Main chose the preserved base224 as the next source. A numeric owner must provide
the separately versioned native initializer and its exact parameter/U/freeze/seed
profile. Do not graft smoke6 or other trained latent state onto this base.

Under a granted resource lease, first verify the complete externally pinned
initial inventory. Preserve every base matrix, scale, gain, grouped-head mapping,
optimizer member and family-specific counter. Add the eight native latent files
through the approved initializer, with exact initial-state pins and provenance.
Record the independently carried base counter baselines; do not replace them
with a new global update count or infer uniform offsets.
Pin optimizer seed derivations as well as backward seed/counter domains; copying
serialized U state must not silently change its subsequent random stream.

New mixed global/class counts, latent offset, schedule slot and each bucket
cursor must be explicitly declared by the new initialization profile. Zeros are
new initialization values only where that profile requires them, not invented
claims of carried legacy history. Gradient-counter/seed domains and normalization
must match the numeric mixed profile. Initial latent state does not enable a
latent serving executor.

All-positive legacy continuation and its identity-preserving schedule relocation
remain different operations. New ordinary K0 must clear hooks/DXIN and skip the
latent update entirely; each of the eight latent files stays byte-identical on
an ordinary visit/save/resume. Positive K1/2 has its own update rule. The mixed
schema/counter/data conditions remain in
`latent_mixed_joint_compatibility_review.md`; this adapter does not implement them.

## Exact mixed schedule and pin agreement

The package owner reviewed protocol draft commit
`5e839da9cb4e7d283523fa1331ccc478e7dc7b1e`, file SHA
`16a1ffa05f092296b565751d7206278a249c22c219fa342bbd402062df24dcb7`.
Agreed logical-v3 keys are exactly `version`, `kind`, `training_profile`,
`gradient_counter_profile`, `dataset_canonical_sha256`, `buckets`, `order`.
Values are version3, `exact-phase-mixed-schedule`,
`integer-hybrid-joint-mixed-buckets-v1`, `phase_stride65_global_v1`.
Each entry has exactly `id`, `class`, `state_encoding`, `N`, `K`, `S`, `pin`.
Counter class order is language_sft0, skill_sft1, actor_phase2. Ordinary is K0 /
implicit_zero / N1..512; actor is K1/2 / dense_committed / N1..64. Existing ID,
size, order, strict-key, exact-integer and path bounds continue to apply.

The independently recomputed serialization vector has file SHA
`9886696c3dab74ffbea253eb75164d95d769342420dfa59cf6c93a5b25bae01e`
and content pin
`82e81ac0ca0bd53b6d1dc856fdd450056e82f8a23e7474ec14f27dfdcf4930a0`.
Its exact prefix is:

```text
phase-mixed-bucket-v1
class:language_sft
state_encoding:implicit_zero
```

Every line has a trailing LF. Fixed slot order is tokens.npy, targets.npy,
ledger.npy, initial_z.npy, sft_metadata.jsonl, sft_manifest.json,
phase_metadata.jsonl, phase_manifest.json. Present arrays use the existing
dtype/shape/size/raw-SHA syntax with shape spaces such as `[1, 4]`; present
sidecars use `utf8:-`; absent entries use `name:absent`. Class-incompatible files
must fail. The new mapping parser must validate this logical profile, not just
compare its raw hash. Old logical parsers keep rejecting it.

This vector is deliberately fixture-only and has no admissible SFT certificate.
The independent check decoded all four supplied raw payloads, checked their
lengths/hashes, NPY dtype/shapes/values, four explicit absences and all eleven
inventory lines, then recomputed the pin. Changing shape spacing or dropping the
final LF changed the digest. The exact trusted producer manifest/role/mask/zero-
history/capture certificate remains a separate agreement and admission gate.

## Validation and staged activation

The local ordinary path now implements tiny filesystem/schema fixtures for:
historical raw-pin checks, complete role inventory, layout containment, unchanged
relative tool/runtime resolution and negative tests proving both old readers
reject it. Reject incomplete/extra state, stale parents, partial receipts and
rewritten fixed assets before a native run. Do not call full-model hashing from
a metadata-only preflight.

`tfs.native_rebind_plan` authenticates the initial seal, explicit candidate
inventory and pinned RUN metadata without writing a checkpoint.
`tfs.native_training_archive` preserves current learned/optimizer bytes and
relative fixed assets in the new layout. Its externally supplied observer must
authenticate the selected local execution and source parent. The current receipt
distinguishes the selected checkpoint update count from the full run's completed
count, and compares modifications against the immutable initial binding.
`tfs.native_training_launcher` verifies the complete archive and separately
pinned executable/prompt bytes before preparing the explicit eight-argument
evaluation entry point. The native metadata guard checks that mode and the raw
manifest pin before loading model parameters. The existing six-argument initial
binding gate remains available.

The 49 focused CPU fixture cases passed in 18.580 seconds with zero failures or
errors. They include injected mock observations, not actual native execution.
The pure Tern marker was interpreted by those cases; its compiler parser/checker
also passed. No native binary or full-model artifact was produced by these checks.
Reproduce with `TERN_NO_GPU=1 TERN_DEVICE=cpu TERN_THREADS=1` and the repository
Python environment running `pytest -q -n0 tests/test_native_training_archive.py
tests/test_native_training_launcher.py`. The unused first actual-model read-only
preflight lease was revoked. A separately granted one-shot preflight subsequently
passed against the actual checkpoint in 3.863 seconds (392704 KiB peak group RSS,
61% minimum free memory, no leftovers). Its source/candidate inventories and
typed-array/RUN checks are preserved under
`verification/native_step32_preflight_20261108/`. A separately granted copy wrote
an unverified partial archive, then the guard stopped it at its 512 MiB RSS cap.
The exact stop receipt is preserved under
`verification/native_step32_materialize_stop_20261108/`. The bounded streaming
replacement passed63 combined CPU fixtures, then a fresh actual preflight and
second materialization under separate grants. Current package
`f58fd0371deea93e62b8d5a64d264319fecc69ffa2d59f37fc9a5e81fa90e363`
passed full integrity and unchanged-input checks in14.668 seconds (522864 KiB
peak,55% minimum free memory, no leftovers). Exact evidence is in
`verification/native_step32_archive_20261108/`. This is local-observed package
integrity. Subsequent separately guarded native compilation and case21 Metal
inference passed with exact1376-cell effective trace parity against the prior
trusted raw run. The entry-point evidence is in
`verification/native_current_marker_gpu_20261108/`; quality and serving gates
remain separate.
Main's trusted local raw-checkpoint skill evaluation proceeds independently of
this portable archive work.

Then pair the numeric owner's tiny initializer and mixed K0/positive proofs with
exact package input/output inventories. Check independent base clocks, per-class
counts, all cursor/seed domains, ordinary latent-byte immutability and exact native
replay. Preserve the original seal bytes. Complete-package snapshot/restore must
also restore current authority and provenance; a live serving switch and resumed
behavior require separate evidence.

Only after those contracts agree, request one bounded full-source materialization
and full-model probe from the exclusive resource queue. N256/N512 support has
its own numeric/resource gates. Actual compiler/runtime shader dependencies
must be bound along with the executable before a qualified portable executor is
claimed. No browser joint executor is inferred from native success.

Finally apply the unchanged language/assistant retention, native skill correctness
and held-out actor-benefit gates. Training targets require certified provenance,
loss masks and split isolation. A numerical actor-phase update is not a learned
actor request or a verified peer workflow. Promotion, serving, capability
re-advertisement, network operation and rollback behavior remain explicit stages.
