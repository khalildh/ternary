# Versioned native binding adapter for joint training

Status: staged design, no new loader, initializer, job or serving admission enabled.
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

Provisional outer format: `tern-agent-bound-native-joint-package-v1`. Initial
training ABI: the separately agreed mixed ABI, provisionally
`integer-hybrid-joint-mixed-buckets-v1`. Names require owner agreement before code.

```text
package/
  joint-package.json                 current full identity and typed roles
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
    latent/…                         native persistent state, never a donor graft
    bucket.meta.npy, …               new versioned mixed continuation only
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
identity. It records, without recursive hashes:

- Outer format, training ABI, numeric executor and initializer profile IDs.
- Immutable initial raw binding SHA and relative historical receipt locations.
- Parent current package ID, or an explicit first-initialization operation.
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
inventory or retain an inaccurate unchanged-state claim. It authenticates the
full returned state against independent native replay, preserves fixed bytes and
issues a new current receipt. A signed/hashed training result alone establishes
neither improved quality nor permission to advertise a service.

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

## Validation and staged activation

First implement only tiny filesystem/schema fixtures for the new format:
historical raw-pin checks, complete role inventory, layout containment, unchanged
relative tool/runtime resolution and negative tests proving both old readers
reject it. Reject incomplete/extra state, stale parents, partial receipts and
rewritten fixed assets before a native run. Do not call full-model hashing from
a metadata-only preflight.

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
