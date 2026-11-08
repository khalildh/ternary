# Disabled mixed profile: exact contract draft

This is light metadata staging only. No accepted scheduler, trainer CLI, package
validator or donor ABI imports/adopts this profile. The native K0 numeric
foundation is separate PR318. Existing raw-v1, logical-v2/meta3 and the external
positive-K joint ABI remain strict and unchanged.

Root relayed agreement in principle on external ABI
`integer-hybrid-joint-mixed-buckets-v1`, logical version3, native meta4 and a new
bucket content pin. The exact fields below need package/data owner confirmation
before enabling a loader or training entrypoint.

## Proposed logical object

Strict top keys: `version`, `kind`, `training_profile`,
`gradient_counter_profile`, `dataset_canonical_sha256`, `buckets`, `order`.

- version3; kind `exact-phase-mixed-schedule`.
- training_profile `integer-hybrid-joint-mixed-buckets-v1`.
- gradient_counter_profile `phase_stride65_global_v1`.
- Every entry has exactly `id`, `class`, `state_encoding`, `N`, `K`, `S`, `pin`.
- Classes/order in counter storage: language_sft0, skill_sft1, actor_phase2.
- Ordinary classes: K0, exact N1..512, `implicit_zero`, absent dense state files.
- Actor class: K1/2, exact N1..64, `dense_committed`, existing certified captures.
- Stable raw canonical bytes, explicit unique IDs and an ordered index array;
  copy without reserialization. No successful THINK input tokens/new KV slots.

The separately pinned physical mapping retains the exact PR314 mapping format.
The new mixed parser must validate the actual logical object has the supported
v3/kind/profile before resolving paths; matching an arbitrary raw hash is not a
logical-profile check. All existing relative-path, containment, symlink, ID and
per-bucket-byte checks remain. Old logical parsers must reject v3.

## Proposed mixed content pin

Domain separator `phase-mixed-bucket-v1\n`, followed by class/state-encoding
declarations and a fixed-name inventory. Four array slots remain explicit:

| Name | Ordinary | Actor |
| --- | --- | --- |
| tokens.npy | int64[S,N] | int64[S,N] |
| targets.npy | int64[S,1,N] | int64[S,K+1,N] |
| ledger.npy | explicitly absent | int32[S,N,D] |
| initial_z.npy | explicitly absent | int32[S,D] |
| sft_metadata.jsonl / sft_manifest.json | present/pinned | absent |
| phase_metadata.jsonl / phase_manifest.json | absent | existing present/pinned |

Use existing NPY dtype/shape/size/raw-SHA inventory syntax; explicit absence is
part of the pin. Reject conflicting state files/sidecars. Keep the existing 8MiB
per-file cap by sharding S. Dataset canonical SHA is a publisher identity; actual
array/sidecar bytes must be checked independently at native/package boundaries.

An ordinary manifest must bind train split, class/profile/N/K/S/D/V, source
renderer/tokenizer/vocabulary/profile identities, independent episode/document
boundaries, next-token masks and source provenance. The trusted producer must
certify zero committed latent history/no successful latent step, not infer zero
from missing files. Per-example source/role/mask ledger stays pinned; forced
skill outputs/opaque runtime fields are not policy targets. Positive K alone
does not certify actor authorization. Actor evidence keeps its independent
controller/readiness/profile/OTHER-state receipts. Validation records cannot be
used as training input. Exact manifest/ledger fields remain for dataset owner
agreement; no Boolean claim becomes trusted just because JSON parsed.

## Meta4 arithmetic staging

`latent_mixed_counts.tern` implements only immutable header arithmetic:

```text
int64[10] = [4, global_updates, next_schedule_position, latent_seed, lr,
             latent_offset, base_seed, language_updates, skill_updates,
             actor_updates]
```

Require global equals the sum of class counts and latent_U_steps equals offset
plus actor_updates. Language/skill K0 must leave the actual latent count unchanged;
actor K1 orK2 advances U exactly once. Input headers are never mutated. Base
families retain their own rule counters: E SRM0 versus advancing E-U is valid.
No uniform-counter premise is introduced. Existing independent bucket cursors,
class/state profiles and order remain separate pinned arrays/identity.

`from_positive` only checks the numeric legacy meta2/3 and K1/2 profile projection,
preserving all six nonversion header fields and setting audited prior updates
to actor count. It is **not** a transition authorization. Full parent inventory,
audited class history, source/target logical pins, explicit old-ID/cursor mapping,
new-bucket cursors and chosen new-order position require the trusted transition
receipt. New objective/order must not use identity-preserving portability as
permission to reset cursors. Source bytes and all optimizer state stay intact.

The ordinary numerical helpers and unchanged eight-file latent serializer need
to back this metadata in the future runner. Metadata arithmetic alone establishes
neither correct numerical execution nor learned quality. The external new ABI
must independently replay exactly one donor and compare full inventories, class
counters/cursors and latent payload unchanged on each K0 visit/save/resume. No
averaging, restart or old-profile acceptance is permitted.
