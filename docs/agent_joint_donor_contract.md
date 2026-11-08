# Joint bucket donor contract: unbound first profile

Proposed ABI: `integer-hybrid-joint-buckets-v1`. This is a distinct contract;
the existing `integer-hybrid-full-v1` path continues to reject latent and LoRA
state. A separate unqualified source archive and opted-in native mechanics job
are implemented and have a tiny GPU/independent CPU replay proof. Production
donor admission, a joint browser executor, quality promotion, serving and growth
remain unqualified; the inventory helper alone admits none of those operations.

The first implemented operation is **one donor continuing one exact source checkpoint**,
followed by independent exact native replay and selection of that whole verified
continuation as an unpromoted candidate. It does not average/blend SRM moments,
E-U accumulators, latent U, seeds, global counters or bucket cursors. Quality
evaluation, promotion, capability rebinding and serving remain separate gates.

## Evidence from the current full-model source

The four-bucket checkpoint is
`runs/stage1-bucket-smoke-20261108-ee9fa2f/step_6`: D768, twelve layers, V179334.
Its native provenance is explicitly
`carried_synthetic_run3_and_actor_smoke_unreviewed`, not a quality certificate.
Inspection finds distinct clocks:

| State | Current value | Required treatment |
| --- | --- | --- |
| Dormant E SRM `E.ct.npy` | 0 | Preserve independently |
| Active base/group/gain rules | 313707, 75 domains | Preserve each rule's complete state |
| E trit-U `E.tst.npy` | 313707 | Preserve separately from E SRM |
| Latent U | 8 | Preserve accumulator, normalizer, limbs, seed and flips |
| Global phase | 6 | Preserve with latent offset2 |
| Schedule/cursors | Position0, four zero cursors | Preserve independently of phase modulo |
| Rule/latent seeds | 20261108 / 0 | Preserve both binary int64 domains |

The global phase already includes an earlier fixed-bucket training history.
Consequently `phase % schedule_length` does not reconstruct the schedule cursor.
The current schedule's raw hash is
`e45c47f2e798d8ea304ae15f4e29047505632d880442a2f53df4e6721fe96b0b`.
Its four bucket paths are absolute paths on the original machine.

`crowd.agent_joint_contract.describe_checkpoint` checks 440 required base/rule/
continuation array headers, small continuation values and the existing eight-file
native latent inspector. It reports remaining source files requiring explicit
classification/materialization. It neither loads nor hashes the large base
arrays. Its `header_inventory_sha256` cannot authenticate parameter contents;
`full_weight_hashes_checked`, base binding, donor admission, browser qualification
and quality all remain false. A fixture explicitly changes parameter bytes while
preserving the header digest to demonstrate this limitation.

## Package and state classification

The future package must bind a complete portable byte inventory and the exact
base/latent pair, rather than accept modules merely because their widths match.
Borrowed tool chains must be materialized through the existing resolver.
Compiled skills, companions, actor/controller/provider/parser/projector graphs,
schemas, vocabulary, grouping/padding/query/RoPE maps and ABI/profile bindings
remain protected and independently pinned. Presence of an actor metadata file
does not prove that controller executes.

The explicit serializer inventory must cover:

- Base/head masters and adaptive row scales, every gain, every associated SRM
  moment/normalizer/counter, and all E-U files. E row scales are frozen in this
  profile. Dormant E SRM state must still be retained byte for byte.
- Native latent-v2 master, frozen row scales/gains, U accumulator/rule metadata,
  training metadata, and redundant array/JSON counters. Immutable cells in mixed
  metadata remain pinned; only enumerated continuation cells may change.
- Bucket phase/position/cursors, exact profiles/order, both seeds, raw schedule
  and its pin, and preserved latent-origin provenance.
- Complete static assets and explicit historical provenance. Ephemeral decoder
  caches, actor z/ledger/mailboxes, live handles/keys and transport state are not
  trainable checkpoint assets.

Native-generated path-bearing `policy.json`, borrowing pointers and similar
sidecars need an explicit provenance classification. Native/browser physical
paths cannot be treated as differences in numeric learning state or silently
rewritten in an authoritative source. This classification is not finalized by
the header helper. Full file hashes and source inventories are still required.

## Logical schedule versus physical materialization

`Buckets.load` currently hashes raw schedule bytes and resolves its paths
literally. Rewriting those paths into a browser/worker directory changes
`schedule.pin`, invalidating exact resume. Reusing original absolute host paths
for a native worker is not a portable materialization strategy.

The numeric owner is designing a separate versioned mapping. The required
contract is an immutable logical schedule plus an independently pinned mapping
from every bucket index/original logical path to a job-relative materialization.
Every mapped dataset must retain its exact original file inventory, native
dataset pin and authorization/provenance sidecars. Missing/duplicate/remapped
indices, profile differences, stale raw schedules and altered bucket bytes must
fail before training. Mapping must not reset or reinterpret any continuation
state. Root will adopt the owner's committed semantics rather than invent a
host-side schedule rewrite or another optimizer path.

## Job, replay and candidate gates

A new joint job must bind source package/full byte inventory, protected assets,
base and latent optimizer domains, source phase/cursors/seeds, raw schedule,
materialization mapping, every bucket inventory/certificate, decoder profile,
native executable/source pins, exact update/cadence budget and frozen evaluator.
Seeds outside browser-safe integer range require an exact binary/decimal-string
representation; narrowing int64 cells to JavaScript Numbers is not allowed.

Dataset capture provenance and current trainable weights are distinct. A sealed
authorized actor trace may be used for continued supervised updates without
pretending it was captured under every subsequent weight version. Keep original
capture/profile/tokenizer namespace and split/holdout evidence; do not relabel
teacher or manually scheduled numeric traces as learned coordination. Genuine
nonzero-history parity is useful numeric evidence and does not by itself supply
compiled authorization or a quality certificate.

Replay must start from the complete pinned source with all carried state. Every
authoritative mutable byte must match the actual donor output after replay;
protected bytes must remain exact. Candidate selection retains the complete
continuation with no momentum reset or cursor averaging. The existing full-v1
`momentum=zero` adapter is incompatible. Generic native `check` currently treats
latent/bucket updates as unknown immutable files, and generic merge does not
materialize nested latent paths; it cannot be reused without a reviewed native
extension. Even a one-result mean must not be assumed equivalent to selecting
all optimizer/continuation bytes exactly.

First proof gates: native single-donor update and independent exact replay;
uninterrupted versus save/resume at checkpoint boundaries; corrupted base,
latent, dataset/mapping, seed/counter and protected-asset failures; then a
separately qualified browser serializer/executor with exact native replay.
Browser ABI, compiled trainer and continuation file layout need explicit pins;
the ordinary browser trainer's `train` entry point does not execute recurrence.
Heavy/full-model runs require the existing exclusive resource lease and guards.

## Remaining quality, growth and network gates

The initial candidate remains unpromoted until the main-owned frozen skill,
coordination, language/assistant and split/holdout evaluation approves it.
Reduced fitting loss or a verified serializer is not that approval.

Full-package growth needs its own versioned transition. Latent insertion-layer
mapping, changed dimensions, existing U statistics and base/E rules cannot be
silently padded/reset while claiming preservation. Verify whole-model grouped
word/group scores and runtime behavior, retained static interfaces, continued
training, and useful measured capacity benefit against the original controls.
Current full-v1 latent-growth rejection remains in place.

The new package identity must feed a newly verified signed capability descriptor
before serving. Signed stream result flags, compiled replay/correlation/wake,
aggregate issue-time reservation and approved live bootstrap remain separate
network bindings. No new ABI name or source inspection bypasses those gates.

## Implemented unqualified source container

`crowd.agent_joint_package.create_source_package` now materializes a
`tern-agent-joint-source-package-v1` with kind
`unqualified-raw-bucket-source` or `unqualified-logical-bucket-source`. It can
archive raw-v1 schedule/bucket-v2 sources and already-produced logical-v2/
bucket-v3 sources; neither kind is a qualified executor profile.
`check_source_package` always requires an externally trusted package ID. The
existing full-v1 validator rejects this different format.

Creation requires a trusted SHA256 of the **complete original file inventory**,
including every parameter, optimizer, latent and continuation byte. Every source
file not classified by the native header schema needs an explicit protected
classification. The existing portable materializer resolves circuits/discovery
tables, rewrites functional tool directories and removes the active borrowing
pointer. All resulting circuit/discovery/explicit-runtime assets, plus the
rewritten functional `tools.json`, require complete independently supplied
capability pins. Missing pins reject the output; merely copying an old locator
cannot certify a new runtime/profile.

The manifest retains the original source inventory. Validation compares every
source snapshot byte except those explicit locator transformations, checks every
materialized byte/role/static pin, and re-derives immutable profile and current
class-specific continuation metadata. Source files are checked again after the
copy. Role changes, mismatched pair/counters, self-rehashed graph corruption,
unknown or duplicate manifest keys and caller-invented qualification fields are
rejected. Latent master/U/continuation fields have explicit roles; fixed scales,
graphs, schemas and namespace metadata remain protected.

Both source and materialization budgets default to64MiB, checked before wide
hashing/copying. Materialization uses a conservative size upper bound and this
first profile requires regular symlink-free input trees. The actual23 source
component directories inspected for feasibility satisfy that constraint. Full
model copying/hashing requires explicit larger budgets and the external resource
lease. No such wide copy has been performed for this prototype.

The container does not validate actual dataset contents, run an update, perform
the logical schedule transition, construct a verified donor candidate, qualify a
browser, switch serving or issue an advertisement. Its qualification is fixed to
`unqualified-source-snapshot`. Synthetic fixture tests prove byte/role/binding
behavior only; they cannot certify a training source. In particular, the current
raw model's legacy FS metadata cannot stand in for the new prepared canonical
FS64/runtime/profile that Stage1 is explicitly versioning.

Portable-source inspection verifies logical identity, historical mapping bytes/
pin, paired transition-history files and exact legacy projection. It never opens
directories named by a historical mapping. The original parent optimizer state
is absent from a later snapshot, so schema/history consistency cannot verify the
historical transition's small-state claim. The returned
`source_transition_state_verified` remains false; an explicit fixture shows that
a different well-formed historical small pin cannot turn into verification.
Native replay against the full trusted parent is still necessary.

`crowd.agent_joint_schedule` implements the external path-free logical-v2
producer and structural legacy-to-logical projection check from numeric proposal
`9fb3bc3`. It requires the original raw SHA, explicit ordered IDs and dataset
identity; IDs are never inferred from old path spellings. It rejects duplicate
keys, unknown fields, changed bucket/profile/pin/order and unsafe integer types.
The producer writes separate canonical bytes; validators preserve raw pins and
never silently reserialize a pinned input.

The actual four-bucket logical artifact and raw-pin projection are recorded in
`verification/joint_logical_schedule_20261108.json`. The original schedule bytes
remain unchanged. These checks do not read dataset arrays, verify optimizer
state, change bucket metadata to v3 or supply a native transition receipt.
Physical mapping and explicit transition producers now match the agreed native
profile `94ab7aa` (`latent_portable_schedules.md`). The mapping is pinned
independently per job, covers every explicit ID once and uses contained relative
directories with no symlinked components/data/optional sidecars. Validation of
paths is not validation of dataset contents. The native loader recomputes the
actual data pins before an update.

The transition input carries the exact fixed-name small continuation inventory
pin. It does not replace the full source parameter/U/SRM inventory. Unit cases
explicitly show a changed base optimizer byte is invisible to that small pin,
while full source-package validation rejects the change. Root's external
producer reproduces the logical, mapping and transition bytes retained by the
numeric owner's tiny native GPU proof exactly, without rerunning that proof.
No native runtime code was changed by these external producers.
