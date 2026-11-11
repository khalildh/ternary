# Portable joint-phase continuation: proposed contract

Status: design for coordination, not an implemented or accepted serializer. Based
on main `91e75d55f03c5d2089226741c0f4fe3793e95b47` and the external package
owner's current `crowd/agent_package.py`, `agent_donor.py`, and
`agent_latent_state.py`. No checkpoint, cursor, source pin, or runtime was changed
for this audit. The package owner owns package/job inventory and candidate
admission; the numeric owner owns native continuation semantics.

## Existing failure mode

`latent_bucket_schedule.load` hashes the schedule's actual JSON bytes into
`schedule.pin`, including each bucket's `path`. The four-bucket mechanics fixture
has pin
`e45c47f2e798d8ea304ae15f4e29047505632d880442a2f53df4e6721fe96b0b`
and absolute paths below `actor_phase_capture_v2_split`. Resuming checks the exact
pin, profiles, order, seeds, learning rate, cursor bounds, and latent/base phase
counter relation. Changing paths and replacing that pin would evade the existing
resume identity check. An equivalent dataset at a different location does not
authorize that rewrite.

Each bucket's existing `dataset_pin` already binds the four arrays' byte hashes,
sizes, dtypes and shapes, plus the exact two actor sidecars (including explicit
absence). Its digest contains no physical bucket directory. The sidecars' bytes
may themselves contain historical absolute paths; preserve those bytes.

## Sidecar authority classification

"Provenance" below describes how native code currently consumes a file. It does
not exempt the file from the package's protected byte inventory.

| File or content | Native role and required handling |
| --- | --- |
| Base/head/E parameter masters, scales and gains | Learned numeric authority; exact candidate donor state, never average with parent state. |
| Base SRM master/update state, row RMS limbs and counters; E trit accumulator, normalizer, RMS limbs, seeds and counters | Optimizer authority; preserve all files and cross-file relations. Member-order GPU views are not an independent donor state. |
| `latent/*` parameter and U/train metadata | Learned/optimizer authority under latent-trit-v2; preserve the full reviewed serializer, including accumulator, EMA limbs, seeds, steps, flips and freeze flags. JSON/array consistency must hold. |
| `bucket.meta.npy` | Continuation authority: version, global phase steps, schedule position, latent seed, learning rate, latent offset and base seed. |
| `bucket.cursors.npy` | Mutable continuation authority: independent next-record cursor per ordered bucket. Never initialize from a different run or reset when relocating. |
| `bucket.profiles.npy`, `bucket.order.npy`, `schedule.pin`, `schedule.json` | Protected continuation identity. Current raw schedule bytes conflate logical identity and location. Not donor-editable metadata. |
| `policy.meta.npy`, `policy.seeds.npy`, `dataset.pin` | Fixed-bucket continuation authority. `from_fixed=1` is an explicit new schedule transition, not same-schedule resume. Bucket outputs also retain the seed vector. |
| `cfg.npy`, tokenizer, grouping/padding and RoPE/query/window/codegate/rotation settings | Protected numerical interface; same D alone does not bind a latent module to a base model or preserve a forward pass. |
| `tools.json`, actor schemas and discovery tables; circuit/export/result-projection assets | Protected runtime capabilities. `tools.json` directories are functional locators, as well as carrying token/layout semantics. Materialization requires an explicitly pinned package transformation. |
| `native_bundle.json` | Functional runtime locator, not merely provenance: `tfs.tools.weight_source` follows `tool_weights` with version/cycle/schema checks. Current portable packaging materializes the resolved circuits, rewrites their directories and removes this pointer. Pin both the input inventory and resulting protected package inventory. |
| `policy.json` source/dataset/schedule paths | Currently emitted provenance, not read to restore numeric state by either phase trainer. Preserve the historical bytes; do not use these paths as current locators. `optimizer_restart` is a claim to validate against job/state, not permission to reset. |
| `latent_origin.json` initial source path and declaration | Immutable lineage/claim metadata, deliberately copied unchanged on resume. The declaration cannot be relabeled. A certificate flag is not a trusted admission receipt. Keep the original path as history, not an input locator. |
| `native_preparation.json`, `native_extension.json` source paths | Preparation/extension lineage; no model-loading dereference found in audited readers. Preparation bytes also feed a dataset provenance hash, so rewriting history changes provenance. Protected, not relocation knobs. |
| `metrics.jsonl`, numeric proof logs and capture caches | Run/evaluation evidence, not optimizer continuation state. Keep outside mutable model inventory; explicitly pin any evidence used for admission. Runtime caches are not a substitute for a training checkpoint. |

## Proposed logical schedule v2

Keep a new immutable `schedule.logical.json`, containing only version/kind,
ordered bucket IDs, their exact N/K/S and existing bucket pins, plus the explicit
order array and dataset identity. No filesystem paths. Example (one bucket):

```json
{"version":2,"kind":"exact-phase-logical-schedule","dataset_canonical_sha256":"bb270c0324e87f894e66b2986edf7876723468d2d6aca596aa4b1e5bf67f76a5","buckets":[{"id":"train_N21_K1","N":21,"K":1,"S":1,"pin":"bf319d51dbbf6a1f7f535af9cec41b1e83866a12fc928b7dfbba92eed5826347"}],"order":[0]}
```

The publisher writes canonical JSON using the external package contract's
existing browser-safe integer/canonical-JSON rules. Define the logical pin as
SHA256 of those exact immutable bytes; do not reserialize on copy. Native loading
still validates all supported fields, bounds, unique IDs, profiles, order and
each actual bucket pin. Unknown fields/duplicate keys require rejection in the
producer/contract validator, rather than an ignored semantic side channel.
Changing order, a bucket ID, a profile, data/sidecar bytes, or a loss-bearing
record requires a new logical identity; relocation does not.

## Separate physical mapping

A protected job input `schedule.mapping.json` binds the logical pin to one
relative directory per bucket ID. Paths are resolved relative to the mapping
file's directory, with strict package containment, no symlinks, no absolute
paths, no backslashes and no `.`/`..` segments. All IDs must occur exactly once;
extra, missing or duplicate mappings fail. Do not search historical provenance
paths or silently fall back to another machine's source.

The mapping bytes have their own SHA256 pinned by the job/package manifest.
Mapping identity is distinct from training continuation identity. Moving a
self-contained package preserves both pins because its internal relative layout
is unchanged. A different layout needs a new trusted mapping/job pin, with the
same logical schedule and independently verified bucket content. Record that
mapping in the run receipt; do not overwrite a donor's historical mapping bytes.
The local unpack root is an explicit process input, not serialized authority.

Keep historical `policy.json`, origin and native-preparation paths untouched.
For circuit materialization use the package owner's existing protected-asset
transformation; never treat stripping an active `native_bundle` pointer as an
unrecorded cosmetic path edit.

## Explicit legacy transition

V1 stays supported with its exact old pin semantics. A V1 checkpoint cannot
resume directly as V2 by editing `schedule.json`/`schedule.pin`.

A proposed opt-in transition consumes the unmodified legacy checkpoint, its
exact legacy schedule, the proposed logical schedule, and a separately pinned
mapping. A trusted transition receipt must bind:

1. Source checkpoint/package inventory and the exact legacy schedule pin.
2. Exact ordered projection `(bucket ID, N, K, S, bucket pin)` and order into the
   V2 logical schedule. IDs are explicitly assigned by the transition, not
   inferred later from path spelling. Verify all actual bucket bytes.
3. Source global/schedule/independent cursors, latent offset, seeds, learning
   rate, full optimizer inventory, and base/latent parameter inventories.
4. New logical/mapping pins, verifier executable/source pins and test receipt.

The source remains unchanged. Only an explicitly versioned new output may adopt
the new identity. Proposed `bucket.meta` V3 keeps the existing seven-field
numeric layout with version changed to 3; every other field and all cursors must
equal the source before the first update. Preserve the original schedule bytes
and receipt as protected transition history. A normal V2 continuation needs
neither a new transition nor a cursor rewrite when only the physical mapping
changes. No optimizer restart, parameter merge, training update or quality claim
is authorized by this transition.

## Joint donor admission and native candidate boundary

The external full-v1 path currently rejects latent state and invokes the old
lambda-space merger with `momentum="zero"`. Keep that path rejected for joint
state. Joint support needs a separately versioned ABI and dispatch; do not route
joint state through that merger with a newly permissive file allowlist.

For the first joint contract, accept exactly one verified donor. Independently
replay the pinned native job from the exact parent with the same logical
schedule, physical content, starting cursors, seeds, profile and optimizer state.
Compare every authoritative parameter/optimizer/continuation output, including
the latent serializer, E trit state, both seeds and every bucket cursor. Validate
expected step/counter relations and frozen fields. Then construct the candidate
by exact replacement from that single replay-equal donor; copy protected assets
from the trusted package/transition inventory. Never average U/SRM/masters,
combine cursors, reset momentum, or synthesize a plausible state from counters.
Candidate creation is separate from the external quality/promotion decision.

The allowlist must distinguish immutable numeric interface (`bucket.profiles`,
`bucket.order`, seed vectors) from numeric continuation fields that the job may
advance. Non-numeric descriptions that carry derived counters must be generated
and checked by the pinned serializer, not freely edited by the donor. Exact file
inventory/schema details remain to be agreed with the package owner.

## Required proof before enabling the contract

- Read-only transition validation: identical logical data relocated passes;
  changed sidecar, array byte, profile, order, seed, cursor, optimizer limb,
  missing member or legacy pin fails. Wrong provenance path is never followed.
- Tiny CPU native continuation: legacy same-location update versus certified
  transition + relocated update produces identical numeric state and cursors.
  Repeat sparse-save multi-update and split-process resume, with distinct seeds,
  SRM plus trit E and nonzero latent U accumulators.
- Tiny GPU transition proof versus CPU and explicit native resume; no checkpoint
  synchronization dependency. Request root's exclusive lease before execution.
- Package/native replay proof: exactly one replay-equal joint donor yields an
  exact replacement candidate; stale package/job, changed mapping pin and
  mismatched optimizer/cursors are rejected. Preserve full-v1 latent rejection.
- Only then request a bounded full-model transition probe on the existing
  mechanics donor. It cannot establish quality or autonomous THINK selection.

No implementation is enabled by this document. Schema names, version assignment,
transition receipt and mutable inventory require joint agreement first.
