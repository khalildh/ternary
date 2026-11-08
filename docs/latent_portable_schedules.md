# Portable exact-phase schedules

The bucket trainer accepts the existing path-bearing schedule v1 unchanged.
Path-free logical schedule v2 requires a separate physical mapping:

```sh
latent_bucket_train latent-buckets BASE LATENT logical.json FRESH_OUT STEPS \
  mapping=mapping.json from_opt=1 base_seed=20261108 seed=0 etrit=1
```

This is numeric continuation infrastructure. It adds no actor authorization,
learned THINK policy, training data, or quality claim. The external package/job
owner must independently pin the full source checkpoint, all input files,
executable, options and expected candidate inventory. A schedule or transition
digest alone does not authenticate model or optimizer bytes.

## Immutable logical identity

The logical JSON object has exactly these fields:

```json
{"version":2,"kind":"exact-phase-logical-schedule","dataset_canonical_sha256":"<64 lowercase hex>","buckets":[{"id":"explicit-ID","N":21,"K":1,"S":1,"pin":"<existing bucket SHA256>"}],"order":[0]}
```

Bucket IDs are explicit, nonempty, unique strings up to 256 UTF-8 bytes. N/K/S
bounds and array checks match the old scheduler. Each bucket pin binds actual
array bytes, sizes, dtypes and shapes plus exact actor sidecar bytes/absence.
Actor certification/profile checks remain enabled unless the existing explicit
`allow_synthetic=1` test option is used. Dataset canonical SHA is an externally
pinned identity declaration; the per-bucket data pins are recomputed locally.

The producer uses the external package contract's canonical JSON representation
(sorted keys, compact separators, UTF-8, browser-safe integers, no LF by default).
Native loading hashes the actual bytes, including any whitespace, without
rewriting them. Duplicate or unknown object keys are rejected at each schema
level. Copy the raw logical bytes unchanged between machines. An added trailing
LF changes the logical pin and is rejected on ordinary resume even if the parsed
schedule is equivalent.

## Separately pinned physical mapping

The mapping object has exactly these fields:

```json
{"version":1,"kind":"exact-phase-physical-mapping","logical_schedule_sha256":"<raw logical SHA256>","buckets":[{"id":"explicit-ID","path":"datasets/bucket0"}]}
```

Every logical ID must be mapped once. Paths are relative to the mapping file's
directory. Absolute paths, backslashes, control/space characters and empty/dot
segments are rejected. Every mapped directory component and data/sidecar file
must be nonsymlinked; dangling optional-sidecar symlinks are rejected too. The
native path check uses libc metadata calls only; no Python numerical or path
fallback is involved. The local mapping directory is canonicalized as the
explicit process root, so a machine's normal external root aliases do not become
portable asset paths. The external package boundary additionally validates its
complete inventory and containment.

The external job pins the mapping's raw SHA independently of the logical SHA.
The native CLI verifies mapping-to-logical binding and every bucket's content;
it does not know the externally trusted mapping SHA without that job boundary.
Relocating the complete relative layout preserves both pins. Changing layout
needs a newly pinned mapping/job but keeps the same logical identity, schedule
cursor and independent bucket cursors. Native resume deliberately does not
require the previous run's mapping pin to equal a new job's mapping pin.

V2 checkpoints use `bucket.meta.npy` version3. All other fields retain their
existing meaning: `[3,steps,schedule_position,latent_seed,lr,latent_offset,base_seed]`.
Profiles, order, seed vector and all parameters/optimizer state are unchanged in
format. `schedule.json`/`schedule.pin` contain immutable logical bytes and raw
hash; `schedule.mapping.json`/`.pin` record the mapping used for that output. Those
mapping files are historical run receipts, not an implicit input locator on
resume: provide the current job's mapping explicitly. Previous source receipts
remain intact in the immutable source checkpoint/package.

## Explicit v1 to v2 transition

A path-bearing v1 checkpoint retains bucket meta version2. Ordinary v1 resume
still checks its original raw schedule pin. It cannot silently adopt a logical
schedule. Supply `transition=FILE` with this exact object:

```json
{"version":1,"kind":"exact-phase-schedule-transition","legacy_schedule_sha256":"<old schedule raw SHA>","logical_schedule_sha256":"<new raw SHA>","source_continuation_sha256":"<small continuation inventory SHA>","legacy_bucket_ids":["explicit-ID"]}
```

The ordered ID list is supplied explicitly, never inferred from old path names.
The trainer checks the source's old raw schedule against its old pin, the
receipt's bindings, and exact ordered `(N,K,S,bucket pin)`/order projection into
the logical schedule. Actual data are verified through the new mapping. Legacy
absolute paths are retained as history and never followed during transition.
Extra transition options on fresh runs or already-logical resumes are rejected.

The small continuation digest is SHA256 of UTF-8 inventory text, in this exact
form and fixed order (one LF after every line):

```text
phase-continuation-v1
bucket.meta.npy:<file size>:<raw SHA256>
bucket.cursors.npy:<file size>:<raw SHA256>
bucket.profiles.npy:<file size>:<raw SHA256>
bucket.order.npy:<file size>:<raw SHA256>
policy.seeds.npy:<file size>:<raw SHA256>
schedule.pin:<file size>:<raw SHA256>
```

This binds the transition to the source's existing continuation fields, not to
an invented cursor or inferred epoch. It deliberately does not stand in for the
external full parameter/optimizer inventory. Existing bounded per-file metadata
hashing is reused; no large model array is read merely to construct this small
pin. The native trainer then loads the exact original base and latent optimizer
state through the existing carry paths, without averaging or reset.
Logical carry preflight requires every configured matrix/gain and its SRM files,
and the complete E-U inventory when that update rule is selected. It refuses
optional projector/head initialization or missing E-U restart instead of silently
taking those ordinary trainer setup paths. This presence check does not replace
the external full-file hashes or optimizer schema checks.

The first new checkpoint changes only the metadata version before normal
updates advance its real counters; every remaining metadata field and bucket
cursor starts at its source value. The original source is never changed.
`schedule.transition.json`, `schedule.legacy.json` and `.pin` preserve the exact
receipt and legacy schedule in the new lineage and are copied unchanged on
subsequent logical resumes. Historic `latent_origin.json` bytes are preserved.
Policy/native preparation source paths remain protected provenance. Active
`native_bundle.json` and tool directories are functional locators and require the
external package owner's separately pinned materialization transformation.

## Counter and donor semantics

Do not require all optimizer families to share a counter. In particular, trit E
uses E-U rather than E's SRM update; the tested full-model donor has E SRM count0
and E-U count313707. Each family keeps its own count, EMA, accumulator and seed.
The latent U offset and global phase step relation remain independently checked.

The existing external full-v1 donor path rejects latent state and uses a
momentum-zero merger. This change does not extend that donor path. Joint donor
support still requires its separately versioned inventory, independently pinned
replay and exact single-donor candidate replacement. Never average or restart
U/SRM state, masters or cursors to make a portable checkpoint appear compatible.

## Focused evidence

`tests/test_hybrid_latent_portability.py` checks a real native tiny joint run with
distinct base/latent seeds, nonzero E/latent U accumulators, exact-N/K context
transitions, sparse checkpoint cadence and separate-process resume. After a
legacy source is saved, the original data directories are deleted. Explicit
transition and relocated continuation match every numeric parameter/optimizer
file and cursor of original-location continuation; only bucket meta's schema
version differs. Source bytes remain unchanged. Further whole-package root and
physical-layout moves preserve logical identity. No actor certification or
quality is inferred from the synthetic data fixture.

The read-only metadata/transition probe also compares interpreter/native results.
Rejection tests cover duplicate/unknown keys and IDs, changed data/sidecars,
invalid paths, symlinks (including dangling optional files), absent/mismatched
transitions, wrong explicit IDs, changed order/cursors/seeds/pins and raw logical
byte changes. Existing v1 continuation tests remain required.

GPU coverage is opt-in (`TERN_LATENT_GPU=1`) and requires root's exclusive lease.
No full-model transition or joint donor/package acceptance is claimed here.

The focused CPU run passed 37 tests with 3 GPU skips in 17.63 seconds, including
the read-only interpreter/native parity check and existing v1 bucket regressions.

Under exclusive lease PORTGPU-001, the tiny GPU proof passed on
`94ab7aa54c1d89213d89d8108f89f9a9de12a0b2`: 7.20 seconds pytest, 7.479 seconds
whole process, minimum 61% free memory, sampled process-group peak 958,320 KiB
(below 1 GiB), no stop/cap. All 103 numeric arrays matched original-location GPU,
relocated CPU, sparse/dense save and relocated split-process resume comparisons.
Optimizer settings/latent descriptions and preserved lineage also match. E SRM
counter stayed `[0,0]` while E-U and latent U advanced from 3 to 6 in the compared
three-update continuation. The original source inventory remained unchanged.

Telemetry/log and complete source/candidate inventories are retained under this
worktree's ignored `build/portability_gpu_telemetry.json`,
`build/portability_gpu.log`, and `build/portability_gpu_evidence/receipt.json`.
Raw fixture SHA256 values: legacy schedule
`37c32e9ff55845261c419d9886d065bd0ea9bd37bf43061cbfb278098e70b814`,
logical schedule
`560c8adc394877f9a8ffac26e2ce13a1eb254217d68b332737760da4bad46dcf`,
mapping `de832892c550f5e3eac6ae59ca8ecb61036a3b6f79132623479fd4e83c04b57b`,
transition `7d8a0bbdf2a7cee977955a34e5415086cb64c2f1f04649e35db5c251b8b6889d`.
