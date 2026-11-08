# Experimental mixed ordinary and phase runner

The new `latent_mixed_train.tern` is separate from the fixed/positive-only bucket
trainers. It requires both the `latent-mixed-experimental` command and explicit
`enable_mixed=1`. Existing raw-v1, logical-v2/meta3 and external PR315 positive-K
profiles still reject mixed logical3/meta4; no default admission was broadened.
The external ABI is `integer-hybrid-joint-mixed-buckets-v1`. This runner supplies
native schema/numeric checks, not a producer signature or donor authorization.

```text
latent_mixed_train latent-mixed-experimental BASE LOGICAL MAPPING NEW_OUT STEPS \
  enable_mixed=1 from_opt=1 profile=PROFILE.json \
  source_inventory_sha256=EXTERNALLY_PINNED_PARENT_INVENTORY \
  transition=RECEIPT.json etrit=1 ckpt_every=100
```

Same-meta4 resume omits `transition`. Base and latent state must be in the same
complete BASE checkpoint; no alternate latent donor argument exists. All base,
gain, E-U and all eight latent files must be present. Both seed streams and the
learning rate must match carried metadata. No fresh optimizer fallback or
implicit projector/head/module initialization is permitted. Existing family
offsets remain independent, including E SRM count0 versus advancing E-U.

The full parent byte inventory is independently pinned and verified by the
external package/job gate. The native `source_inventory_sha256` input binds the
explicit transition/receipt to that trusted value; it does not independently
rehash a gigabyte model or authenticate a caller's self-supplied hash. Do not use
native schema checks as a replacement for the external full-inventory gate.

## Logical, mapping and content identity

Logical3 has exact keys `version`, `kind`, `training_profile`,
`gradient_counter_profile`, `dataset_canonical_sha256`, `buckets`, `order`.
Kind is `exact-phase-mixed-schedule`; gradient profile is
`phase_stride65_global_v1`. Entries have exactly `id,class,state_encoding,N,K,S,pin`.
The declaration of dataset canonical SHA is not the per-file verification;
actual bucket file hashes and formats are recomputed. All schema objects reject
unknown or duplicate keys. Raw logical bytes are copied unchanged.

Language/skill entries require K0/N1..512/implicit_zero. Actor entries require
K1/2/N1..64/dense_committed. Each bucket has independent exact-S record cursors;
there is no fake token/context padding and no successful THINK input token.
The mapping keeps PR314's exact separate relative mapping schema and raw pin.
Its loader first validates the actual logical version/kind/training/gradient
profile, rather than accepting an arbitrary matching raw logical hash.

The content preimage is frozen as:

```text
phase-mixed-bucket-v1
class:<language_sft|skill_sft|actor_phase>
state_encoding:<implicit_zero|dense_committed>
```

It then inventories these slots in exact order: tokens.npy, targets.npy,
ledger.npy, initial_z.npy, sft_metadata.jsonl, sft_manifest.json,
phase_metadata.jsonl, phase_manifest.json. Every line uses the existing
`name:dtype:[shape with comma-space separators]:size:rawSHA256` representation;
text uses `utf8:-`, absence uses `name:absent`. Every line ends in LF, including
the last. The pin is SHA256 of all preimage bytes; native pin files add one LF.

The independent complete raw-byte golden vector is
`tests/fixtures/phase_mixed_bucket_v1_golden.json`, vector-file SHA
`9886696c3dab74ffbea253eb75164d95d769342420dfa59cf6c93a5b25bae01e`.
Its content pin is
`82e81ac0ca0bd53b6d1dc856fdd450056e82f8a23e7474ec14f27dfdcf4930a0`,
verified by Python inventory construction and the actual Tern interpreter.
The golden's manifest is deliberately pin-only and cannot pass SFT admission.
All real bucket files retain the existing 8 MiB bound; metadata inputs cap at 1 MiB.

## Ordinary evidence schema

Ordinary arrays are int64 tokens[S,N] and targets[S,1,N]. Dense ledger/z files
and actor sidecars must be absent; their absence is pinned. The loader allocates
only empty state placeholders for ordinary data, not an S*N*D zero tensor.
The profile file has version1, kind `exact-phase-mixed-data-profile`, five raw
renderer/tokenizer/package/runtime/operator SHA256 fields and `latent_think_id`.
Its exact bytes/pin are carried and checked on same-meta4 resume.

Manifest exact keys are version,kind,split,class,N,K,S,D,V,state_encoding,
renderer_sha256,tokenizer_sha256,package_sha256,runtime_sha256,operator_sha256,
source_sha256,certified_zero_history,successful_latent_steps,latent_think_id,
decoder_profile. Version1/kind `ordinary-zero-state-sft-bucket`, train split,
dimensions, implicit-zero declaration and all five profile bindings are checked.
The manifest's package binding is the fixed capture/producer baseline package,
not the ID of every later trained candidate/parent. The current parent inventory
is independently bound by the job/transition.

Agreed scalar hash domains are raw native binding for baseline package, raw
runtime manifest, semantic operator profile (raw profile separately parent
bound), raw tokenizer, and the shared `ternary/tokens.py` rendering-reference
file. Source SHA is the raw dataset manifest inventorying tokens, mask and
lineage. Document SHA uses the pinned canonical helper: chat-v1-bos moves the
single leading BOS0 to terminal EOT0; uint32-le-eot0-v1 is already canonical.
Hash unsigned-u32 little-endian bytes, with no ASCII domain prefix. Spans index
the actual rendered sequence, with width N+1 and target origin at start+i+1.
The last target must be checked against independent trusted source at start+N;
there is no extra unauthenticated last-target self-witness field.

Decoder profile keys are query_levels,rope_int,trained_T0,yarn_length,
probability_bits,KVQ. They must match the configured source model with Q15.
Each metadata JSONL record has exact index,document_id,document_sha256,span,
origin,mask,successful_latent_steps,initial_state. There must be exactly S rows.
Span [start,end] has nonnegative start and width N+1. Origin/mask have length N;
origin is policy/prompt/runtime/tool, mask is 0/1 and 1 iff policy. Targets are
unmasked iff mask 1; for i<N-1 an unmasked target must equal tokens[i+1]. All-masked
records, added latent THINK inputs/targets, nonzero history and successful
latent steps are rejected. Last-target/source-document authenticity and actual
zero-history certification still require the pinned trusted producer receipt.

Actor data keep the unchanged existing authorization/profile/OTHER evidence
checks and pinned phase files. Positive K alone is never actor-origin proof.
The native Boolean declarations cannot replace independent receipt/circuit
replay. Synthetic test fixtures are not eligible production actor data.

## Counters, transition and checkpointing

Meta4 is int64[10]: version4,G,next_position,latent_seed,lr,latent_offset,base_seed,
language_updates,skill_updates,actor_updates. Require G=sum(class counts) and
latent_U_steps=latent_offset+actor_updates. Ordinary visits increment only G and
their own class count; K1 and K2 actor visits each increment latent U once.
Backward quantization counter is 65*(G+1)+phase, with the existing separated seeds.

Meta2/3 source conversion requires an explicit
`exact-phase-mixed-curriculum-transition` receipt with exact fields:
version,kind,source_inventory_sha256,source_schedule_sha256,
source_continuation_sha256,target_schedule_sha256,data_profile_sha256,
audited_class_counts,old_buckets,new_buckets,next_schedule_position.
Version1 and the agreed full parent pin are checked. The small continuation
inventory uses PR314's six fixed metadata files; it is not a model byte pin.
Audited old counts must be [0,0,oldG] for this first all-positive conversion.
Old rows contain source_index,id,cursor, in explicit source-index order; new
rows contain id,cursor. Every target ID occurs once. Old profile, original actor
bucket byte pin and cursor must remain exact; new bucket cursors and the new
order position are explicit. No old path is used as a current locator.

External verification must authenticate that audited class history and full
source inventory. Changing an existing meta4 curriculum is deliberately not
supported by this first transition. Normal meta4 resume retains its logical
pin, profile bytes, immutable class/profile/order arrays, all cursors and clocks.
Original receipts/logical bytes and older portability evidence are copied as
protected history; they cannot be silently relabeled as a new objective.

Ordinary visits use direct HM forward/backward with no latent hook or DXIN,
existing base-only updates and an in-memory check of all exported latent
integers against the current eight-file payload. Actor visits use existing
unrolled policy and write only a small current latent payload cache. The previous
owned cache is removed, never the external source. Full base checkpoints occur
only at the requested cadence and final step. K0 saves stream-copy all eight
unchanged payload bytes, including valid noncanonical JSON/NPY formatting.
No Policy/Train/Tape descriptor escapes a visit/checkpoint helper frame, so it
cannot retain the old model context during the next shape transition.

## Evidence and next resource stage

Fifteen focused checks passed in 11.00s on tiny native CPU/interpreter fixtures:
golden pin, whole/dense/sparse/split resume equality of every serialized numeric
array, per-visit K0 byte preservation, real K1/2 updates, source immutability,
strict old-profile rejection and negative manifest/mask/state/THINK/producer/
transition/cursor/inventory controls. A five-visit language0/actor1/skill0/actor2/
language0 run carries G3 to 8, latent U3 to 5, E-U3 to 8, and E SRM stays [0,0].
Class counts end at [2,1,5]. These are synthetic numerical mechanics fixtures,
not certified actors, a signed curriculum, browser admission or quality evidence.

Actual source cfg read without allocating the model is D768/L12/H8/F80/V179334.
At B1 with stored Metal attention, PH plus S/DPS/DS requires about 22 MiB at N256
and 88 MiB at N512. Ordinary implicit encoding avoids an additional 0.75/1.5 MiB
on-disk ledger per record. Packed E/base/U/LP accumulators remain dominant and
mostly N-independent; linear/backward/latent scratch and gathered-head sorting
also grow with N. These figures are component sizes, not measured peak RSS.
Use one context, heap 512 MiB/four threads, an 8 GiB process-group cap and 25% free
floor for an eventual bounded full-model probe, N256 before N512. No model was
allocated to produce this estimate. Existing short-context memory evidence
does not establish the N512 bound.

The next staged probe requires a trusted complete source, real sealed mixed
data/profile/transition pins and an exclusive lease: first tiny mixed Metal
parity, then one full-model N256 K0/actor1/skill0/actor2 cycle with one final
checkpoint and independent resumed comparison, then N512 if the measured floor
allows. No GPU/full-model mixed run, trusted donor acceptance, learned actor
autonomy or language-quality preservation is claimed yet.

The tiny synthetic native Metal stage has now passed on
`634d0879d646147b885a64a85b10a98e31632491`: one test in 10.03 seconds, whole
guarded process 10.676 seconds, minimum 62% free memory, peak sampled group RSS
972,416 KiB below 1 GiB, no stop/cap. Whole/dense/split GPU runs equal independent
CPU replay for every numeric array, source bytes remain unchanged, and each K0
visit preserves all eight latent files exactly. This does not supply actor or
producer authentication for those synthetic fixtures. Telemetry/source pins,
full source/result inventories, logical/mapping/profile/transition pins and
complete fixtures are retained under ignored `build/mixed_gpu_telemetry.json`,
`build/mixed_gpu_evidence.json`, `build/mixed_gpu.log`, `build/mixed_gpu_case`.
