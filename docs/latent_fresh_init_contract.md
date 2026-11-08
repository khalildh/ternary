# Fresh latent initializer contract: request for external agreement

The standalone initializer requires an explicit experimental command/opt-in;
no old initializer, model-serving or donor admission profile is broadened.
The accepted profile
matches the actual v6 structural donor's metadata: zero-based layer6, kmax2,
seed0. The donor is inspected for compatibility only; none of its trained
parameters, U state, origin or history is imported. The actual donor meta starts
`[2,6,2,1,768,1,2,17809,1,1]`, not kmax4.

The native initializer will read only a complete source's small local cfg,
clock metadata and the explicitly pinned mixed data declarations. It emits a
fresh delta directory, never copies/updates any base learned or optimizer file,
and never allocates a model context. External adaptation overlays the delta on
an independently verified parent, compares every carried base/optimizer byte,
and produces a new binding/package. No source with existing latent or phase
continuation metadata may be silently reset by this profile.

## Proposed exact request

Strict keys (version1/kind `native-fresh-latent-init-request`):

```json
{
  "version": 1,
  "kind": "native-fresh-latent-init-request",
  "training_profile": "integer-hybrid-joint-mixed-buckets-v1",
  "source_inventory_sha256": "<trusted full parent file inventory pin>",
  "source_cfg_sha256": "<raw BASE/cfg.npy SHA256>",
  "logical_schedule_sha256": "<raw logical3 SHA256>",
  "mapping_sha256": "<raw current mapping SHA256>",
  "data_profile_sha256": "<raw fixed data-profile SHA256>",
  "base_seed": 20261108,
  "latent_seed": 0,
  "layer": 6,
  "kmax": 2,
  "row_scale_q32": 16777216,
  "norm_gain_q16": 65536,
  "fraction_bits": 5,
  "lr": 8589935,
  "next_schedule_position": 0,
  "bucket_cursors": [0]
}
```

Cursor list has one explicit zero per logical bucket; all classes and global
updates start at0. The example learning rate is not inferred from a base's
counter or silently defaulted: it is an explicit future joint objective option.
Local cfg is required so the full parent inventory binds the exact consumed
model configuration; an external adapter must first materialize/pin a raw
checkpoint that had only an unsigned parent cfg fallback. The native source
inventory input is independently trusted by the package/job gate, not verified
by hashing the full model in this lightweight writer.

That pin also authenticates a separate canonical source-file table input: raw
canonical JSON `{relative_name:{size,sha256},...}` with no trailing LF, whose raw
SHA equals the full parent inventory pin. This is the existing external file
inventory domain. The writer verifies actual cfg and flat `.ct.npy`/`.tst.npy`
clock bytes against this table, without reading any base matrix/momentum/RMS
payload. Source completeness, signatures, full model bytes and actual dataset
arrays/decoder/producer receipts remain the external gate and mixed loader's
responsibility. The initializer checks logical registry/mapping/profile metadata
and raw pins; it deliberately imports no model/trainer just to emit zero arrays.

## Output state

Eight complete latent-trit-v2 files: zero int16[D,D] master with effective zero
trits; fixed int64[D] Q32 row scale1<<24 and Q16 gain1<<16; zero int8[D,D]
fraction5 U accumulator; zero U step/flips/RMS/normalizer/bias/EMA limbs with
seed0; train metadata `[2,0,0,0,0,0,1,1]`; canonical trained=false description.
Meta is `[2,6,2,0,D,1,0,0,1,1]`. This is trainable zero output, not a zero-scale
module or imported structural pilot. No runtime KV, actor h/z or private history
is serialized; fresh state allocation is required when the module is installed.

Mixed meta4 is `[4,0,0,0,lr,0,20261108,0,0,0]`; per-bucket cursors zero;
classes/profiles/order come from the pinned logical3; seed vector `[20261108,0]`.
Raw logical/mapping/profile and their pins are copied into the delta. Origin is
versioned fresh-zero provenance bound to this initialization receipt and parent,
never the old synthetic source. Base model E-U, SRM and gain domains retain all
their original bytes and independent counter offsets; new joint counters are
not substituted for those clocks.

New joint G0 also starts the explicitly versioned joint gradient-quantization
counter profile at its first phase counter,65. It does not rewind the preserved
base optimizer family's own random/update counter. This is a declared new joint
objective, not a claim that it reproduces the next ordinary-SFT backward step.
Zero-module identity concerns raw hidden/readout/loss with matched action masks;
installing a module can change available THINK masking/capability metadata, so
unqualified end-to-end free-generation identity is not claimed.

## Receipt proposal

`native_init.json` version1/kind `native-fresh-latent-init-receipt` records:
profile `fresh-zero-trit-v1`, raw request pin, trusted full parent inventory pin,
raw local cfg/logical/mapping/data-profile pins, D/V/layer count, fixed module
hyperparameters/seeds, zero new counters/history declaration and a small source
base-clock inventory. Each source clock record names a flat matrix/gain
`.ct.npy` or trit-U `.tst.npy` from the trusted complete source inventory, records its raw SHA and exact integer
values; it does not require these independent domains to share a count.

The output inventory is an ordered list of relative name/size/raw-SHA entries
for every emitted file except the receipt itself. Its domain is
`fresh-latent-delta-v1\n`, then one `relative_name:size:sha256\n` per file in ASCII
name order. All lines end in LF. Hash that text with SHA256. The external package
includes/pins the receipt itself in its final inventory, avoiding a self-hash
cycle. The receipt is evidence/lineage, not a signature or permission to trust
an arbitrary caller's source hash.

External byte/schema acknowledgement is recorded in
`docs/verification/native_contract_review_20261108.json`, raw SHA
`979f8b19b28a42b7917e02fc2f946f2fd1a647837316cbfcd54258ab8cd584c8`.
It independently verifies the tiny 23-file/9,324-byte delta and seven typed
latent arrays. It does not establish source-base rehash, compiled model proof,
ordinary archive admission or quality. Canonical-document helper/golden raw
hashes `d006aa9d8a65a3a954a7d866435691a2ab99c5d4e3967e666cc6a5b8345b33a4`
and `4454e3df1964eaaf8d926e3be49472f191ff455afb1ebc78d58282439f8a6be9`
are authority; an earlier shorthand commit label was imprecise.

```text
latent_fresh_init_cli fresh-latent-init-experimental BASE REQUEST LOGICAL MAPPING \
  PROFILE CANONICAL_SOURCE_TABLE OUT EXPECTED_FULL_SOURCE_INVENTORY_SHA \
  enable_fresh_init=1
```

This command never copies a complete model or old BOUND authority. An external
adapter must verify the full parent/data trust, overlay the delta with every
base byte unchanged and produce a new binding before admission.

Tiny CPU proof must precede enablement: exact base-forward identity at the
zero module, nonzero direct latent dW from a real phase loss, first real trit/U
update, exact serialized initial zeros, all source learned/optimizer bytes
untouched, no donor state, source-clock preservation and explicit refusal of
existing latent/phase state or mismatched pins. Work under the current256MiB
CPU-only budget; no full-model copies, full parent rehash or GPU job.

The first attempt imported full model/trainer code into the interpreter and was
stopped at the 224MiB child-memory cap before proof. The standalone writer was
then tested under that same bound: its initial complete metadata run peaked
82,448KiB, emitted only the delta, and left all source bytes unchanged. Separate
reference CPU model math using that emitted module established exact forward
identity, 1,024 nonzero direct dW entries, first U step1 with56 trit flips. These
reference numbers are not a compiled-model proof; that remains separately queued.

The complete bounded four-phase rerun passed on
`8c469b72c688700226980f62ddba61cf743d92ef`: all four phases exit0 in33.39s,
minimum free61%, peak process-group91,504KiB, no stop/cap. It includes native Tern
interpreter emission, complete output/source byte inventory verification,
reference first-gradient/update proof and seven refusal controls (seed,kmax,cfg,
cursor,existing output,existing history,changed clock pin). The standalone
typecheck also passes under the same memory budget. The initially slower refusal
batch reached its60s cap; cheap invalid declarations now reject before hashing
the source table, and fixture cleanup is protected on termination.

Tiny fixture receipt raw SHA:
`872039c0ed88f38523b2e8a3ccb1f62634436056e8b02b53a0aed2a5aeed7450`.
Output inventory SHA:
`322be0950598b8ac58a878c52e0279aee35dd27b4ad98e918e8c62bffd55e51c`.
Source inventory SHA:
`56853c64bd54da8fc61d82985a34802b900850bd7b49eb9f85500e3f103202cf`.
These synthetic fixture pins are not a real model package endorsement. Raw
request/table/delta/receipt, reference metrics and refusal results are retained
under ignored `build/fresh_init_cpu`; source pins and resource telemetry are in
`build/fresh_init_cpu_telemetry.json`.

The first compiled CPU run on `6bc3b01eeccf52bc885505de02fb45cbd3c5141d`
finished in5.84s, minimum free62%, peak process-group894,992KiB. Both binaries
compiled and executed: zero-module forward identity,1,024 nonzero direct dW,
first U step1 and63 trit flips. Its final independent comparison failed, so
native/reference gradient and update exactness are not yet established. The
reference loader selected the legacy flat parent cfg instead of the newer
local grouped cfg; the comparator now explicitly loads the local configuration
and checks all hidden rows/losses before gradients. Earlier56-flip reference
numbers above were obtained with that flat model and do not establish the
grouped model's gradient parity. Failed artifacts are preserved under
`build/fresh_init_native_case` and `build/fresh_init_native_telemetry.json`.

Compiled initializer SHA256
`c259d001aaca9fb9108858c14eeee06b55a3efb77f77885678be1f75ec47ed9f`
(940,416 bytes); compiled tiny model SHA256
`56bb9aeea56089817b8ede382b0787041b80fa2fa41d6f6614363c1c20c42867`
(3,408,560 bytes).

Corrected independent validation on `9ca4f506d7fdd5edcaa4a16b4418fe811f61f450`
passed against those preserved binaries' outputs: explicit local D32/L8/NG10,
every hidden row, both phase losses, all1,024 dW entries, updated int16 master,
U accumulator, all10 U metadata entries and all8 training metadata entries
match exactly. U step1 has63 trit flips,63 nonzero trits and RMS50,235,080.
The complete tiny source inventory and initial delta inventory remain unchanged.
The corrected reference-only process took0.3944s, peak85,280KiB, minimum
free61%, with no cap. No binary/model rerun was necessary. Corrected telemetry
and log are retained separately at `build/fresh_init_reference_corrected`;
`build/fresh_init_native_case/validation.json` records the successful comparison.
Validator source SHA256:
`f67283e8ee9916c8a3f380063900acfa762bd83fefe8b62dc05e37fb236946aa`.
This proves the compiled tiny CPU zero-module and first-update path, including
separate base/latent seed domains. It establishes no full-model, GPU resource,
ordinary archive admission, learned actor autonomy or quality result.
