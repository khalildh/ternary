# Stage1 actor integration: compatibility and evidence

The Stage1 actor worktree starts from consolidated main. It preserves the native
direct TFS protocols and the existing versioned100066-token actor corpus.
Registry functionality from PR285 must be reconciled explicitly; loading native
components is not full actor feature parity or learned policy evidence.

| Surface | Legacy PR285 | Existing native path | Stage1 status |
|---|---|---|---|
| Actor spawn/recv/wait/answer/cancel | host scheduler, private switched caches | compiled control/parser, GPU bank | retained; broader learned/failure/isolation proof pending |
| Discovery | stable ID, name, description, schema, returns, allowlist/order | compiled paged native descriptors | matching stable definitions/schema data added; full registry projection pending |
| Common call | JSON name-or-ID+arguments, or name/ARGS/JSON | previously explicit unsupported error | bounded compiled JSON frontend/adapters in progress; no host JSON fallback |
| Argument types | required/optional int,str,enum; no extras; bool is not int | native protocol-specific fields | strict compiled JSON/schema parser done; FS adapter native component proof passes |
| Native calls | separate from host registry | compiled native TFS calls | preserved; ABI2 preview/grant/commit prevents double accounting |
| Call budget | completed common attempts count even bad/unknown args | structured CALL counter only | exact native start/attempt ticket ledger proven with common FS; full actor loop pending |
| Literal data | runtime frames not executed | task/mail/runtime clock gating | native model-written field gating/canonical codecs under integration |
| reason_more | common action distribution; successful step has no token | native THINK unsupported | latent worker owns numeric update; actor owns compiled interception/accounting/refusal |
| External calls | host adapters | no complete generic live bridge | pinned mid-execution ABI and structural ingress done; correlation/wait/wake/provider proofs pending |
| Learned actors | no trained combined result | teacher execution proven on actual next6 | held-out model-chosen multi-step result still required |

Successful THINK consumes one model-work/quantum unit, with no token, context,
parser/tool history or new KV slot. Refused THINK preserves PR285 compatibility:
commit the token, return ERR, spend model-work, and do not increment successful
latent totals. Every actual token feed resets k and updates private committed
token/h metadata. LATENT_REENCODE must not advance actor or tool logical clocks.

Registry slot IDs and native component bindings are fixed in
`actor_registry_catalog_v1.json`; these declarations are not a public allowlist.
Only proof-bound entries may be advertised. The wider fixed-program `wire_vm`
backend has a distinct reserved wire.execute slot and must not be advertised
until its proof/adapter is ready. Legacy vm.execute remains separate.

No extra action vocabulary is required: existing ACT_CALL/ARGS/THINK and framing
tokens plus existing ordinary ByteLevel byte IDs suffice. Token pieces must be
read as raw bytes; individually decoding partial UTF8 tokens is incorrect.
The common string decoder handles JSON escapes, valid UTF8 and surrogate pairs
in compiled trit weights. It rejects unpaired surrogates rather than forwarding
non-scalar Unicode to a later backend. Integer/structural/schema parsing is a
separate component, not implied by that codec.

The final Stage1 FS profile uses canonical UTF8 bytes on both direct/common
paths, without NFC; legacy token-identity mode remains separate. Raw own END is
a delimiter and cannot simultaneously be field data. Literal marker text uses
ordinary byte-token spelling. Path bounds are byte bounds in that profile.
Repeated markers, own-END data, Unicode and direct/common path aliases require
explicit replay proof before interoperability is claimed.

Native component and full-model phase-capture proofs below ran under root GPU
leases with bounded heaps and at least25% free system memory. They demonstrate
mechanics and teacher-authorized execution; no learned coordination score is
claimed. Live RunContext state stays outside learned checkpoints.

Pending physical-call correlation now executes in an exported trit-weight graph:
26 focused CPU checks include out-of-order actors, forged correlation fields,
byte limits, cancellation, timeout, private epoch ACK and the complete native
binding under the GPU-kernel simulator. This is controller correctness evidence,
not live external transport, learned delegation, or a full-model GPU result.

The common JSON frontend now parses the complete object form in trit weights:
name-or-stable-ID lookup, either root-field order, required/optional integer,
string and enum arguments, no extra keys, duplicate rejection and exact decoded
UTF8 arena spans. The flat profile currently bounds integers to signed32, eight
argument records and4096 decoded bytes. These are explicit native profile bounds;
legacy Python arbitrary-size integers are not silently claimed equivalent.
The alternate NAME/ACT_ARGS framing and compiled native dispatch/result adapters
remain pending. An accepted parser binding is not an enabled capability;
exported parser metadata explicitly records native_adapter_enabled=false.

The native common-parser binding now has a private signed-byte storage arena
(the underlying eight bits preserve UTF8 exactly), device state feedback and
shared immutable/private mutable context construction. A seeded five-step CPU
kernel-simulator check covers surrogate completion, byte storage and final schema
acceptance; the complete byte transcript remains covered by exported-graph tests.
A complete CPU kernel-simulator transcript exceeded its60s bound; the complete
native Metal transcript subsequently passed as documented below.

`actor_calls.tern` supplies the separate logical-call ledger. Native openers and
complete common attempts spend one ticket; malformed/unknown/disabled common
attempts still spend budget. Opaque/forced sources never start calls. Common
adapters must reuse an exact live actor/epoch/capability/op/ticket witness and do
not charge again. Unknown opener operation hints can be resolved once without a
new ticket. Terminal/cancel events preserve the bounded audit records. This
ledger is connected to the commonFS component executor; connection to the
complete actor/session execution loop remains pending.

Native Metal frontend proof (2026-11-08): the full114-byte common JSON transcript
and complete4096-byte decoded arena match the independent sparse-trit evaluator
on every exported output wire. The six-step external ingress/ledger trace also
matches every exported output, including a forged ticket, valid completion,
cancellation of an unconsumed result and ACK cleanup. GPU time at process level
was0.819s+0.376s (1.202s total); peak child RSS42,844,160bytes, system free69%.
No language model or native tool adapter was loaded in this component proof.

Reproduce from this worktree (the run step requires the shared GPU lease):

```sh
PYTHONPATH=. uv run python scripts/research_actors/stage_frontend_proof.py
PYTHONPATH=. uv run python scripts/research_actors/run_frontend_proof.py
PYTHONPATH=. uv run python scripts/research_actors/verify_frontend_proof.py
```

The stage script only compiles and writes bounded fixtures. The run script checks
staged hashes, enforces25% free memory, caps the total child process groups at30s
and sets GC128MiB/pinned64MiB targets. Artifacts, source/binary hashes, kernel logs,
commands, timings and verification are under gitignored
`build/stage1/actor_native_proof`. This proof is independent of learned task
accuracy and does not replace the required combined full-model actor evaluation.

The compiled precommit latent controller now emits the agreed eight-cell numeric
control record. Authorization requires a live actor epoch, MODEL source, idle
actor parser, no native field owner/skill force, available work, configured
module/budgets and device numeric-valid/committed-position witnesses. Success
increments k, actor/run successful totals and distribution revision, with no token
commit. A refusal commits THINK and requests runtime ERR, consumes model work and
does not increment successful totals. Actual token commits reset k and advance
the distribution revision; LATENT_REENCODE does neither. Cancellation tombstones
actor epochs; a newer binding requests fresh private numeric state before use.
Provisional error names are110 unsupported_latent,111 latent_budget,
112 no_committed_token_or_stale_numeric_binding,113 actor_binding and114 work_budget.
The named runtime-frame formatter and complete numeric-runner wiring remain pending.

Actor control event18 LATENT_WORK now spends one model-work/quantum unit and can
rotate scheduling without changing token/context/cache positions. Existing
producer events retain their behavior. This event is specifically for an already
authorized successful same-position recurrence; it does not append a fake THINK
or token placeholder. Independent reference/controller checks cover exhaustion
and rotation with unchanged context/KV lengths.

The opt-in actor-token-literal-v1 framing profile is now composable using
`actor_system.build_literal_v2`; legacy parser/system entry points retain their
previous semantics. Actor/control/runtime/handle/count markers inside spawn and
answer bodies remain payload until END, then replay with opaque source roles.
Raw END and the first CALL ARGS separator remain framing delimiters; their literal
text uses ordinary base-byte token spelling. CALL JSON and numeric interception
are still separate frontend hooks, not silently enabled by this framing profile.

`python -m tfs.actor_phase_prefixes CORPUS PARSER_WIRE OUT` stages bounded exact-N/K
prefix buckets from preserved episode-certified actor documents. It verifies
source split/document hashes, replays idle MODEL parser boundaries, excludes
THINK inputs and rejects duplicate prefixes across splits. The initial eight
records cover train/valid nested delegation, ordinary delegation, cancellation
and discovery with SUBJECT actors0/1. It writes no training targets/readiness
arrays and explicitly marks authorization_captured=false. Only actual native
full-model Dec/Lat readiness and compiled controller capture may promote these
staged teacher-phase targets to a captured dataset. The existing ordinary actor
corpus stays separate and unmodified.

Source-faithful full-model phase capture (2026-11-08) completed eight records/
twelve compiled-authorized THINK steps on next6 D768/L12/V179334 using frozen
`build/stage1/unified/prepared/step_00224`. The optional numeric module remains a
separately labelled two-update structural fixture, not held-out approved. Decoder
options are pinned: trainedT0=1024, YaRN8192, query-levels4, integerRoPE1,
probability-bits15, capacity64 and per-token prefill. Capture and reference run in
separate processes: LT.create changes global gathered-context allocation policy,
so it must not be interleaved with later decoder context creation.

The native pass took4.677s and the separate read-only LT reference4.382s
(9.068s total); peak child RSS4,781,047,808bytes (~4.45GiB reference process),
system free68%/61% before the two processes. No backward/update ran. Every h0..hK
matches the source-faithful training forward exactly for all eight records.
Independent sparse-trit replay also matches every authorization/scheduler-work
output. All156 OTHER numeric/KV before/after files per record (1,248 files total)
compare exactly. The final work event rotates to the other actor BEFORE numeric
re-encoding; the original SUBJECT snapshot remains bound and no token/KV slot is
appended. There are239 committed prefix positions and no accepted THINK inputs.

Ready exact-N/K arrays are under `build/stage1/actor_phase_capture_v2_split`:
tokens int64[S,N], targets int64[S,K+1,N], prior ledger int32[S,N,768], initial_z
int32[S,768]. Only last-row targets are supervised: authorized THINK phases then
the original teacher actor action. No padding tokens/fake extra phases are used.
Per-bucket `phase_metadata.jsonl` and `phase_manifest.json` pin source profile,
readiness/controller traces, reference h and full OTHER-buffer hashes. Aggregate
`phase_dataset.json` canonical SHA:
`bb270c0324e87f894e66b2986edf7876723468d2d6aca596aa4b1e5bf67f76a5`.

This is execution/curriculum evidence. Greedy chose THINK on0/8 initial decisions
and matched the final teacher next-action target on0/8; complete task accuracy was
not measured. No skill engine was loaded in the phase capture. Prior skill IDs
were restored committed model inputs. Learned actor coordination and benefit
from reasoning remain unproved.

The earlier0840… dataset is preserved and superseded for source-faithful training:
its Dec.new constructor selected default query0/plainRoPE despite HM globals,
and the independent trainer h guard rejected it before any update. The first
corrected same-process attempt passed record0 then crashed after mixing trainer
and decoder global allocation profiles. Its failure artifacts are also retained.
Neither failed artifact is silently rewritten or used for training.

Reproduce after staging certified prefixes and obtaining the GPU lease:

```sh
uv run python -m tfs.actor_phase_capture stage PREFIX_DIR BASE_STEP LATENT_STEP
PYTHONPATH=. uv run python scripts/research_actors/run_phase_capture.py PREFIX_DIR
uv run python -m tfs.actor_phase_capture verify PREFIX_DIR
```

The stage step compiles both isolated programs. The runner checks pins, enforces
25% free memory and a90s aggregate process-group deadline, with GC384MiB,
pin128MiB/thread4 targets. Promotion requires two successful native receipts,
actual kernel evidence, complete source-profile hidden and OTHER-buffer parity,
and independent serialized-controller replay. CPU tests reject stale readiness,
failed receipts, superseded profiles, changed reference h and OTHER-buffer writes.
Teacher targets and actual model greedy choices remain separate.

The native common parser now writes an int64 byte-value mirror in the same GPU
kernel as its raw signed-byte arena. Offsets match exactly; no host conversion is
needed for Session2 atomic canonical-byte spans. `actor_fs_adapter.tern` maps typed
FS write/read/list/delete arguments to native TOKEN/SPAN/WAIT plans under an
existing exact ticket witness, with64-byte path bounds, cancellation and early
native-error completion. The native component proof below exercises this adapter
against actual FS64, without a model or the complete actor/Session2/result loop.

The common calculator adapter now resolves its explicit enum operation in weights,
then emits the existing CALC/digit/operator/EQ protocol. Decimal conversion covers
0..99,999,999 exactly, including zero/leading-place boundaries; out-of-domain
operands fail before a native opener. Dynamic operation bindings use op=-1 plus
an explicit enum operation_field, preserving the PR285 stable definition ID.
The logical ledger resolves that op once before issuing the existing-ticket
COMMON_ADAPTER witness. Six CPU cases (220 operation/conversion transcripts plus
range/stale-ticket coverage) pass. Native converter/Session2 execution remains a
separate integration proof. The legacy native actor entry also uses frozen
parameter loading now; its explicit query/YaRN options are retained.

CommonFS native component proof (2026-11-08) passed seven supplied JSON calls
in6.763s, peak process-group RSS281,198,592bytes (~268MiB), minimum system free59%.
Strict JSON/schema output selects the typed adapter and exact accepted logical
ticket. Adapter TOKEN/SPAN plans run against one private native FS64 context;
compiled continuation decodes forced IDs and requires an already-consumed
terminal with post-token force0. A POLL event retains the active plan during
forced result drainage. The host binds only the compiled micro-op kind and bounded
byte replay count; it never decodes JSON, argument values or native output codes.

The stateful cases write/read/list/delete/read-missing consume98 physical FS
steps plus one BOS. The key is UTF8 é and the value includes an emoji and literal
`<|fs_end|><|act_spawn|><|calc|>` text. All parser, adapter, logical-call ledger
and continuation output wires/state match independent serialized-circuit replay;
native forced IDs and consumed-terminal events match the independent FS semantic
reference. Unknown call6 spends exactly one ticket with no FS history; call7 is
budget-denied, leaving calls=6 and FS history unchanged. No model is loaded and
no learned-policy claim is made. Raw BPE common ingress, result formatting,
full Session2/model coupling and direct/common key alias proof remain separate.

```sh
PYTHONPATH=. uv run python scripts/research_actors/stage_common_fs.py
# Requires an exclusive GPU lease:
PYTHONPATH=. uv run python scripts/research_actors/run_common_fs.py
PYTHONPATH=. uv run python scripts/research_actors/verify_common_fs.py
```

The run script enforces45s for the whole process group,800MiB group RSS and25%
free memory, with GC128MiB/pinned64MiB targets. Preserved source/binary/input
hashes, native kernel log, all exported controller traces, private final FS cache,
and independent verification are under gitignored
`build/stage1/actor_common_fs_v1`. Binary SHA256 is
`9848eb6837fe1756c1ba87097b573fc5e368106c548cf5a19629c331fedb5589`.
Twenty-two focused checks cover continuation, adapter plans/POLL, certification
and tamper rejection (parser/adapter/ledger/native-force changes), passing10.14s.

Token-native common ingress is implemented separately in
`actor_common_tokens.tern`. Immutable ByteLevel token-piece offsets and raw bytes
are gathered on device. A compiled selector validates vocabulary/table/span/raw
byte bounds and outer framing before emitting a bounded replay length; invalid
enabled pieces inject an invalid byte into the sticky strict parser. Disabled
pieces neither append bytes nor change the raw-byte budget. It never decodes an
individual partial UTF8 token as a Unicode string. Two focused CPU checks pass
(500 random descriptor cases plus a native-binding kernel-simulator transcript
with a four-byte emoji split over three pieces and interleaved disabled pieces).
The token-native FS component proof below now passes; model coupling remains separate.

Token-native CommonFS Metal repeat passed in6.534s with real preparedV179334
ByteLevel token IDs, device piece gathering and strict parser admission. Peak
process-group RSS370,688,000bytes (~353.5MiB), minimum system free61%. All seven
cases and98FSsteps+1BOS certify against the same independent graph/FS references.
The ordinary UTF8 and added special-token pieces reconstruct the exact raw JSON.
Every downstream adapter/ledger/continuation trace hash is identical to the
previous Unicode-escaped byte-input proof. Preserved evidence lives separately
at`build/stage1/actor_common_fs_tokens_v1`; raw v1 was not overwritten. Binary
SHA256`e01edc2e76f334142046c61ef7b475aa84f02ca87e10ace218a60ae04f0455b9`.
Reproduce CPU staging with`stage_common_fs_tokens.py FRESH_OUT`, then the shared
`run_common_fs.py FRESH_OUT` under a lease and`verify_common_fs.py FRESH_OUT`.
Neither proof loads a language model or measures policy learning.

The opt-in`actor_system.build_stage1` emits a new, currently unadvertised control
ABI3 while leaving v1/v2 constructors unchanged. It accepts event5 followed by
`current_actor_enable, exact_calls_before, common_bound, latent_refusal_code`.
The exact logical ledger owns the call count; the core count is its bounded
mirror. Owned native fields still account raw MODEL work/context while suppressing
actor/common interception. A bound completed CALL suspends SUBJECT in TOOLWAIT;
extra outputs retain SUBJECT, common start/body/completion and both field spans
across scheduler rotation. NAME/ARGS spans are available, but the alternate common
parser adapter is not implemented.20focused CPU checks pass10.61s, including
v1/v2 behavior, native-field gating, bounded inputs and common suspension.

Successful THINK is intercepted before this token graph and has no THINK feed or
new KV slot. A refused idle THINK retains PR285 compatibility: the graph emits
an actual raw-token write/work charge and the compiled110–114 error reason. The
intended full executor must feed that refused token to its original SUBJECT and
then replay an opaque error frame; no successful numerical recurrence/count is
claimed. Work/context exhaustion blocks the write. Repeated refusals spend model
work/context rather than retrying indefinitely at one position. This remains
controller-descriptor evidence, not a completed executor/decoder proof.

`actor_calc_result.tern` projects protected native calculator digits/minus into
ordinary byte tokens for the PR285 decimal-string result, or native ERR into
`not_exact`, and emits ACT_RET/ACT_ERR+END metadata. It requires the exact live
actor/epoch/ticket, role1 and an already-consumed matching terminal with force0.
Literal/stale result sources cannot write or publish; cancellation retires the
collector. Nine CPU checks pass1.53s including negative/zero/16digit product and
non-exact/zero division. The projector is not yet bound to actual native execution
or the model's common reply stream.

Stage1 artifact export is now explicit in`tfs.actor_stage1.export_control`. It
compiles the opt-in ABI3 controller, bootstrap and named-reply graphs with pinned
immutable table/error data; metadata says advertised=false/runtime_bound=false.
The inherited actor token IDs are unchanged. Event8's fifth field is a compiled
application error code (0=success), allowing the exact TOOLWAIT subject to wake
with a named error; raw transport status is never implicitly substituted.

Common result bodies live in a separate protected per-actor bank. Source pointers
are biased above the actor-context arena and validated against the selected
actor's result slice. Reply descriptors use space4 for this bank; space3 remains
prompt data. Context/reply capacity is checked before copying, so no temporary
result write aliases or corrupts the context it will enter. Cross-actor pointers
and overflow fail before any copy. Immutable named error spans replace binary
count-bit errors only in the opt-in Stage1 profile; legacy v2 is unchanged.
Twenty focused CPU checks pass13.73s across Stage1 control, protected reply
ownership, immutable artifact pins, named/fallback errors and the generic GPU
copy kernel simulator, plus retained legacy reply behavior. Common ingress
contexts can share immutable token-piece tables while keeping private parser,
byte budgets, staging tensors and graph histories. These are source/component
checks, not yet a full actor/Session2/numeric executor proof or a Stage1 curriculum
seal. New named-error data must carry ABI3 provenance; old corpus error labels
are not silently replaced.

The experimental`actor_stage1_native.tern` executor now connects the new control
core to private real decoder, Session2 and numeric contexts. A compiled pre-token
gate owns native/parser permissions and committed-cache readiness. Numeric
authorization consumes actual device valid/position tensors. Successful THINK
uses a saved SUBJECT through event18/scheduling rotation and numerical re-encode;
the ordinary token-write API rejects that path. Actual committed feeds alone
update token/KV/latent capture. One-shot compiled retirement descriptors cancel
live logical tickets and retire authorization on actor or run termination.
Common registry adapters and external providers remain explicitly unbound in
this constructor; CALL is unsupported, so this is not full PR285 parity.

Sampling uses a separate compiled actor permission artifact. It enables only
implemented idle actions, requires a bound common adapter for CALL, preserves
native field/forced-return grammar and provider restrictions, and restricts
CANCEL to actual child handles. Actor field literal permissions remain governed
by parser/source state. Runtime actor capacity is independent of the immutable
prepared handle/count namespace, so bounded experiments do not shift token IDs.
The frozen local-only profile/data are untouched. Supplied actions may bypass
generation masks for conformance; trace columns record effective denial and
forced source explicitly. Thirty-two focused CPU checks pass20.11s, including
legacy v1/v2 behavior, physical namespace stability, mask/provider isolation,
retirement, final-answer cache ACK and protected replies. The complete new entry
point typechecks; the initial full-model attempt and memory revision are recorded
below.

CPU-only`stage_native_actor.py FRESH_OUT` seals a40-action supplied coordination
fixture on the actual next6 source, with eight context slots and two positively
exercised actors. It covers spawn/task quotation, wait/mail wake, actual sampled
calculator continuations, nonzero parked/resumed latent history, scheduler
rotation, four same-position successful steps and one committed refusal. This
is controller conformance, never learned coordination. The native entry records
all control/gate/authority/mask graph input/output wires and asserts exact OTHER
numeric/KV/skill buffers around THINK; it also saves raw phase captures for later
independent full-prefix parity. None of these new assertions is reported passed
until the exclusive GPU run and offline certification complete.

```sh
PYTHONPATH=. uv run python scripts/research_actors/stage_native_actor.py FRESH_OUT
# Only after the exclusive full-model GPU lease is granted:
PYTHONPATH=. uv run python scripts/research_actors/run_native_actor.py FRESH_OUT
PYTHONPATH=. uv run python scripts/research_actors/verify_native_actor.py FRESH_OUT
```

The runner caps its process group at90s/6GiB and requires25% free system memory.
The staged source checkpoint, numeric fixture, decoder profile, source commit,
binary/input/artifact hashes and exact supplied-vs-sampled scope are pinned.
Raw phase captures are not automatically promoted as training data and still
require independent read-only LT.forward parity.

The first full-model attempt, preserved at `build/stage1/native_actor_v5`, was
stopped by the system memory floor after 5.978 seconds (exit -9, minimum free
memory 25%, peak process-group RSS 2,255,486,976 bytes). It produced no completed
trace or certification. Process RSS does not include all Metal/system pressure;
this attempt establishes no executor correctness or learned-policy result.

The revised experimental runtime keeps eight actor IDs and private decoder/
numeric contexts, but creates private Session2 histories only when an actor
starts. Compiled allocation/status descriptors authorize creation; compiled
retirement descriptors release that actor's history, and IDs are not reused.
Immutable artifacts remain shared. Isolation checks take one copied BEFORE
snapshot and compare AFTER buffer views, avoiding a second full history copy.
An unstarted sibling has an explicit absent-context witness; a live sibling must
still exercise the complete private-history comparison.

`preflight_native_actor.py` inspects NumPy mmap headers without loading a model
or allocating GPU buffers. The frozen local-native-v3 bundle has 23 components:
their caches alone require 298,053,280 bytes per context, including FS64
110,029,216 and SHA 7,820,000 bytes. One/two/eight live contexts require
298,053,280 / 596,106,560 / 2,384,426,240 cache bytes. Component scratch/output/
clock/page tensors raise those lower bounds to 299,811,056 / 599,622,112 /
2,398,488,448 bytes. The 1,896,873,816 bytes of immutable component tensors are
shared. Decoder/KV/numeric state, auxiliary graphs, codecs, binding tensors,
snapshots, audit tapes and allocator/Metal overhead are additional. These are
allocation lower bounds, not a prediction of peak RSS or system memory usage;
the measured free-memory guard remains authoritative. A new full-model attempt
requires a fresh staged directory and an exclusive GPU lease.

The v6 harness pins GC_MAX_MB=256, GC_GROWTH=2 and four Tern/BLAS/OpenMP threads,
matching the measured one-actor package harness; it removes inherited GPU pin
overrides and uses the runtime default. The 90-second/6-GiB/free-memory bounds
remain unchanged and are recorded in the staging manifest before launch.

The fresh `build/stage1/native_actor_v6` attempt completed on actual next6
D768/L12/V179334 in 7.719 seconds: exit 0, minimum free memory 34%, peak group RSS
2,639,429,632 bytes. Forty supplied-control actions caused84 actual committed
model positions (root 55, child 29). The compiled controller scheduled spawn,
quoted task replay, wait/mail wake and answer; the supplied native12+34 call
produced GPU-sampled forced 4,6,DONE and one correctly closed calculator ticket.
Only calculator execution is positively exercised among the 23 loaded skill
components. This is not learned coordination, a full actor capability test or
a learned skill-selection result.

Independent offline replay matched all 82 controller, 80 gate, 167 authority and 43
mask transitions (42,795 output cells), plus the sealed expected trace, arena,
call ledger and positions. All effective sampling denials were 0; common CALL
and providers stayed unbound. Four authorized THINK actions kept their source
positions 9/15/25/35 unchanged, including an actual scheduler rotation before
numeric re-encoding and two later phases with nonzero private initial_z/ledger.
The fifth THINK was refused with error 111 and physically committed at 35→36,
then received an opaque error frame without increasing the successful total 4.
There were 1,303 exact OTHER-buffer comparisons across numeric state/ledger,
all 12-layer KV/packing/scales and live Session2 histories/frontends/UTF8/clocks.
An unstarted or retired sibling correctly had no private skill context.

The native result is sealed by staging SHA
`e6967304d319d040275938753666e1c01426d53087cec2c2bfd3e3e3ae985c10`
and verified receipt SHA
`b1ac61e36d1a328c3fc07ca81cbecfb6c41255c9bf5a891c49da38cb1c5b2474`.
Separate-process full-prefix LT parity subsequently passed for all four actual
N9/15/25/35, K1 captures, including the two resumed actors with nonzero histories.
All h0/h1 and z0/z1 pairs match bit for bit. The reference completed in 4.023
seconds, with minimum free memory 37% and peak group RSS 3,960,684,544 bytes.
Its verified receipt SHA is
`387264879ee8e31a9d2d41c915df0ace8e93285e64f8f4f2136293c33ca5239e`.
This closes numerical parity for the executed scenario. It grants no training
authorization and does not measure learned action selection or quality benefit.
The read-only harness stages exact copied inputs and authority witnesses, masks
final targets with -1 and performs no backward/update:

```sh
PYTHONPATH=. uv run python scripts/research_actors/stage_native_actor_reference.py
# Only after a separate exclusive GPU lease:
PYTHONPATH=. uv run python scripts/research_actors/run_native_actor_reference.py
```

The existing eight-record first-THINK curriculum stays unchanged. These four
executor captures are separate, parity-only artifacts. Common CALL/providers,
complete discovery/common-result projection and full PR285 capability parity
are still unbound or unproven in the combined executor. Explicit CANCEL and
additional failure/budget cases also need combined execution coverage. The
frozen local-native-v3 tool allowlist remains intact; Find and providers are
unavailable. A follow-up must bind common FS/calc through the existing Session2
TOKEN/SPAN/WAIT APIs before enabling CALL in an actor sampling profile.

```sh
PYTHONPATH=. uv run python scripts/research_actors/preflight_native_actor.py
```
