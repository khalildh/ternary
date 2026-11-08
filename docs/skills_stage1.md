# Stage1 skill bundle: pinned interfaces, coverage and data

Status at provisional base `d7bf5b3`: schema/catalogue work only. This document is
an inventory and implementation contract, not certification of a unified agent.
The completed 2,097,152-token PR289 run, its final checkpoint and validation-selected
checkpoint 224 remain immutable controls. Dictionary policy weights have a different
token-ID/group layout and must not be blended into them. Final unified vocabulary,
including dictionary/wider-VM additions, will be pinned separately.

## Current evidence matrix

"Full-model positive" below means a supplied-call native Metal continuation on
D768/L12, unless stated otherwise. It does not imply model-chosen invocation or
coverage of every operation. Historical evidence does not automatically populate a
new profile's claims; exact checkpoint, vocabulary and artifacts must match.

| Public skill | Implemented components | Full-model positive evidence | Policy evidence | Live I/O / remaining positive scope |
|---|---|---|---|---|
| Filesystem | fs | in-context write ACK/read; literal READ copy | no FS supervision in completed PR289 run | physical provider not joined; list/delete, quota, literal-field isolation and post-copy quiescence need coverage |
| Calculator | calc | exact multiply and other supplied arithmetic | completed PR289 call/argument training; evaluated separately | deterministic; all ops/domain boundaries must be separately covered |
| List operations | sort | ascending list with duplicate values | PR289 rev/count/min/max families exposed; sort opcode not positively supervised in that run | desc/uniq/kth and argument/failure cases need explicit coverage |
| Spelling | spell | reverse "ternary" | no spelling supervision in PR289 run | spell/len/count/at and multi-token arguments need coverage |
| Big integers | big | long integer arithmetic | no big-integer supervision in PR289 run | all ops, divisor bound/remainder and long operands need coverage |
| Token VM | vm | factorial 6 -> 720, 65 forced tokens | no VM supervision in PR289 run | sum/fib/gcd, all 11 instructions, branches, custom programs and errors need coverage |
| Wider wire VM | root-owned adapter | not yet a unified native token capability | none claimed | shared explicit-wire GPU runner exists; root chooses program/input interface |
| SHA-256 | sha | abc, 850 forced tokens, exact hashlib digest | no SHA supervision in PR289 run | block boundaries/long messages; declared 1000-byte bound exceeds old 1024-position bundle in general |
| JSON region | json (mask only) | no sealed full-model positive case yet | no native grammar-call supervision in PR289 run | BEGIN must count as a call even without forced output; semantic extraction/abort cases needed |
| Echo | echo | offline composite oracle positives; full-model suite not sealed | no echo supervision in PR289 run | copy current correct span; missing/held/quoted spans and quiescence |
| Browsing | dns/fetch/fetch2/fetch3/fetch3_mask | standalone native HTTP recorded-tape all-wire fixture; combined bundle had empty allowlist | no positive browser policy training claimed | join compiled providers and real transport; model arguments, redirects, paging, links and failures |
| Standalone DNS | dns with distinct intent/profile | not a separate native public call yet | none claimed | explicit resolve counts separately; internal web DNS keeps web ticket; prevent unwanted HTTP continuation |
| Find | find/find_mask | failure/NONE fixtures; no sealed positive full-model page search | none claimed | positive current-page hits, labels/passages, query argument and navigation masks |
| Self-call | ask/ask_copy/ask_mask | old bundle providers default to failure | native actors are a separate protocol/source | compiled model/TTL provider must supply positive child results; no host scheduling/conversion |
| Messaging | msg/msg_copy/msg_mask | old bundle allow/provider defaults deny/fail | native actors are a separate protocol/source | positive ask/get/list/put, peer capabilities, timeouts and transport |
| Dictionary | dictionary on separate checkpoint; PR298 authored 150-key/100-body package pending | full native dictionary path; compiled 50-key table | separate completed pilot: 9/20 held-out exact calls, 6/6 controls; argument selection remains partial | rebind into unified vocabulary; key/definition and multi-token-key controls |
| Native actors | actor-owned controller/registry | supplied root/child/grandchild chain and calc 46 on actual model | separate versioned curriculum; not PR289 delegated-event SFT | model-chosen coordination, complete registry and new intent/result binding |

Root's historical full-model probe is
`build/skills_native_next6/skill_readiness/report.json`: 9 supplied-call continuations
were token-exact, including 850 SHA forced tokens. Its three natural baseline
requests made no tool calls within 48 generated tokens. The report explicitly
shows calculator activation inside a MODEL-written FS_WRITE literal field; the
literal READ test did not establish post-DONE quiescence. This evidence predates
new Stage1 training and must stay labeled as its original checkpoint/profile.

The matrix separates internal execution components from public capabilities.
Copy/mask companions and DNS/HTTP pipeline stages do not consume separate logical
call budgets. Unsupported providers remain visible; loading their graphs is not
a substitute for their positive path.

## Skill control ABI2

Authoritative offline schema: `tfs/skill_abi.py`; production constants:
`examples/skill_abi.tern`. These files do not themselves implement a parser,
controller, budget grant or capability. Capability/operation IDs and component
order come from the sealed registry/bundle.

Preview reads the **current** token and **pre-state**, and emits `request[Ncap]`
and `op_hint[Ncap]`. A compiled actor front-end selects at most one canonical
request and supplies `grant[Ncap]` plus `ticket[Ncap]`. The ticket is a run-global
monotonic bounded ID. Denied openers must not enter tool history or dispatch.
Commit emits the 12 int64 cells:

| Index | Field | Meaning |
|---|---|---|
| 0 |accepted_cap|new accepted native initiation, or -1|
| 1 |accepted_op|operation hint, or -1 if undetermined/absent|
| 2 |accepted_ticket|granted ticket, or -1|
| 3 |terminal_cap|finished invocation owner, or -1|
| 4 |terminal_status|NONE=0, OK=1, ERROR=2, CANCEL=3|
| 5 |error_code|positive on ERROR; otherwise 0|
| 6 |next_field_owner|owner of the next token's native field, or -1|
| 7 |next_field_mode|CONTROL=0, ARGS=1, LITERAL=2, RETURN=3, REGION=4|
| 8 |next_field_ticket|existing accepted ticket, or -1|
| 9 |force_cap|canonical capability producing the next forced token, or -1|
| 10 |force_component|internal component producing it, or -1|
| 11 |next_actor_enable|native interception permission for the next token|

Legacy `[force,token,deny[V],source_routes[Ncomponent]]` offsets remain unchanged.
`next_model_routes[Ncomponent]` is a separate tensor. The source-role enum is
MODEL=0, SKILL_FORCED=1, ACTOR_TASK=2, ACTOR_MAIL=3, ACTOR_RUNTIME=4,
COMMON_ADAPTER=5, LATENT_REENCODE=6, CAPABILITY_RESULT=7. Origin is independent of
field mode. Common adapters carry an existing cap/op/ticket; generated internal
openers are not charged again. Returns are projected by compiled graphs, not host
semantic conversion. JSON/mask-only region starts count; independent DNS counts;
internal DNS/HTTP phases, retries, rounds, copy/mask companions and trace records
do not count as new calls. Invalid/unknown/schema common calls retain their
separately declared attempted-call accounting at completed CALL framing.

A native literal field preserves original model/storage token IDs. The owning
protocol still consumes its contents; unrelated tools and actor interception are
gated. Control-feature ReGLUs must suppress owned WRITE/etc markers too, while
retaining the declared END terminator. Common JSON string adapters instead
preserve decoded text bytes, which need not have the same token segmentation.
Both invariants need separate tests. No force-rising surrogate is accepted as a
call-start signal.

External transport uses the actor owner's separately pinned intent/result ABI:
byte spans, bounded nonce limbs, protocol/version/codec IDs and opaque I/O handles.
The bridge signs/transports/copies; compiled logic chooses providers, converts
semantic results, validates request/ticket/epoch/nonce, waits and wakes. Use the
shared `tfs.tools.weight_source` resolver once consolidated; do not duplicate its
version/cycle/schema checks in new loaders.

## Bundle and promotion pins

`tfs/skill_manifest.py` records requested operations, missing components and
separate evidence counts for implementation, loading, positive/failure execution,
policy training, model-chosen success, live I/O, quotation and call accounting.
Export presence never becomes a support claim. A changed profile relegates old
results to historical evidence. Model-chosen claims require separate invocation,
argument and final-result outcomes; recorded bytes cannot claim live I/O.

Before training, seal checkpoint/group/padding/tokenizer identity; circuit and
capability artifact hashes; registry and all interface versions; actual per-skill
context/virtual-page/byte limits; capability-provider profiles; every data source;
independent evaluation suites and fixed language generations. Context capacity is
a memory budget, not merely a compiler theoretical bound. Plan per-skill capacities
and bounded actor arenas, rather than multiplying the maximum of every skill by
all actors. The 25% free-memory floor and root's single-GPU queue apply.

The predeclared promotion guard is both
`language_CE <= starting_candidate_CE +0.03` and
`language_CE <= original_prepared_CE +0.08`, measured on the **same sealed suite**
with per-source breakdown and fixed generations. Append-only vocabulary growth
requires remeasurement of the structural baselines before learning; preserve old
published values separately. The completed final run's 3.4817 versus 3.1435 baseline
fails this guard; that does not erase its completed status or selected 224 control.
An initial 55% unchanged language / 35% skills / 10% versioned actors mix is the
starting proposal. Only sealed validation may tune it or choose checkpoints.

## Unified data/evaluation boundary

Every advertised opcode must receive primitive grounding in TRAIN through families
that do not duplicate the held-out DAG families. Keep unseen-opcode evaluation a
separate stratum. A semantic family ledger spans all auxiliary sources, rather
than allowing generic calculator chains to reintroduce held-out graphs. Dictionary
keys, definitions, argument ranges, natural prompt wording, failures, literal
control payloads and transport fixtures each need pinned independent splits.

Complete traces retain provenance; chosen calls/arguments and model answers have
mask 1, forced bytes/tokens and prompts mask 0. Balance by supervised targets as
well as total tokens so long SHA/VM traces do not dominate merely by length.
Positive recorded providers and positive live providers are different evidence.
Python is offline tokenizer/reference/process glue only. Production control,
projection, routing and execution remain compiled integer Tern.

PR298's authored encyclopedia package adds 150 keys/100 canonical bodies and aliases.
Its V177876 dictionary-only artifacts collide with the combined skill IDs and
will be append/re-exported by root. Authored-body retrieval, alias resolution,
missing keys and malformed/error paths require separate cases. Entity/body IDs
group all aliases in the entity holdout; an optional known-entity/novel-alias test
is separately labeled. No incompatible model or artifact is reused unchanged.

`tfs/skill_data_contract.py` is an offline bounded annotation ledger. It rejects
held-out DAG families from auxiliary sources, held-out body IDs carried through
file/actor compositions, duplicate documents, profile/tokenizer drift, structured
event witnesses passed off as token SFT, and synthetic tasks labeled as language.
It validates supplied provenance; independent execution verification remains
upstream and cannot be replaced by an annotation.

The first ABI2 semantic producer is `examples/wire/skill_fs_control.tern`.
Its initial state is `[op=-1,mode=CONTROL,ticket=-1]`. Inputs are state3,
raw token, source role, grant, offered ticket, the filesystem's own post-token
force bit/component, and its **previous** `d_copy` output. The latter tags the
current forced token as copied payload independently of that token's ID. It must
come from the compiled filesystem graph, never a decoded token heuristic.

Outputs0..1 are grant-independent request/operation preview. After supplying a
grant, outputs2..4 give current history consumption, control-feature permission,
and actor interception. Outputs5..7 give next state and8..19 the event12 record.
The outputs for next state/event are committed only after actual component
execution supplies the post-token force bit. Requests charge FS operations in
order write0/read1/list2/delete3, with capability ID supplied by the registry.
The graph currently handles native MODEL starts and SKILL_FORCED continuations;
COMMON_ADAPTER needs its accepted-ticket binding before it can enter this path.

An accepted write opens ARGS and its TEXT delimiter opens LITERAL. In LITERAL,
the filesystem's END alone retains control meaning; every other marker keeps its
raw token code while losing all filesystem control features. Unrelated components
must not clock this field. A copied response token (`d_copy=1`) likewise keeps its
code and loses control features, including copied filesystem markers. Actual END
responses and final response markers retain control. Denied starts and idle
reserved filesystem tokens have no filesystem history entry. Opaque actor roles
freeze the frontend and the filesystem.

`export_net(...,control_features=filesystem_controls(net),extra_outputs=['d_copy'])`
serializes the permission as a new explicit binary input after the optional token
input. Feature permission is applied with trit ReGLUs before any original head or
coefficient-lowering operation. Raw code columns cannot be selected for gating.
The artifact sidecar pins permission input and extra-output offsets. This opt-in
interface changes the component output width: it requires an ABI2 session and
cannot be substituted into a legacy composition without re-exporting its maps.
At this milestone, sparse-graph/serialization checks pass; the legacy Session
still runs ABI1 and these new graphs are not yet connected to full-model decoding.

The device wrapper `examples/skill_fs_frontend.tern` now queues preview, granted
permissions, actual-result commit and state feedback into its caller's batch.
Output20 is the **current** exclusive capability owner or-1; original0..19 offsets
remain fixed. It must gate other component histories while paths and text are
being supplied. The wrapper retains `d_copy` and pending force ownership across
opaque actor tokens; opaque replay cannot clear an incomplete result's quotation
or budget ticket. The interpreter GPU-kernel simulator checks these mechanical
copies against an independent transition specification; native Metal/full-model
execution and unified Session routing remain pending.

The local-protocol boundary compiler `tfs/skill_control.py` additionally emits
ABI2 frontends for calc, sort, spell, big, the legacy VM, SHA, JSON, find and
dictionary. Each declaration binds existing token IDs and the registry operation
order; unsupported provider protocols are rejected rather than treating a force
pause as completion. Calculator/big operations resolve after the opener without
another charge. VM trace instructions, SHA rounds and forced result tokens never
create requests. JSON BEGIN creates a REGION call even though it never forces;
END closes that scope. Grammar validity remains enforced by the actual mask and
independent tool validator, not asserted by the boundary alone. The focused
boundary suite currently constructs eight local layouts (find's compact-page
layout remains for integration coverage). Full semantic/tool and GPU policy
coverage still comes from the evidence matrix, not these tests.

The native token-identity filesystem contract has no escape for the **raw END
ID**: it is always a delimiter, even inside text. Marker strings such as
`<|fs_end|>` can instead be data when represented using ordinary base-token bytes.
A common JSON adapter cannot promise direct/native key aliases merely by emitting
byte IDs: the legacy filesystem compares token identity. The next canonical
UTF8-byte profile will normalize both direct and common fields, preserve exact
bytes without NFC, and declare its path bound separately. It must be proven before
any direct/common interoperability or complete literal-text coverage is claimed.

`FsTool(path_slots=64)` now opts into64 path slots while preserving the139-token
block and32 file slots. `Layout`, `Spec`, graph export/load and explicit image-save
bounds carry the value; defaults remain8 token slots. This parameter alone does
not change token identity into byte identity. The canonical profile will count
UTF8 bytes after device expansion and therefore has an explicit64-byte bound.

The bounded CPU proof used the real prepared tokenizer's canonical ordinary
byte IDs,18-bit code width, a64-byte key represented by7 BPE tokens versus the
same common UTF8 bytes, repeated marker-text payload bytes and a65-byte failure.
All249 positions/26 forced outputs matched the independent spec. The graph has
8,836 wires,4,196 ReGLUs,107 heads and22 original depths; at native capacity1024
its KV/work cache is110,029,216 bytes per context (880,233,728 for8 contexts).
This was a CPU graph proof with a shifted FS marker block, not a full-model GPU
or runtime-expander result. It took5.306 seconds; peak RSS342.39MiB exceeded the
initial300MiB estimate and is recorded as such in the local probe report.

`tfs/field_codec.py` freezes ByteLevel token→raw-byte spans and the256 ordinary
base-byte IDs. The table distinguishes raw special-token spellings from ByteLevel
pieces, preserves partial UTF8 fragments until complete-field validation, and
never applies NFC. It also renders control-marker *text* as ordinary bytes; raw
END is still a control delimiter at the protocol layer. These immutable tables
require compiled routing, streaming UTF8/bounds validation and replay integration
before the canonical profile is operational. Exact-length replay may read only a
compiled bounded span length on the host to enqueue generic GPU steps; this is an
explicit mechanical-dispatch limitation, not fully device-scheduled execution.

The canonical pipeline source is now `examples/skill_fs_bytes.tern`, built by
`tfs.skill_control.compile_fs_profile`. It shares the actor frontend's
`tfs.token_bytes` tables; the earlier duplicate ByteLevel table builder has been
removed. The FS frontend appends input10 `abort_error` (0 normally), preserving
all21 output offsets. COMMON_ADAPTER binds a validated existing grant/ticket into
field state without producing a request or another accepted call start.

Canonical replay uses two compiled descriptors. The initial descriptor selects
raw protocol control, a token's immutable byte span, or the internal reset span.
After byte replay a second descriptor selects a reset only if streaming UTF8
validation failed. The host reads only each descriptor's bounded count. Every
byte, control flag, field owner/mode, bound and error choice remains on device;
raw LM token advancement stays the caller's single separate operation. Contexts
share immutable graph/byte tables and allocate private FS caches and parser state.

The streaming UTF8 graph accepts partial pieces between model tokens but rejects
an incomplete code point before TEXT/END can commit a field. It rejects overlong
encodings, surrogate scalars and values above U+10FFFF, with no normalization.
The span graph rejects invalid token tables, paths over64 bytes, payload overflow
and tool-history exhaustion before scheduling a field span. Codes100–106 are
UTF8/field/token/noncanonical/table/scalar/history errors; FS1/2 remain unchanged.
Three history cells are reserved for the compiled internal WRITE,END,ERR reset.
That reset has an empty path/no TEXT and cannot allocate or modify a file. It
retains the original ticket and bypasses new-call/actor parsing. If a context
cannot accommodate even a reset, the history-exhaustion event terminates further
use of that context; it must not be described as reusable after recovery.

The reset proof runs the real exported FS graph: incomplete path/body and an
interrupted copied read are reset, committed files remain intact, and subsequent
valid write/read operations match the independent specification. Source and
interface tests currently pass, including1,280 UTF8 leading-byte/suffix cases.
The canonical runtime has typechecked but its native GPU execution, unified
Session integration, real-model token advancement and live provider interactions
remain pending. These distinctions are part of the profile manifest, not inferred
from having source files or serialized weights.

The initial strict web provider target is separately versioned as
`strict-http-example-v1`: origin `http://example.com`, start URL with trailing `/`,
compiled DNS numeric-address/public-guard handoff, raw UDP/TCP services, compiled
HTTP request bytes and response/body parsing. `tfs/skill_provider_profile.py`
produces a reviewable metadata/configuration proposal bound to the current source
hash and preserving every vocabulary/token ID. It requires explicit re-exports of
fetch/fetch2/fetch3/fetch3_mask/dns and composition; it does not edit a checkpoint,
bind a provider or enable a capability. Provider intent projection, raw-byte
source routing, live success/failures and model policy remain pending proofs.

Strict HTTPS is unavailable: existing cryptographic/record primitives do not
constitute a compiled TLS handshake/session/certificate validator. Host-TLS HTTPS
compatibility would need a separate named profile and cannot count as strict
all-protocol-logic-in-weights coverage. Redirects (including HTTPS upgrades) are
also an explicit unsupported/failure stratum until a compiled rejection gate and
its dispatch proof are present. Empty network allowlists in the intermediate
all23 preparation remain unchanged by this proposal.

The isolated canonical FS64 runtime now has an actual native Metal proof on the
real179334-token vocabulary, documented in `skill_fs64_native_report.json`.
Three independent episodes preserve all cross-call state within each episode:
77/78/63 raw-token positions and139/117/136 FS-byte positions. All21 captured
output/state columns match the independent UTF8+FS reference exactly. Native
runtimes were9.014/6.473/8.307 seconds; total with checks24.536 seconds, minimum
system free memory65%, peak processgroup RSS330MiB. They cover64-byte and16-byte
direct/common key aliases, opaque insertion between UTF8 fragments, repeated own
END text and raw foreign CALC marker data, NFC-distinct missing key,65-byte and
invalid-UTF8 failures, idle raw END suppression and same-context recovery.

The source profile is
`5f98a2531039fd3229c1e195a6f8f585585d37d23672ac821089b5f0b560adff`.
No LM or other skill component was present in this isolated proof. An earlier
253-row monolithic trace hit the60-second cap before final save; it has no
completion claim. The sharded proof is not evidence for longer-context runtime
performance. `stage1_fs_native_check.py` bounds each native processgroup to45s,
whole native lease to150s, RSS to800MiB and system free memory to at least25%, and
requires Metal kernel logs plus complete saved output per episode. The probe
also checkpoints all columns every16 rows, while final parity checks require the
complete output. No unchecked prefix is promoted to an episode pass.

Artifact serialization now hashes large files in1MiB chunks. The first staging
attempt crossed its800MiB guard before execution; streaming hashing brought the
successful staging peak to709.09MiB. The complete FS tensor saved by the stopped
first attempt and the successful retry have identical SHA256 bytes. COMMON_ADAPTER
field tokens also now revalidate the live grant and exact current ticket on every
raw field unit; stale witnesses cannot advance either the frontend or FS history.
An atomic common-STRING span may reuse one prevalidated immutable witness for its
bounded same-queue replay; that optimization is approved but not part of this proof.

`skill_binding.canonical_fs_plan` verifies the actual artifact/codec/config/proof
hashes and actor catalogue, then produces an explicit FS-only replacement plan
at the unchanged unified vocabulary. It requires the D768/L12 source config,
sets `field_codec=utf8-bytes-v2`, `path_slots=64`, and
`native_runtime.required=skill-session-v2`; it does not apply the change. The FS
component output has21 cells while the existing composition consumes only the
first20; `d_copy` stays a private frontend signal. The plan distinguishes proven
isolated native FS from pending combined Session/full-model proofs.

Legacy `Toolset.load` rejects canonical or Session2-required metadata before
loading circuit weights. Its `allow_canonical=True` opt-in is for graph-only
native preparation and does not retrofit legacy decoders. `FsTool.spec` also
rejects canonical execution through the token-identity spec. Legacy defaults and
old metadata remain compatible. A correctly tagged new profile therefore cannot
silently fall back to the old path.

The data ledger accepts a pinned retention-manifest hash and full-document token
hash exclusions. These documents cannot enter any unified SFT mixture split;
the separate sealed judge files remain outside that ledger. Exclusion hashes
refer to complete documents even when the retention suite scores only a span.
Canonical hashing is uint32 little-endian IDs with stored framing, not decoded
text; per-source IDs/file hashes and scored-span offsets are recorded separately.

Common FS replay now has a typed private-arena API. Create a common view with
`B.common_view(normal_fs, common_span_selector)`; it shares that actor's mutable
FS/frontend/UTF8 state while keeping the common selector private. The selector is
built by `skill_common_span_export.tern` and permits a valid zero-length STRING.
Normal token-selector artifact bytes remain identical to the proven profile.
`queue_common_span[_enabled](view, byte_values, [4,offset,length], grant, tickets
[,outer])` then `execute_common_span(view,byte_values)` perform no LM advancement.
The byte-values mirror is device int64 with the same byte offsets as space4's raw
arena. It must be immutable during one already actor/epoch/cap/op/ticket-validated
atomic span. No per-byte host conversion or rebind occurs. The enabled variant
preserves origin while a Session2 route disables private execution/feedback.

A light CPU simulator fixture verifies source offsets, direct/common state
sharing, UTF8 marker text, live-ticket rejection and empty STRINGs. Its one-head
recording sink is explicitly not a filesystem capability proof; full common
parser/ledger/adapter/FS native execution remains a separate pending proof.
The normal FS path still has the earlier actual FS64 Metal evidence.

`terminal_status` means a terminal token has already been consumed/clocked and
its actual post-token force is0. Merely forcing the *next* NEW/ERR/DONE/NONE does
not emit a terminal event. A common WAIT executor finalizes only after a matching
terminal event and returned force0. Codec aborts emit terminal only after their
internal reset fully drains. One-shot accepted/terminal events cannot repeat on
an opaque or unselected private-controller step.

### Session2 assembly and sealed preparation

`skill_session_v2.tern` joins the compiled global request router, independent
local protocol frontends, canonical FS replay, permission-controlled components
and composition. `queue_preview(session, token, source_role, outer_enable)` exposes
device request/op-hint vectors before dispatch. A compiled call ledger supplies
the grants/tickets to `queue_prepare`; `execute` then returns the unchanged legacy
control prefix and publishes the separate twelve-cell event. `current_owner` and
`current_actor_enable` are available before actor/THINK interception. Provenance
and outer field opacity remain independent. Every context requires exactly one
explicit MODEL BOS bootstrap before opaque actor task replay.

Opaque steps preserve ownership, histories and pending force/masks, but emit no
repeated accepted/terminal event. An unowned ordinary prose token does not clock
dormant skill histories. Denied openers never enter a skill history. A forced
return can clock its declared readers; observer outputs cannot become another
call. Literal control permissions preserve raw code features while neutralizing
the tool-control features. Composition retains its old prefix and appends the
exact priority winner. Private copy signals are excluded from composition's core
input map. Context exhaustion emits error106 without advancing beyond capacity;
such an exhausted generic tool context must be retired rather than reused.

`new_context` shares immutable circuit and codec tensors while allocating private
histories, frontend state, UTF8 fragments, counters and events. This does not
duplicate the model weights. Model advancement remains the caller's responsibility:
once per raw token, never for internal common TOKEN/SPAN replay.

The focused CPU assembly test uses the actual compiled calculator and an explicitly
labelled FS byte-history sink. It checks 12+34→4,6,DONE, one accepted call, denied
openers, actor field opacity, preservation of a pending force, consumed-terminal
completion, literal foreign marker isolation, fresh private contexts, and sealed
descriptor tamper rejection. This is not a Metal, real FS or full-model proof.

The first real-vocabulary bundle is `build/stage1/session2_v2`, with manifest SHA256
`a16dcc1e9216db0ed042b9f0924578df5bd76494fe7dea22f2bde82f535243f5`.
It pins V179334, all23 component positions, the proven canonical FS profile,
registry ABI and56 runtime-loaded dependencies (1,909,003,015 bytes). Bounded
offline staging took8.23 seconds in its child process, peak RSS165.14MiB and
minimum system free memory64%. Verification additionally hashes every loaded
dependency. A first fresh-directory attempt stopped on a missing lightweight
Find layout binding; its failure log remains preserved. The successful preparation
does not load or alter model weights, allocate a GPU context, or rewrite its
source artifacts. See `skill_session2_stage_report.json` for scoped evidence.

Preparation is reproducible with `PYTHONPATH=. uv run python
scripts/stage1_session2_stage.py STEP BASE_ARTIFACTS CANONICAL_FS CATALOG OUT`,
after acquiring the shared CPU lease. The process-group guard enforces45 seconds,
800MiB RSS and the25% free-memory floor. `--plan-only` on
`stage1_session2_profile.py` inspects metadata without copying large artifacts.
`verify_bundle(out, expected_manifest_sha256)` requires a caller-pinned identity
and checks all static descriptor maps as well as circuit tensors before use.

Runtime backend availability is separate from the advertised capability allowlist.
The initial Session2 backend enables only local FS, calc, JSON, spell, big, sort,
legacy VM, echo, SHA, find and dictionary. Web/DNS/ask/msg and reserved text/wider-VM
slots stay disabled and their native token namespaces masked. No positive web,
common-adapter completion, model-chosen invocation, learned coordination or language
quality claim follows from this preparation. Those require their own coupled
native/full-model and held-out policy proofs.

The final retention pin is v3 manifest
`45f70dbfad89eade1d743995bf44790d57b32c7bb729fde453ce79a83ec29476`,
with117 whole-document exclusions and shared chat-v1 generation framing. The
separately counted existing assistant replay pin is
`6f02d9c96748c4f80fe9f354741c63677bd73508d0bd25e45f92cf8773ad3921`:
1,552 documents, 1,999,972 tokens and1,648,321 supervised assistant targets. It is
existing chat replay, not independently fact-verified answers. Skill-grounded
answers remain a separate source tied to verified results. Neither retention
likelihood alone nor runtime conformance establishes usable instruction following.

Session2 now also exposes `queue_common_span(s, byte_values, [4,offset,length],
grant, tickets, outer)` followed by `execute_common_span(s, byte_values)`. This
checks global role5 routing and exact field ticket before using the shared private
FS view, then runs the same composition and global event/owner commit as TOKEN
execution. Calling the private FS view alone is not a completed Session2 step.
COMMON TOKEN controls use normal preview/prepare/execute with role5 and an existing
bound grant; WAIT consumes force-selected tokens with role1. None of these internal
adapter steps advances the LM or charges another native opener. The focused CPU
assembly check covers global owner/force feedback, stale tickets, opaque spans and
UTF8 marker data; the FS sink remains explicitly limited to plumbing evidence.

`skill_calls.tern` binds Session2 to the actor owner's unchanged `actor_calls`
graph from5357331. The new binding graph turns opener requests into event1 before
tool history, resolves a formerly unknown operator once via event6, and matches
an already-consumed terminal through exact actor/epoch/cap/op/ticket event3. It
never counts a force rising edge. CPU integration accepts two calls, checks their
resolved operations and closed records, then denies a third opener without clocking
the calculator. Common attempted-call charging and cancellation remain owned by
the actor/common runtime rather than this native-only binding.

The staged full-model caller harness uses the actual D768/L12 checkpoint and all23
component artifacts. Its supplied-action tape contains93 raw model positions,
51 GPU-sampled constrained continuations and a four-call budget: calculator
success, canonical FS write/read with literal marker and UTF8 tests, calculator
failure, then a denied fifth opener. Independent FS/calculator definitions supply
the per-position expectations and final exact ledger records. Native execution on
the actual D768/L12/V179334 checkpoint passed all93 positions and2,799 checked
cells in15.55 seconds, with4 accepted starts and4 consumed terminals. All51 forced
continuations were sampled by the real constrained grouped GPU readout. Peak
process-group RSS was2.20GiB and minimum free memory38%; there was no fallback.
`skill_session2_native_report.json` binds the result, binary, profile, log and final
ledger hashes. Supplied call controls cannot establish learned invocation, actor
execution or live I/O. The harness checkpoints every8 positions and rejects
incomplete output, missing Metal evidence or any mismatched cell.

This witness positively calls only FS and calc. Coverage inspection also found
that passive Echo currently sees forced result tokens but misses MODEL-written
calc EQ/spell EQ/sort GO span openers. The independent Echo reference returns
NONE for that incomplete history, and copies the result when the declared boundary
is included. FS→Echo has a forced DATA opener and does not have this specific gap.
A separately pinned router revision supplies declared ARGS-close features to
the already declared span readers. Literal fields, opaque replay and stale common
tickets cannot create that boundary. Observer histories advance for the boundary,
while their frontends and arbitration outputs stay disabled. No call count is
inferred from a force edge, and no special token or external ABI offset changes.

The v3 bundle manifest is
`45623140bb4cc688012d6acc036298233ae5cd5ab8a81f19ad70b11d1979d208`.
Its actual full-model replay of the old93 positions passed2,799 expected cells
and was bit-identical to every one of the old32 captured columns. A new15-position
actual calc→Echo composition passed447 expected cells: constrained GPU samples
produce46, then Echo copies46/END under a second exact ticket. GPU runtimes were
13.145 and4.214 seconds (19.48 seconds including checks), peak RSS2.21GiB,
minimum free memory37%. `skill_session2_v3_native_report.json` pins both runs.
This proves that declared calculator span composition; other advertised source
operations still need their own positive/failure coverage before data sealing.

Router-only refresh uses hardlinks for unchanged immutable files and writes only
a fresh router directory and top manifest. The old profile dependencies were
reverified unchanged. CPU refresh took2.508 seconds, peak group RSS133.7MiB,
minimum free memory65%; a focused test checks that new router files never alias
their source files. The separate v2 passing bundle/report remain preserved.

The additional assistant-only validation manifest is
`c1e71dcb07dd7e1355ed7c3e30a15def3f56be8b23d03c83fed5b39fbf672fd8`.
All128 evaluation documents are forbidden in every training mixture alongside
the117 retention documents; this supplements the retention pin rather than
replacing it. It scores13,198 assistant targets without claiming factual accuracy.

### Frozen bounded local candidate

`local_native_v3_operator_profile.json` is the explicit native-opcode candidate
contract. Its logical identity is
`4ba50f2c770026d762997af8a71bfff759af77f8a3871f2b60e54467117be25f`;
the file SHA256 is
`c215457de0a448927ba990e59c60cac107fc1c51d7fe5c77d95f45e3c9456406`.
It selects FS, calc, JSON region masking, spell, big, sort, legacy VM, Echo, SHA
and dictionary. This is a candidate operation/data contract, not an assertion of
per-operation policy success. The separate coverage matrix must retain that distinction.

The restricted runtime manifest is
`7bd117c132596e3921e867d4d23aed459e112ff17a8983b41d334c5208814a76`,
with logical-call manifest
`400716e3bbaf7360c24761a13f1165e3412d747c6dc32d67725204e1589501ea`.
Every post-base ID outside enabled native protocol blocks is denied. This covers
Find/providers and the actor/common/THINK block, including actor handles, plus
padding. Disabled native capabilities are also rejected by routing and the call
ledger. There is no actor executor, common CALL adapter, latent executor or live
provider in this profile; preserving their old token-layout metadata is history.

The restricted actual D768/L12 model replay passed all93 positions and2,799
expected cells in14.557 seconds; all32 captured columns remained bit-identical
to v3. A GPU shader checked1,578 denied IDs after every position:146,754 mask
assertions, with93 logged audit launches. Peak group RSS2.17GiB, minimum free38%.
See `local_native_v3_mask_report.json`. Its source v3 bundle remains unchanged.

The bounded candidate has four logical calls per context and1024 private history
positions per tool. The contract distinguishes supported/curriculum argument
bounds, e.g. canonical FS64 paths and512-byte body limit subject to remaining
history, small exact arithmetic, six-digit legacy VM state, and single-block SHA
messages of0..55 bytes. Multi-block SHA does not fit this context profile; it is
not advertised here. Native dictionary keys retain exact approved token identity,
not the FS byte codec. Sort `kth` means kth largest, one-based.

The next package must preserve learned and optimizer arrays while explicitly
binding these runtime/profile assets and replacing only the raw FS source with
the canonical FS64 export. Legacy loading must reject the new semantics. Broad
native operation data will separately report supervised invocations/arguments and
grounded answers versus forced/masked trace tokens, with the245 sealed evaluation
documents excluded. No actor/common/provider data is silently folded into this
local candidate.
