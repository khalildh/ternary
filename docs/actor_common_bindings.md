# Native common-call binding follow-up

This branch starts from the merged actor foundation `3809adf`. The foundation's
full next6 supplied-action proof and independent nonzero-history parity are
preserved. This follow-up is still component work: CALL stays unbound in that
executor, and no new actor profile is advertised or trained yet.

The intended separately pinned profile initially binds canonical FS64 and
calculator common calls. The frozen local-native-v3 direct-tool allowlist stays
unchanged. Find and providers remain unavailable. Full-object JSON is the first
ingress; alternate NAME/ARGS framing remains unsupported. BPE pieces are expanded
to bytes on the GPU and parsed by the existing compiled strict parser. A host
does not parse JSON, choose a tool, convert values or schedule an actor.
Raw ACT_END is still the outer frame terminator. Literal spelling of this marker
inside a JSON string uses ordinary byte pieces or JSON Unicode escapes; the
compiled JSON decoder restores the same exact UTF8 bytes. Raw ACT_ARGS is the
alternate field separator and will stay unavailable in the full-object-only
sampling profile. The earlier unframed token-ingress component proof did not
establish raw own-delimiter IDs as data inside an outer actor CALL frame.

`wire/actor_common_dispatch.tern` compiles TOKEN/SPAN/WAIT and consumed-terminal
arbitration into the existing trit circuit engine. Inputs are 36 int64 cells:

| Cells | Meaning |
| --- | --- |
| 0–11 | Adapter plan: kind, token, space, offset, length, cap, op, ticket, actor, epoch, error, terminal status |
| 12–13 | Actual shared Session2 force/id |
| 14–25 | Last consumed Session2 event12 |
| 26–31 | Live compiled-ledger binding: grant, ticket, cap, op, actor, epoch |
| 32 | Ticket captured alongside that consumed event |
| 33 | Actor/common outer-enable witness |
| 34–35 | Actual grant/ticket offered to native replay for the selected capability |

The first 12 outputs are kind, token, role, outer, space, offset, length,
adapter event, terminal status, error, capability and ticket. They are followed
by registry-sized grant and ticket arrays. The graph grants only the exact
bound capability; other capabilities receive grant0/ticket-1 regardless of
unrelated caller array contents. The runtime privately copies these outputs,
so later caller tensor mutations cannot change the admitted replay witness.

TOKEN emits role5/ACK, while WAIT with an actual force emits role1/POLL and the
device's forced token. A bounded FS byte SPAN emits role5 under the same ticket.
Quiet, opaque, completion and error outputs do not clock Session2. A terminal
completes WAIT only after consumption, matching capability and captured ticket,
with post-token force0. A merely upcoming forced terminal cannot finish it.
An old ticket, wrong capability or revoked actor/epoch/ticket cannot finish or
clock history. Early native ERROR/CANCEL may terminate the adapter; success
before WAIT is an invalid lifecycle rather than permission for a second call.
An adapter COMPLETE plan is independently checked against the actual consumed
terminal before publication can proceed.

`actor_common_session.tern` binds those descriptors to the unchanged shared Q
API. `queue` runs inside the caller-owned GPU batch. `execute` reads only the
bounded compiled micro-operation kind to submit TOKEN or atomic SPAN work; it
never advances the model. After an actual Q operation it copies event12 and its
ticket into a private latch. Quiet/completion/error probes preserve that latch.
Mutable binding tensors and terminal latches are private to each actor context;
the serialized dispatch artifact is shared. These APIs do not create tickets,
charge calls, close them, publish result spans or wake actors: the forthcoming
compiled actor/ledger/result wiring must do that exactly once.

Dispatch errors are local wire errors pending application-error projection:
2 bad span, 3 stale/disabled binding, 4 malformed plan, 6 false completion,
7 malformed force, 8 invalid token, 9 forced output pending before input,
10 successful native termination before WAIT. Explicit adapter errors retain
their bounded code. No transport status is interpreted by this interface.

Calculator adapter event5 now polls without advancing decimal conversion or
phase state under the exact live ticket, matching the existing FS adapter.
This lets forced native result tokens drain while the typed call program waits.

`wire/actor_common_adapter.tern` now combines the FS and calculator typed
programs in one graph. PREVIEW4 checks operation and semantic bounds before
logical admission without granting or mutating a native tool. It validates
FS path1..64 bytes/text0..512 bytes and calculator operand ranges, resolves the
calculator enum operation, and retains the original actor/epoch/ticket fields.
The global ledger can then charge exactly one attempt with that resolved op and
semantic-validity witness, including rejected attempts. Typed TOKEN/SPAN plans,
decimal conversion, POLL and consumed-result/cancel transitions stay in weights.
The unselected adapter state freezes; cross-capability/reentrant starts fail.
Existing standalone FS entry points retain their old bounds/behavior, while
the new explicit common constructor enables pre-admission preview and512-byte
payload bounds. Seven focused CPU checks pass, covering all calculator ops,
exact FS byte spans/empty strings, semantic rejection, ownership and cancellation.

`wire/actor_fs_result.tern` now implements the protected fs64-common-v1 result
format. Files are actor-private in-memory state with 32 lifetime slots, not
physical disk. WRITE yields `new:N` or `ok:N`; DELETE yields `deleted:N`; READ
yields exact UTF8 contents, including successful empty contents, or `not_found`.
LIST yields JSON `[{"index":N,"path":"..."},...]` in alive-slot order. Quotes and
backslashes are escaped; every control byte including NUL uses lowercase
`\u00hh`. Non-ASCII UTF8 bytes remain unchanged. All result tokens are ordinary
byte IDs, including literal actor/skill marker text; opaque result provenance
protects them during replay. Capacity overflow returns `result_budget` rather
than a truncated result. Native NONE is an OK native terminal but explicitly
maps to the common `not_found` application error; native and common statuses
must therefore be accounted separately. No host status/value converter is used.

Each collector validates actor/epoch/ticket/op, actual forced-result provenance,
grant, consumed terminal capability/status and post-force0 before one-shot
publication. Wrong source, stale scope and cancelled collectors cannot write or
publish. Actual canonical-FS frontend abort events100–106 are accepted without
inventing a visible ERR token: the frontend has already drained its internal
reset. Error106 becomes `tool_history_budget`; the full binding must retire the
exhausted tool context, never silently recreate a filesystem and lose files.
The named application codes125–130 are added to newly exported actor error
tables; previously sealed artifacts remain unchanged.

Twenty-one CPU collector checks pass against stateful FS-reference transcripts,
including empty/missing distinctions, UTF8 and literal marker contents, stable
indexes, all32 control bytes, JSON escaping, capacity overflow, stale ownership,
cancellation and frontend aborts. The collector typechecks. This is not yet a
shared-Session2 or full-model common-call proof. Offline definition tables in
`tfs.actor_common_profile` pin the four new FS definitions and preserve the exact
legacy PR285 calculator definition ID; declarations alone enable nothing.

`wire/actor_common_result.tern` now composes both protected collectors. It keeps
FS12, calculator7 and accepted-calculator-operation state separately, admits
only one active collector, and freezes the unselected capability. The same
int64 tensor command feeds both graphs; compiled cap/op/source/ownership gates
select writes and publication. It computes absolute private-bank write addresses
and the existing actor RESULT command `[8,actor,biased_pointer,length,app_error]`
in weights, retaining an actor/epoch/ticket/cap/op witness alongside it. The
model and scheduler are not advanced by collection. `actor_common_results.tern`
performs generic bounded copies and exposes these device commands. Six CPU
checks cover interleaved capabilities, unchanged other-collector state, original
subject addresses, wrong operations/epochs, double opens, cancellation, disabled
caps and the actual copy-kernel simulator. Both modules typecheck. Publication
still requires forthcoming global-ledger and actor-controller binding.

The actor_common_admit graph converts parser/typed-preview witnesses into one
actual global common-attempt event. Unknown/schema/operand failures remain
charged denials, closed at birth rather than opening a native stream. Replay
permission checks actual acceptance, charge and zero ledger error. The typed
preview resolves operation before charging, with no extra attempt for replay.

The actor_common_ticket graph adds a private lifecycle over that same compiled
ledger. It retains original actor/epoch/ticket and distinguishes rejected
attempts born in ERROR from stale externally completed ERROR records. Publication
validates the producer witness/length and a live exact record before one-shot
closure with projected application status. Cancellation and foreign producers
cannot wake the original actor. A bounded microstep counter closes with
tool_step_budget rather than retrying forever; this is not an external
wall-clock/TTL deadline. Protocol/binding/history/step errors emit a retirement
descriptor, not a claim that Q has already retired. Sixteen CPU checks replay
the real serialized actor ledger across one-charge admission, budget denial,
closure, cancellation, stale records, foreign scopes, lifetime binding and timeout.

Permanent per-capability Q retirement needs a separately versioned generic hook:
a post-preview patch is insufficient because queue_prepare recomputes routing.
The new profile must gate grants/frontends/clocks/eligibility/sampling from
private retired-cap bits, reset only matching owner/force, keep history for audit,
and preserve other actors/caps. Supplied retired MODEL openers remain observable
charged denials; generated openers are masked. Frozen bundles and legacy entry
semantics stay unchanged. The native retirement boundary is proven below;
common error/recovery dispatch is still unbound and CALL remains unadvertised.

The first profile4 routing/binding graphs are implemented. New explicit router
inputs append per-context retired-cap bits; outputs preserve the request/op_hint
prefix with actual operation IDs, then append sanitized owner-state5 and separate
eligibility[Ncap]. A retired MODEL opener still produces a request, while grants,
frontends, component clocks and eligibility stay disabled for that cap, including
BOS and declared-reader routes. Matching owner/force state is sanitized without
touching an unrelated owner. The new call binder consumes eligibility separately,
and the opt-in checked ledger charges a native eligibility denial once and closes
it in ERROR. Legacy constructors keep their original native-schema semantics.
Four small CPU checks cover500 zero-retirement comparisons, source/BOS/observer
gating, owner reset and real-ledger charged denial; four existing ledger checks
also pass. These graph checks are supplemented by the actual shared-Q native
frontend/codec/sampler proof below.

The retirement composition wrapper is also compiled in Tern. An offline generic
importer reads only feed-forward native control graphs (attention/features/
positions are excluded), preserves explicit input/output maps and all trit
operands, and treats undefined cleared wires as zero. The wrapper adds private
retired-cap inputs, denies their native opener IDs, removes their source routes
and suppresses a retired winner while preserving unrelated readout. Two CPU
checks verify importer input-order/zero-wire behavior and sampler/route gating,
including exact zero-retirement outputs. No model or GPU is loaded by these
checks; the separately recorded native run establishes shared-Q integration
and real-profile zero-retirement equivalence.

The matching reset graph now computes monotonic retired bits, owner/force reset,
event clearing, source routes, frontend enable values and opener denials. It
preserves an unrelated current owner/event/frontend and never takes a tool cache
or codec history as a writable input. A non-bit request yields no valid apply
witness; the runtime hook rejects that witness before copying.
Four CPU checks cover matching/unrelated ownership, zero-change identity,
monotonicity and invalid requests. The native freeze proof additionally exercises
the real FS64 graph, logical clocks and persistent codec/frontend state.

An explicit runtime attachment is now implemented: `Q.with_retirement` returns
a new Session record with augmented routing/composition engines and private
retirement tensors; ordinary `Q.load` retains the previous profile. Attachment
requires a fresh context. `Q.new_context` shares immutable extension weights but
starts with independent zero retirement flags. `Calls.with_retirement` similarly
returns the checked binder/ledger profile after initialization and before calls.
The caller must retain both returned records; attachment does not mutate record
fields or revise any sealed asset.

`Q.queue_retire` runs between completed TOKEN/SPAN transactions. A serialized
reset graph computes changes, and the mechanical apply kernel checks its valid
witness before copying flags, matching owner/force/events, per-source routes,
frontend enables and native opener denials. The same kernel writes a per-cap
safe-retirement witness. The ticket lifecycle can clear its retirement-pending
state only after that actual device witness is supplied; this does not make the
capability available again. A small CPU runtime fixture compares every packed
reset input/output and applied tensor against independent graph evaluation,
including unaffected sampler entries and fresh private-child flags. Together
with reset/ticket cases,21 checks pass. The existing default Session2 CPU
assembly also passes unchanged. Persistent FS/codec/history freeze and
real-vocabulary zero-retirement equivalence now pass the native component
run below; common publication/actor wake still needs its full executor proof.

The additional small Session2 CPU integration uses a labelled FS plumbing sink
and real calculator. Old/new zero-retirement controls, ledger and FS cache match;
after an incomplete UTF8 field, compiled ledger cancellation precedes retirement.
FS history, logical clock, parser/field/UTF8 state and stable output then remain
unchanged across another calculator call, a denied FS opener, BOS and stale
common-span replay. The calculator completes, the denied opener is charged once,
its sampler entry is blocked and the unrelated context stays unchanged. This
fixture passes in21.30s and is not an actual FS64, Metal or model result.

The new common admission constructor also consumes fresh private eligibility.
A valid retired common call is a charged born-ERROR denial (`disabled`,122), not
an accepted backend stream that waits for timeout. Other capabilities and actors
remain admissible. Legacy admission stays separately callable. The retirement
acknowledgement additionally requires one exact ledger cap/op record, preventing
substitution of another capability's safe flag under the same ticket.20 focused
CPU admission/lifecycle cases cover these boundaries. The executor must close or
cancel the original ledger ticket before retiring its Q context, and queue a
fresh Q preview before every subsequent admission; router outputs are snapshots,
not reusable permissions. The actual device witness must come from the validated
original capability in the same private Q context.

The base actor executor now captures `SUBJECT9 + ABI3 action suffix10` immediately
after the token-control graph and before cache acknowledgements can overwrite
that suffix. The19-cell descriptor is cleared at every proposal, including a
successful precommit THINK, so an old completed CALL cannot be reused. A CPU
kernel check confirms later subject/controller rebinding leaves the captured
actor/epoch/span unchanged. This is an ingress seam only: common_bound remains0
in the original constructor, and no common job or result is dispatched yet.

The new `actor_common_bind` graphs now define the remaining command wiring:
typed preview resolves the operation before the sole admission charge; actual
scope/permission fields must agree before adapter/collector replay; consumed
terminal witnesses select result finalization; post-processing never spends a
second microstep. The one-full-object framing profile produces an explicit
`unsupported_framing` failure for NAME/ARGS input. Publication independently
requires the original closed ledger record, pending scope, protected result span,
settled retirement and original TOOLWAIT actor even after runnable selection
rotates. Empty result bodies are valid; canceled/stale/foreign records cannot
publish.20 small CPU boundary cases pass. These are new-only graphs, not yet a
bound common runtime or an extension of the certified retirement proof.

The real retirement proof passed on native Metal at V179334 with all23 existing
components loaded. Staging took14.518s, peak182,026,240B RSS and minimum62% free,
with no leftover processes. The two sequential native processes completed in
24.647s (baseline19.276s, adverse4.267s), peak1,985,019,904B RSS and minimum42%
free, within the90s/6GiB/strict25%free bound. No transformer model was loaded.

The93-row zero-retirement tape preserves old/new control, ledger and417 private
tool/frontend/codec buffers containing37,661,381 cells per row. The independent
verifier matches2,655 pinned legacy expectation cells and1,874 saved routing,
binding, ledger, reset and cancellation transitions (114,000 output cells).
The adverse case commits `seed`→`persist`, then cancels a second write with an
incomplete UTF8 path before retiring FS. The actual FS cache, clock18, parser,
UTF8/field state and stable output stay unchanged while calculator12+34 returns
4,6,DONE. A later FS opener is charged exactly once and closed in ERROR; its
sampler entry stays denied, stale common-span replay stays silent and the complete
OTHER context stays unchanged. Only FS64 and calculator are positively exercised.
Find/providers and all original actor/common namespaces remain denied.

The committed [receipt](verification/common_retirement_v1.json) pins the binary,
extension, source inventory and full saved proof inventory. Reproduction requires
an exclusive heavy lease and a fresh output directory: run
`scripts/research_actors/run_common_retirement_stage.py`, then
`run_common_retirement.py`, then `verify_common_retirement.py` with that same
directory. The old certified directory is never overwritten. This validates the
retirement boundary, not common JSON execution, a model policy or a speed benefit.

Remaining work includes shared-Session2 common ingress/ledger wiring, protected
result bank publication, TOOLWAIT wake on the original actor, advertisement
and sampling-profile pins, combined adverse execution cases and actual full-model
GPU conformance. The component checks do not establish that the model learned
to choose CALL or coordinate actors.
