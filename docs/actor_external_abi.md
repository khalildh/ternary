# Mid-execution external transport ABI v1

The native GPU controller chooses actor, capability, operation, service, peer and
target, reserves its logical-call ticket, and publishes an intent while a run is
in progress. This interface is not a completed-sequence CLI. A generic bridge
signs, transports and copies bytes; it does not schedule actors, convert call
values, select a connection or format model-visible results.

The authoritative field maps are `tfs/actor_external.py` and
`examples/actor_external.tern`: Intent is32 int64 cells, Result is24. Wire cells
are little-endian signed64. Nonces use four uint32 limbs; opaque descriptors and
request IDs are bounded uint32 handles, not raw host pointers or arbitrary64-bit
values passed through Tern's narrower host integer range. Payload spans contain
raw bytes. Protocol ID, protocol version and payload codec are explicit because
run-local capability IDs are not an interoperable wire protocol identity.
All scalar cells must first pass a native int64 ingress guard (`-1` or uint32)
before circuit arithmetic or any host scalar access. This prevents malformed
full-int64 values from overflowing the bounded wire comparators. Canonical
reserved cells must equal0. Ticks are bounded relative run ticks (default maximum
2147483647), never unchecked absolute nanoseconds; deadline=-1 disables expiry.
Retry/request counters and byte spans have explicit compiled bounds as well.
`actor_external_ingress.validate` performs the physical guard, evaluates the
compiled structural validator and returns bounded fields plus admission verdict.
Consumers must use those returned fields/verdicts, not bypass it with raw cells.

An Intent contains request/actor/epoch/ticket identity, service/peer/target,
request byte-arena span, source origin/owner, reply arena/limit, wait mode,
deadline tick, transport byte/retry budgets, flags, nonce and wire format.
`target_descriptor` identifies an endpoint for CONNECT/OPEN and an existing opaque
handle for later SEND/RECV/CLOSE. A Result returns physical transport status,
the correlated identity, byte span, receive tick, evidence reference and any new
I/O handle. Transport OK does not mean HTTP200, DNS success or a valid TTL
application result; compiled projectors interpret those semantics.

One accepted logical call may require several physical request IDs, transport
phases and retries. Those do not consume additional logical-call tickets. The
controller owns the pending ledger, deadline comparisons, cancellation and
wait/wake transitions. It validates nonce, actor epoch, ticket, source owner,
peer, protocol/codec and bounds before projecting a result. A stale or cancelled
result cannot wake a new actor or become an executable model/tool token stream.
Results enter through opaque quoted projection, preserving their source owner.

SourceRole is independent of field mode: MODEL0, SKILL_FORCED1, ACTOR_TASK2,
ACTOR_MAIL3, ACTOR_RUNTIME4, COMMON_ADAPTER5, LATENT_REENCODE6,
CAPABILITY_RESULT7. Model field quotation uses skill ABI2's NEXT owner/mode/routes.
Common adapters carry an already accepted ticket. Actor task/mail/runtime and
latent re-encoding do not advance tool or actor parser clocks.

All live actor tables, pending records, nonce/request counters, deadlines, handles,
arenas and queues belong to an ephemeral RunContext. They are separate from model
parameters and checkpoint metadata. A checkpoint may pin the ABI and compiled
provider/schema weights; it must not contain a live run's queue or decoder state.

This commit pins the schema/data boundary. Compiled ledger transitions, provider
bindings and learned-policy execution are separate milestones and are not
asserted implemented by the presence of these field maps.

## Concrete physical map and arenas

`docs/actor_provider_map_v1.json` and `examples/actor_provider_ids.tern` pin the
numeric physical services, protocol/codec tags and byte-arena capacities.
Intent.operation remains the accepted logical operation. Service IDs select
SIGNED_SEND0, SIGNED_RECV1, TCP_CONNECT2, TCP_SEND3, TCP_RECV4, TCP_CLOSE5,
UDP_OPEN6, UDP_SEND7, UDP_RECV8, UDP_CLOSE9, FILE_OPEN10, FILE_READ11,
FILE_WRITE12, FILE_CLOSE13;14/15 are unbound. Every phase and target is selected
by the compiled provider, not inferred from logical operation by the bridge.
SIGNED_* uses an explicit existing handle. UTF8 is a codec declaration, not
permission for a host call-value conversion.

Arena0 is request TX,1 result RX,2 signed-frame scratch,3 projected text,
4 common-call bytes,5 registry bytes,6 provider scratch,7 reserved. The default
physical arenas total less than8MiB. These are hard physical bounds; UDP still
requires its smaller65507-byte protocol limit, and larger TLS/HTTP streams need
bounded chunks/pages. No response may be silently truncated to fit.

The static map does not invent peers, endpoints, live handles or running services.
Each RunContext bootstrap separately supplies and pins the approved provider,
peer/target/handle, wire-codec and physical-arena bindings, nonce and tick unit.
No slot declaration or unbound descriptor is an enabled public capability.
Connection/auth transport caches may use sender+nonce+logical ticket; the GPU
ledger still correlates each distinct physical request ID. A transport must not
memoize different physical-phase responses solely by logical ticket.

The compiled pending ledger is `examples/wire/actor_external_ledger.tern`.
Its ephemeral state is seven global cells (initialized, next request ID, four
nonce limbs, last relative tick), followed by bounded58-cell slots: status,
issue tick, admitted Intent32, and Result24. Status is free0/pending1/ready2/
cancelled3. Events are INIT0, ISSUE1, RESULT2, TICK3, CANCEL_ACTOR4 and ACK5.
An issue needs the structural ingress verdict plus a separate compiled actor
permission. The graph selects the first free slot and assigns a monotonically
increasing physical request ID. Slot reuse never reuses IDs within a run.

Replies must match every correlation cell and the selected reply arena, fit the
original reply/byte bounds, and have a receive tick between issue and deadline.
Late, duplicate, forged, cancelled and stale-epoch replies do not notify an
actor. A TICK strictly after an inclusive deadline synthesizes a correlated
transport TIMEOUT with an empty span. Cancellation invalidates both pending and
unconsumed ready records; only pending transport IDs are emitted for mechanical
cancellation. ACK is authorized by actor, epoch and request ID after projection.
An expired/ready record remains allocated until ACK; capacity exhaustion rejects
new requests instead of overwriting an outstanding span.

`examples/actor_external_pending.tern` binds sanitized ingress, compiled actor
authority, state feedback and the ledger using device kernels. Its output is
next state, admitted Intent32, accepted-result bit, per-actor ready notification,
per-slot transport cancellation IDs, error and selected slot. The actor scheduler
must consume notifications in weights; a transport completion alone never wakes
an actor. This component does not yet supply the live bridge source, bounded
reply allocator, logical-call ticket policy or protocol result projector. Those
bindings remain required for a complete external actor path.

The existing bridge bootstrap pins one protocol/version/codec tuple for each
service ID per run. A run must not silently multiplex multiple tuples through a
single service binding; that requires an explicit bridge-owner extension.
