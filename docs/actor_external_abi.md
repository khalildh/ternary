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
