# Unbound signed actor-RPC body proposal

Revision2 resolves identity/replay/restart rules from review. The tuple remains
**unbound** protocol7/version1/codecI64_LE2. It covers remote inference task,
result and cancellation; it assigns no mailbox get/list/put semantics, endpoint
or live peer. Existing TTL0.1 JSON and NATIVE_TTL_NUMERIC1/v1 remain unchanged.
The earlier5eacf7… proposal was never live and is superseded by this revision.
The authoritative layout/rules are `actor_rpc_tokens_v1_proposal.json`.

The body is40 bounded little-endian signed64 header cells, then exactly N token
cells:320+8N bytes. All cells must be uint32 **before** any40-trit/host narrowing;
only a REQUEST's disabled duration may be-1. Reserved=0, chunk_index=0 and
chunk_count=1. REQUEST requires positive work/reply/token/depth budgets and a
positive duration or-1. Responses zero depth/duration/work/reply-budget fields.
OK may return0..original reply-limit tokens; ERROR/CANCELLED responses and CANCEL
carry no tokens. ERROR maps to a protected generic remote error, not model text.

`callee_package_id[0..7]` is the validated `package_id` from the existing
`crowd.agent_package` contract: SHA256 of canonical complete package-manifest JSON
excluding only its own package_id. Canonical bytes use sorted keys, compact
comma/colon separators, UTF8/ensure_ascii=false, no NaN/floats and browser-safe
contract integers. It is neither a raw manifest-file SHA nor capability descriptor
ID. REQUEST, RESPONSE and CANCEL bind the SAME callee package. Sender serving
version belongs in authenticated peer/bootstrap metadata. A package rejected by
its state/asset ABI (including currently unsupported latent packaging) cannot
become admissible by naming its hash here.

The tokenizer pin is raw tokenizer.json file SHA256. Each digest is decoded to
32raw bytes; limb i is the little-endian uint32 of bytes[4i:4i+4], stored in an
int64 cell with zero high32 bits. All token IDs must be below the pinned callee
vocabulary; caller and callee tokenizer hashes must match. There is no host
retokenizer. Requests enter opaque ACTOR_TASK and responses CAPABILITY_RESULT,
so actor/tool/THINK-looking token IDs cannot execute as model-origin controls.

The logical exchange ID persists across physical SEND/RECV/retry request IDs.
The replay key is authenticated sender key fingerprint + receiver-session nonce4
+ originating run nonce4 + source actor/epoch + ticket/exchange. Body actor labels
are for correlation, never direct selection of a receiver's decoder. The immutable
intent fingerprint is SHA256 of the ENTIRE canonical REQUEST body. Retries must
be byte-identical, including remaining_ticks, task and all caps. A different body
under an existing key is exchange_conflict; it cannot alter the original actor,
result, caps or deadline. A cancellation-only tombstone has no request fingerprint and never binds a
later REQUEST; cancellation wins without creating an inference. Receiver lease
is fixed at FIRST valid request admission;
no duplicate extends it. The sender still independently enforces its local deadline.

An active duplicate creates no actor/model work. A completed duplicate may replay
its exact retained response; if result bytes were retired, return an empty ERROR,
never fresh inference. A CANCEL before REQUEST installs a cancellation tombstone
without an actor. An active cancellation is applied by compiled actor control,
including descendants/pending requests; late completions are dropped. First
terminal outcome wins: cancellation after completion leaves the completed result
(or expired-result ERROR) intact. Repeated cancellation is idempotent. Replay
keys/fingerprints/tombstones last for the WHOLE receiver session; bounded ledger
exhaustion rejects new exchanges rather than evicting keys and admitting replays.

Every receiver restart creates a fresh unpredictable nonce4 through approved
bootstrap. The compiled receiver compares its device RunContext nonce before
ledger admission. Renewed bootstrap is required to send to the new session; old
frames fail. No durable exactly-once guarantee across explicit new exchanges is
claimed. remaining_ticks is a duration in the prebound tick unit, not another
RunContext's absolute clock; duplicate traffic cannot refresh that local lease.

The maximum body is8512bytes, plus188 signed-wrapper bytes (8700 total). Provider
Intent.reply_byte_limit reserves the FULL unsigned reply body, including320-byte
header, while transport budget also reserves188 wrapper bytes. Actual service
and UDP65507 limits still apply. Proposed HANDLE_TAINTED flag1 marks a partial
frame's whole bound stream unusable except explicit compiled CLOSE. No automatic
reconnect, peer choice, body converter, retry, scheduling or wake is added.

`tests/fixtures/actor_rpc_tokens_v1_vectors.json` contains exact REQUEST, OK, ERROR,
CANCELLED_RESPONSE and CANCEL cells/tokens/LE bytes/SHA256. Package/tokenizer pins
are deliberately synthetic conformance identities, not admitted live assets.
Native compiled encoder/parser/replay-ledger/projector, approved package/peer/key/
handle/session/tick bootstrap, local signed transport and learned-delegation
proofs remain required before any binding or advertisement.
