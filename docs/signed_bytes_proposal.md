# Opaque signed byte framing: proposal1

Status: offline proposal and reference vectors only. No live callback, endpoint,
protocol ID, version or payload-codec allocation is enabled by this change.
The actor owner must assign a distinct wire tuple and pin the existing numeric
body format before integration. `NATIVE_TTL_NUMERIC` ID1/version1 and all older
codec behavior remain unchanged.

The existing [TTL0.1 specification](ttl_spec.md#3-wire-envelopes) describes JSON
envelopes: canonicalization, its own signature domain, and length-prefixed JSON
socket frames. `examples/wire/msg_net.tern` describes local token-level calls.
The actor provider map pins numeric protocol/codec IDs but does not itself
specify an external numeric body byte layout. This proposal does not turn that
name into JSON or invent the missing body layout. Its new wrapper carries an
opaque body produced and parsed by separately pinned compiled components.

## Fixed wrapper

All integer header fields are unsigned big-endian. The header is 124 bytes:

| Offset | Bytes | Field |
| --- | --- | --- |
| 0 | 8 | magic ASCII `TNSIG001` |
| 8 | 2 | framing version 1 |
| 10 | 2 | exact header length 124 |
| 12 | 4 | assigned wire protocol ID |
| 16 | 4 | assigned wire protocol version |
| 20 | 4 | assigned payload codec ID |
| 24 | 4 | unsigned body byte length |
| 28 | 32 | SHA-256 of raw Ed25519 sender public key |
| 60 | 32 | SHA-256 of raw Ed25519 recipient public key |
| 92 | 32 | pinned compiled body-schema SHA-256 |

The frame is `header || exact_body || signature64`. The existing Ed25519 library
signs `ASCII("Tern native signed bytes v1\n") || header || exact_body`.
The recipient verifies with the sender key already bound to the selected peer
handle. It compares the entire wire tuple, body schema and both key fingerprints
with that handle's pinned configuration. No key lookup, discovery, refresh or
target selection comes from the frame. The bootstrap must identify the peer and
signed card to which that key belongs, rather than treating a key fingerprint as
an independently discovered agent.

The frame limit is 65,536 bytes including its 188-byte wrapper, leaving at most
65,348 body bytes. Exact lengths are required: trailing bytes, concatenated frames,
unknown header sizes/versions, oversized bodies and incomplete signatures are
rejected. A receiver additionally enforces the admitted reply-body limit.
There is no implicit chunking or truncation. A compiled provider needing larger
messages must explicitly choose a bounded paging protocol.

The signing domain differs from TTL0.1 envelope/card domains. These frames are
not TTL0.1 JSON envelopes and cannot be submitted to an existing `/ttl/v0.1`
endpoint or its `ttl/0.1` socket binding. A separately versioned native endpoint
and explicit bootstrap profile are required. Proposed TLS ALPN is
`tern-signed-bytes/1`; it is not yet assigned or enabled.

## Mechanical operation contract

SIGNED_SEND receives the exact unsigned body selected by compiled provider
weights. Its prebound key adds only this header/signature. SIGNED_RECV removes
only a complete verified wrapper and returns exactly the original body bytes.
Neither operation parses TTL fields, chooses a capability, converts token IDs,
selects an actor, infers a phase or changes a logical ticket.

Each admitted operation uses an existing explicitly selected peer handle.
Creating/authenticating a link belongs to approved bootstrap or an explicit
compiled-selected open operation. A callback must not invoke the existing
`SocketTransport.send()` convenience path: it may connect, reuse or retry behind
the compiled provider's back. No automatic reconnect, whole-frame retransmit,
reply polling or application retry belongs in these callbacks. Completing a
short OS read/write is part of one bounded operation; already transferred bytes
are never resent as a hidden retry.

Deadline and dispatch ticks come from the admitted request and the run clock.
The pinned tick unit determines the remaining physical wait. Timeouts/errors
return no unsigned body. A partially transferred frame taints its selected
handle; the proposed failure behavior is to refuse further signed operations
until the compiled provider explicitly closes it. There is no implicit reopen
or reassignment. This taint behavior still needs review with the handle owner.

The compiled provider reserves wrapper bytes too: a send of `N` body bytes needs at
least `N + 188` transport bytes. On receive, `reply_byte_limit` bounds unsigned body
bytes while transport accounting includes the signed wrapper. Counts are bytes
transferred through the application socket interface. Host TLS record framing,
handshake and TCP overhead are separate measurements, not silently included.
Partial failures report actual progress, possibly zero. The bridge's explicit
error-completion accounting supports that without fabricating a complete send.

The host signs/verifies bytes; compiled body parsers/projectors still own TTL
semantics, inner sender/recipient claims, freshness/replay, nonce/ticket/physical
request correlation, budgets, retries and result quotation. A cryptographically
valid duplicate remains valid at this layer. It must not bypass the compiled
ledger. Verified bodies enter its ordinary opaque-result path; signature success
does not wake an actor or create model-origin control tokens.

If bootstrap supplies TLS, TLS handshakes, encryption and socket delivery are
host services. The wrapper does not claim those operations occur in weights.
The host's key store and live handles are ephemeral capabilities, never model
checkpoint tensors or donor assets.

## Concrete review artifacts and remaining bindings

`tfs/signed_bytes.py` implements encode/verify and a wrapper-header length/pin
check. The header check alone verifies neither a signature nor a body. Its public-key
arguments must come from the future pinned bootstrap, not frame claims.
`tests/fixtures/signed_bytes_proposal_v1.json` provides an exact frame and digest
using deliberately unassigned fixture wire values 101/7/9 and public test keys.
Tests cover byte preservation including NUL/invalid UTF8/control-looking text,
mutation, wrong keys/direction/schema/tuple, old signing domains, limits and
repeated frames. These are cryptographic framing tests, not native, networking,
learned-delegation or independent security-audit evidence.

`tfs/signed_stream.py` adds an **unregistered physical driver**, not a live
capability or protocol binding. `PreboundSignedStream` receives an already-open,
exclusively owned socket/TLS stream, exact profile, fixed local private/peer
public keys, target/peer descriptors, explicit send/receive service IDs, maximum
body length and pinned run-clock/tick unit. `send(MechanicalRequest)` and
`receive(MechanicalRequest)` compare those exact fields, including the admitted
wire tuple passed through the bridge. There is no connection factory, handshake,
discovery, profile selection from body bytes, actor lookup or automatic retry.
An already authenticated TLS handle must be supplied by approved bootstrap;
the driver does not authenticate that bootstrap itself.

Each call transfers one signed frame. Short OS reads/writes complete only the
remaining portion within the original operation deadline; they never restart a
frame or refresh its deadline. Receive checks wrapper/header pins and admitted
lengths before reading the body and releases bytes only after full signature
verification. A malformed/incomplete frame or I/O exception taints the stream.
Later operations fail without I/O until explicit owner/compiled-selected
`close()`. Concurrent calls fail as busy rather than entering a host work queue.
Cryptographically valid duplicates remain ordinary opaque bodies for the
compiled replay ledger; this driver cannot admit a request or wake an actor.

The returned `Transfer` contains `status`, `payload`, `confirmed_bytes`,
`byte_count_exact` and `handle_tainted`. Successful counts include all 188 wrapper
bytes through the application stream API. TLS record/handshake/TCP overhead is
not measured. An OS/SSL I/O exception may hide partial progress: the receipt keeps
the bytes confirmed by completed API calls, sets `byte_count_exact=false` and
taints the handle. These are neither exact wire-cost measurements nor an implicit
refund of the originally reserved operation budget. **There is no conversion to
`MechanicalCompletion`/Result24 or callback registration.** The handle owner must
review and version how uncertainty and taint reach compiled control before live
use; this implementation assigns no new ABI flags.

`tests/test_signed_stream.py` exercises actual local socketpair short-I/O
roundtrips and a separately bootstrapped loopback TCP/TLS1.3 connection with both
fixture certificates and exact peer-key checks. The latter uses deliberately
unassigned ALPN `tern-unbound-stream-fixture/1`. These are same-process transport
fixtures, not two native model agents or an assigned service. Additional cases
cover profile/handle mismatch, wrapper-inclusive budgets, corruption, partial
failure/uncertain accounting, no reuse before explicit close and a stalled run
clock that cannot refresh the first physical deadline.

Before live integration, the actor/body owner must supply the exact numeric
body schema and compiled parser/projector pins, assign a distinct wire tuple,
and approve endpoint/peer/key/handle/tick bindings and partial-frame behavior.
Native body conformance, one-attempt callbacks, authentic local TLS transport,
compiled correlation/quotation and the learned model workflow still need their
separate execution receipts. The proposed wrapper does not enable those gates.
