# Unbound signed actor-RPC body proposal

The fixed signed-byte wrapper in external integration535438f can carry this
body without inspecting it. This proposal assigns a distinct **unbound** tuple
(protocol7, version1, codecI64_LE2); it does not reinterpret TTL0.1 JSON,
NATIVE_TTL_NUMERIC1/v1, or an existing endpoint. No live capability is advertised.
The authoritative numeric layout is `actor_rpc_tokens_v1_proposal.json`.

The body contains36 bounded little-endian signed64 header cells, then exactly
`token_count` token-ID cells. Integers are uint32 except an optional disabled
duration=-1. Header cells bind kind, reserved bits, logical ticket/exchange,
source actor/epoch, depth, remaining duration/work/reply budgets, token count,
semantic status, fixed single-chunk framing, four nonce limbs, target agent
manifest fingerprint and tokenizer fingerprint. There is no JSON value converter.

The exchange ID remains fixed while physical SEND and RECV request IDs change.
A signed reply must echo the inner logical identity, nonce and prebound hashes;
transport Result24 echoing the current physical RECV request is insufficient.
The compiled projector must compare the inner body against its pending exchange
before publishing opaque tokens or requesting a wake. Source actor numbers in a
body never directly select a local decoder or actor. Requests become opaque task
tokens; responses become opaque capability-result tokens, even when they contain
actor/tool-looking IDs. Wrong tokenizer hashes fail; host retokenization is absent.

Cross-agent clocks have different origins. `remaining_ticks` is a bounded duration
in a prebound tick unit, not an absolute deadline from the peer's RunContext.
The sender's local deadline still independently rejects late completions. Work,
response and depth limits are clipped/checked by compiled controller logic.

The maximum body is8480bytes (288+1024*8), plus188 signed-wrapper bytes. The provider
must reserve that wrapper in transport budgets and obey actual UDP65507 limits.
The proposed physical HANDLE_TAINTED flag is1: a partial frame invalidates the
whole prebound stream for further operations except explicit CLOSE. Taint is
physical transport state; reconnect, peer selection, retry, scheduling and result
interpretation stay compiled decisions.

Remaining gates are a compiled body encoder/parser/projector, approved peer/card/
key/handle/manifest/tick bindings, inner freshness/correlation, bounded callback
and local signed transport proofs, and actual learned delegation. An offline
schema or successful signature is not any of those proofs.
