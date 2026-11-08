# Native circuit services over TTL (provisional v1)

This boundary currently offers **explicit single-circuit RPC**, not a learned
agent service. A supplied calculator/sorter call is not evidence that a model
chose to delegate. Native GPU, learned caller action/result consumption, and
two-physical-host operation remain independent acceptance gates.

`tfs.native_capability.build_descriptor(step, artifacts, binary=...)` hashes the
actual checkpoint files, inherited decoder metadata, tokenizer, schema, circuits,
composition, result projections, runtime sources and executable. Every change
requires rebuilding/reverifying the descriptor and reissuing its signed TTL card.
The `dev.ternary/native-skill/v1` card extension uses the existing TTL identity
signature, monotonic card versions, discovery and pinned peer configuration.
Only calc/sort are eligible. Merely loaded graphs have no positive evidence and
are never certified. Evidence receipts are operator assertions, not attestation;
`discover(certified=True, verifier_pins=...)` additionally requires a verifier
hash trusted by the receiver. The descriptor ABI is explicitly provisional until
Stage 1 freezes the combined model/actor interfaces.

`NativeService(keys, me, allow, transport, descriptor, runner)` supports existing
TTL Local, HTTP/TLS and socket/TLS transports. The operator signs `card_body()`;
the runtime accepts that card with `publish_card()`, and needs only its own
runtime signing key. `request(peer_card, skill, tokens, max_output=...)`,
`serve_once()` and `wait(request)` expose bounded external mechanics. There is
no Python semantic scheduler, text router or runtime Python skill implementation.
The ordinary ask body is empty; the explicit native extension is signed, bounded
by input/output/context/projection limits and the envelope byte limit, and its
full signed request hash is bound into the reply. Identical retransmissions use
the cached signed response; changed content cannot reuse a successful response.
Transport TLS, host signatures/identity, native token execution and actor-local
mailboxes are separate mechanisms. Card enforcement is labeled host-adapter.

`NativeRunner` launches the compiled `examples/native_skill_rpc.tern`, loads
only the explicitly addressed immutable skill and maintains private state.
The graph's fire bit and output wires determine every returned token and stop.
GPU mode requires a pinned executable and protected result projections.
No model weights are loaded by this explicit circuit service.

`tfs.native_result.export(step, artifacts)` freezes calc/sort result lexemes as
serialized native graphs. Tern executes them through `skill_runtime`, preserving
signed raw `tokens` and separately returning safe base `data_tokens`. Decimal
digits, minus and list separators retain their meaning; terminal markers emit
no text, errors emit `error`, and unknown tokens fail. The host copies these
arrays without parsing or rewriting them. `quoted_page()` sanitizes remote
headers/EOT/chat/control IDs before quotation; projected results retain their
numeric/list content. Raw fixture replies lacking a projection are deliberately
lossy under quotation and cannot establish meaningful learned consumption.

CPU verification: `uv run pytest -q -n0 tests/test_native_ttl.py` exercises signed
RPC, complete-request idempotency, corruption/version/identity/budget failures,
quotation, artifact tampering, and actual exported calculator/sorter circuits
and protected lexical graphs through a native CPU executable. These are fixtures;
they do not certify Metal, sampled policy coordination or internet transport.
