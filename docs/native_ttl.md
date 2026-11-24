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
`request(..., nonce=[four run-nonce uint32 limbs], ticket_id=uint32, deadline_ms=...)` keeps the logical ticket
separate from the physical envelope ID. `retry(request)` creates a fresh envelope
while retaining all semantic fields, budgets, deadline and package identity.
At most 64 live tickets and four physical requests per ticket are retained in
the process. A matching logical intent reuses the original successful execution;
changing its intent under the same run nonce and ticket ID fails. One run nonce
may own multiple distinct ticket IDs. Signed receipts explicitly call
this layer `typed-rpc-host-transport`. This cache neither persists across restart
nor proves the compiled actor's exactly-once retry behavior. The final actor
Intent[32]/Result[24] ABI and ledger pin remain Stage 1 dependencies.
Transport TLS, host signatures/identity, native token execution and actor-local
mailboxes are separate mechanisms. TTL L0 enforcement is `none` for this host
bridge; the extension separately describes exact compiled skill execution.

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

CPU verification: `TERN_NO_GPU=1 TERN_DEVICE=cpu uv run pytest -q -n0 tests/test_native_ttl.py` exercises signed
RPC, complete-request idempotency, corruption/version/identity/budget failures,
quotation, artifact tampering, package binding, and protected lexical graphs
through interpreter simulation. These are fixtures;
they do not certify Metal, sampled policy coordination or internet transport.

Explicit compiled `launch` requires Metal even with `TERN_DEVICE=cpu`.
`NativeRunner` therefore rejects CPU mode and `TERN_NO_GPU=1`; the native replay
test also requires `TERN_NATIVE_TTL_GPU=1` after the operator grants a GPU slot.
The initial development run incorrectly called a compiled run CPU evidence.
That observation is withdrawn as CPU evidence and is not a certification receipt.
The current bounded check reports eleven passed and one explicit Metal test skip.
The integration coordinator also exercised the explicit Metal test on integration
commit `8b49a7e`: one passed in 4.78 seconds, minimum free memory 65 percent,
84.6 MB peak process footprint and no swaps. This is positive evidence for those
tiny calc/sort and protected projection vectors only; it is not full-model,
package-serving, learned delegation or network evidence. No further GPU slot is
implied by that receipt.
For future authorized native checks, `TERN_NATIVE_TTL_RECEIPT_OUT=/path/receipt.json`
enables durable receipt emission after the native test's assertions pass. It
retains the complete descriptor (including executable/circuit/projection pins),
exact input/raw/projected token vectors, expected results, backend and verifier
source hash. Its explicit-vector scope does not establish full-model, package,
network or learned-agent behavior. No additional GPU run is needed to add this
optional logging interface.

The optional `package_id` service argument binds the finalized package and
descriptor together in a separate signed `dev.ternary/package/v1` card extension,
avoiding a circular package/content hash. Requests and replies retain those IDs.
Without it the service remains a provisional fixture with no complete-package
claim. A changed checkpoint requires a new descriptor, package and signed card.

The stable external schema target is
`7e5bb3bad20db560170289a8f89761ee4bc7632d2f4a0c3f32684fbc6f6d4555`
(Stage 1 `docs/actor_external_abi_v1.json`, Intent32/Result24).
`verify_external_abi_manifest()` verifies that exact canonical schema offline.
The capability records it as `external_actor_target_abi_sha256`, while live
`external_actor_abi_sha256` remains null and binding remains pending. A bridge
must consume compiled-ingress-admitted bounded fields and raw byte spans; it
must not read or narrow unchecked int64 cells. Relative run ticks, source
role/owner, actor epoch, peer/handle and protocol/codec correlation stay owned by
the compiled controller. Bootstrap numeric protocol/codec mappings and compiled
ledger/suspend/wake/projector bindings are separate required integration work.

## Guarded Session2 opt-in

The version 2 descriptor, authenticated permission input, and full-model provider replay are described in [native_abi2_provider.md](native_abi2_provider.md). Existing version 1 defaults remain unchanged.
