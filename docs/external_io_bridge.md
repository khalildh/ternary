# Post-ingress mechanical byte bridge

`tfs.external_io_bridge.ExternalIOBridge` is the next binding seam for the
external actor ABI target `7e5bb3bad20db560170289a8f89761ee4bc7632d2f4a0c3f32684fbc6f6d4555`.
It is separate from `NativeService` and its one-call RPC transport cache. It has
no logical-ticket cache, provider phase machine, actor scheduler, token formatter
or semantic call-value converter.

The bridge loads the exact pinned schema and a separately pinned run bootstrap.
Each configured `service_id` binds one callback. Bootstrap version1 permits one
protocol/version/codec tuple and byte bounds per service. Explicit bootstrap
version2 permits several pinned tuples for that same service; the complete
`(service_id, wire_protocol_id, wire_protocol_version, payload_codec_id)` selects
its bounds. Duplicate tuples, mixed tuple fragments and a changed mechanical
verb under the same service are rejected before I/O. Version1 never silently
acquires version2 behavior. This selects a mechanical operation such as TCP_CONNECT/SEND/RECV/
CLOSE. `Intent.operation` remains the accepted logical operation and never
selects a mechanical phase. Different services and target handles under one
ticket are valid; compiled provider weights choose them.

The input port is `source.take_admitted()`. It must return a named copy produced
after native int64 ingress and compiled structural admission. The bridge does
not accept raw arrays or narrow int64 values. The supplied
`CallbackFixtureSource` exercises this port's shape using ordinary already
bounded Python scalars and always emits `fixture-callback` evidence. It cannot
claim native admission or learned actions. A real native source remains pending
the Stage 1 RunContext copy/export interface.

The required arena interface is:

- `read_admitted(fields, admission_sha256) -> bytes`: copy the admitted input span.
- `write_reply(space, limit, bytes, source_owner, admission_sha256) -> {space, byte_offset, byte_length}`:
  copy into the controller-selected reply space with the same owner; only the
  RunContext byte allocator chooses the offset.
- `relative_tick() -> bounded run tick`: no absolute-time-to-Tern conversion.

Callbacks receive only opaque target/peer handles, actor/owner identity for I/O
ownership, bytes, byte limits, the admitted `deadline_tick` and the observed
`dispatch_tick`. A driver can bound physical I/O using those ticks and the run's
separately pinned tick unit. It cannot rewrite the deadline or grant actor
timeout/wake authority. Both dispatch and completion clocks must be bounded
uint32 run ticks. They return `MechanicalCompletion` with a
transport-only status, raw bytes, measured transport-byte count and optional
opaque connection/evidence handle. A transport OK response containing HTTP404
stays transport OK; compiled projectors interpret application/protocol semantics.
A callback must return an explicit completion for expected I/O failures. A
callback exception is a driver fault, not invented byte accounting or an actor
wake event.
An error, timeout, cancellation, denial or over-limit completion can report zero
bytes when none of its input payload was sent. Partial failures retain their
actual transport count, which must still include all returned bytes and stay
inside the admitted byte budget. Successful completion accounts for the full
input and returned payload. Input reservation bounds and actual failure traffic
are therefore distinct; failures do not invent a successful full send.

`sink.submit_result(named_result24, receipt)` receives the correlated identity,
four separate uint32 nonce limbs, copied result span and transport metadata.
It must run native ingress and the compiled pending-ledger/correlation check
before wake or model-visible projection. The bridge publishing a result does
not establish either check. Actor epoch, cancellation, deadlines, ticket charges,
source ownership enforcement and quotation remain compiled-controller work.

Receipts retain full intent/result fields, bootstrap version, dispatch tick, bootstrap/provider/ingress pins,
admission reference, byte hashes and transport-byte count. Callback receipts
explicitly set learned delegation, compiled actor correlation and actor wake to
false. Run bootstrap, queues, handles, live arenas and receipts are ephemeral
run state; only static ABI/provider/ingress assets belong in learned packages.

The frozen schema in `tests/fixtures/native_external_abi_v1.json` is an exact fixture
of Stage 1's authoritative manifest, checked by its canonical hash rather than
an independently invented field map. CPU callback tests exercise phase changes,
opaque handles, ownership/correlation copying, transport/application distinction,
malformed admission, pins/codecs, bounds and invalid completions. Numeric mapping,
real arena/source/sink bindings and native model-agent execution are pending.
