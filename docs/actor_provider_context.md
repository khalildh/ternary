# Native signed provider boundary, fixture profile

The new RunContext binds a provider request to the original suspended actor and
the same active logical call ledger used by the actor controller. It uses the
existing [Intent32/Result24 ABI](actor_external_abi.md) and optional
[signed result profile](actor_signed_result_v1.json). No checkpoint stores the
live physical ledger, nonces, arena bytes, receipts or handle state.

`examples/wire/actor_provider_context.tern` composes the existing physical
pending ledger and signed result circuit with four additional checks:

- ISSUE requires an allocated ABI3 TOOLWAIT actor, epoch 1, exactly one active
  logical record with the same ticket/capability/operation, and a pinned actor,
  peer, handle, service and wire tuple. An actor cannot borrow another actor's
  complete peer/handle pair. One outstanding record per actor and handle prevents
  the next operation from overwriting an unconsumed byte span.
- TX and RX spans have fixed per-actor slices. A fresh physical request ID and
  a full declared transport-byte reservation are assigned once. Reservations
  stay charged at both ticket and run level, including failed or inexact I/O.
  EXPORT rechecks live authority, deadline and quarantine immediately before
  copying a one-shot admitted frame to the transport. A compiled per-slot
  handoff witness rejects repeat exports and completions before export, and
  bounds the completion tick below by the actual export tick.
- RESULT first passes physical int64 ingress validation. Cap/op are recovered
  from the stored Intent32, never inferred from transport bytes or added to
  Result24. Correlation also checks request, actor, epoch, ticket, peer, owner,
  all four nonce limbs, wire tuple, relative ticks, protected offset and exact
  staged byte length. An invalid result cannot copy quarantined bytes or notify
  another actor.
- Lifecycle cancellation and physical ACK require the original scope. Timeout
  is inclusive at its deadline. Expiry or pending cancellation after handoff,
  and invalid or tainted signed completions, can emit a compiled close descriptor. Quarantine
  prevents any further use of that handle in the run. The transport shim never
  reconnects, retries, closes automatically, chooses another handle or wakes an
  actor.

`examples/actor_provider_run.tern` keeps these state tensors in an ephemeral
RunContext. It stages int8 bytes without text conversion, copies TX only after
compiled admission, and copies RX only after the compiled acceptance bit. A
protected delivery returns opaque bytes plus the original six-cell scope and
the stored Result24; its physical ACK prevents duplicate delivery. Physical
completion and ACK do not close a logical call or change the actor's TOOLWAIT
status. A compiled provider/application projector remains responsible for any
subsequent actor transition.

The first profile is deliberately small: `SIGNED_SEND` / `SIGNED_RECV`, explicit
`RAW / 1 / OPAQUE_BYTES`, source role COMMON_ADAPTER, one suspended operation,
no automatic retries, and one prebound stream per actor. The fixture uses the
existing numerical service and codec IDs; it neither assigns an alternate
meaning to numeric TTL nor registers a live provider. Caller-supplied immutable
profile/artifact pins are a separate deployment boundary.

`tfs.actor_signed_provider` adapts the existing prebound signed stream to the
existing byte bridge. It verifies the static handle/peer/tuple and key fingerprint
pins, then signs a separate observation bound to the bridge receipt and exact
physical request ID, logical ticket, capability, operation and nonce. Opaque
receipt metadata never controls physical dispatch. The signed flags carry
taint/count uncertainty; confirmed bytes and their exactness stay in the
observation. A signature authenticates that local transport observation, not
application success, model origin, actor wake, or general serving authority.

The focused CPU fixtures exercise actual exported trit operands, two independent
replay contexts over a local socket pair, exact opaque bytes in both directions, wrong
peer keys, forged signatures, partial frames, replay/cancellation/deadline and
budget guards, and signed receipt tampering. A separate Tern CPU device simulator
fixture starts a child with its own compiled Core and call ledger, waits for its
one-shot admitted frame, supplies a real Ed25519 verified peer completion, and
checks the actual protected bytes and one-shot ACK. Its stdin accepts only the
current physical completion; it cannot issue a request, choose an actor or ACK
an arbitrary scope. Its bridge uses the existing **fixture-only** named-copy
source rather than claiming a live native admission provider.

These tests use supplied actions and one physical machine. They establish no
ARM/Metal provider run, actual model peer, learned delegation, cross-host/WAN
behavior, compiled application result/wake, native model serving, or approved
bootstrap. Integration with the actor/model executor, registered live ports,
explicit physical close handling and a compiled application projector remain
separate work.

```sh
TERN_NO_GPU=1 TERN_DEVICE=cpu uv run --no-sync pytest -q -n0 tests/test_actor_provider_context.py
TERN_NO_GPU=1 TERN_DEVICE=cpu uv run --no-sync pytest -q -n0 tests/test_external_io_bridge.py tests/test_signed_stream.py
uv run --no-sync python -m tern.check examples/actor_provider_fixture_run.tern
```

## Resuming a pending actor

Both decoder bindings distinguish `Ready(actor)`, `Pending` and
`Stopped(status)`. A pending prepare call leaves decoder positions and
parser clocks untouched. The ABI3 `bind_provider` entry binds the physical
RunContext and application graphs to the same live core, logical ledger and
private result bank. Its `poll_prepare` method accepts an owner-supplied
bounded poll callback. The callback drains an optional one-shot admitted
intent and returns at most one raw Result24 with quarantined bytes. An empty
poll can leave the run pending. The owner receives the physical arrival,
revocation and clock receipts for explicit transport close handling.

The test application uses a separate signed body schema. Each body starts with
five little-endian uint32 values containing the logical ticket and four run
nonce limbs. The reply echoes this header and carries a comma-separated list
of canonical decimal values from 0 through 999. A compiled check rejects
stale body headers before the physical ledger can accept their bytes. A SEND
acknowledgment can free its physical slot while the actor and logical ticket
remain pending. After a correlated RECV, the application graph checks the
header again, verifies the live ticket and fits ordinary byte token IDs into
the actor's result bank. The same owner batch closes the ledger record and
submits the bound controller result. The existing reply graph frames the
result for opaque replay into the selected actor's decoder. Invalid
application bodies and transport failures use named provider errors.
Export the corresponding actor control tables with `provider_capable=True`
to include these two error names.

The signed same-host control supplies SEND and RECV plans and exercises the
Tern CPU kernel simulator. The peer uses the exported sort weights to produce
`2,5,9` from `9,2,5`. After the compiled resume and opaque reply, the scripted
caller uses the exported calculator weights to obtain `49`. The current
model runner still uses the unbound entry. Learned policy selection, a
production request producer, binding the signed numeric TTL protocol, and
cross-host or Metal execution require separate evidence.

```sh
TERN_NO_GPU=1 TERN_DEVICE=cpu uv run --no-sync python -m pytest \
  --noconftest -o addopts= -q tests/test_actor_provider_context.py \
  -k 'application or signed_sort_to_49'
```
