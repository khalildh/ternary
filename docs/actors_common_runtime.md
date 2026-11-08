# Experimental full-object common runtime

PR333 adds an opt-in native assembly for the separately versioned
`fs64-common-v1` definitions and the legacy exact-integer calculator definition.
The default actor constructor still has `common_bound=0`. This assembly has not
yet passed its combined native proof, enables no serving profile, and does not
establish learned actor decisions or generated CALL availability.

`actor_common_program.tern` connects controller-captured ABI3 descriptors to
private ByteLevel expansion, strict JSON/schema circuits, typed replay adapters,
the existing global call ledger, Session2, protected result projection and the
original actor's TOOLWAIT continuation. Backend TOKEN/SPAN/WAIT operations retain
the accepted ticket and do not charge another native opener. Application
projection closes that ticket before any history retirement or result delivery.
The publication graph validates the original actor/epoch/capability/operation/
ticket, settled retirement and protected result slice; current runnable selection
does not replace the suspended subject.

The component probe supplies a root action tape and ordinary peer prose while
the compiled controller selects runnable actor IDs. It acknowledges materialized
token-buffer spans; it loads no transformer, KV cache or latent module. It tests
publication while the other actor is selected and compares the other actor's
complete private Session2 and common state, Core slot and protected result slice.
These supplied controls prove execution mechanics only. The frozen native10
allowlist remains intact; Find and providers remain unavailable. Loading all23
components does not advertise all23 capabilities.

Offline preparation uses Python because it reuses tokenizer/artifact exporters
and spawns the native compiler. Runtime parsing, value conversion, admission,
replay, source ownership, accounting and projection execute Tern circuits. The
preparer refuses stale wire ABIs and records source/checkpoint/artifact pins.
`with_audit` adds mechanical input/output copies before overwritten commands;
the verifier independently evaluates the serialized trit operands, checks their
recurrent chains and exact byte spans, and compares complete opaque reply tokens
with independent FS/calculator expectations.

The first queued proof contains three fresh component processes:

- FS write/read/list/delete, stable-definition-ID alias, UTF8, NUL, quotes,
  backslashes and literal actor/native control marker text.
- Empty write/read, `not_found` despite native OK, and calculator12+34→46.
- Unknown definition, invalid argument type, operand range and unsupported
  NAME/ARGS framing: one charged closed denial with no backend micro-op.

A separately selected `history` fixture stages two512-byte writes, actual
history exhaustion, permanent FS retirement/charged denial, and unaffected
calculator progress. It must receive its own bounded execution slot; it is not
silently included in the initial proof or certified before execution. Deadline,
actor cancellation and stale completion still need combined runtime cases.

Preparation and execution require separate exclusive leases. The staging entry
is `scripts/research_actors/run_common_program_guard.py stage OUT SOURCE_SHA
PROBE_SHA -`; GPU execution uses `gpu OUT SOURCE_SHA PROBE_SHA STAGING_SHA CASE...`.
The guard requires fresh evidence paths, exact queued pins, a90-second whole-tree
deadline, strict25% free-memory floor and3GiB/6GiB process-tree RSS limits. Native
children inherit the owned process group; terminal/interrupt cleanup records
leftover descendants. Full hashing/export/native compilation occurs only inside
the staging lease. Independent certification is a separate CPU step.

Remaining integration includes backend/model arbitration, lazy per-actor
context lifecycle, an explicitly versioned sampler/action mask, actual full-model
execution and pinned held-out learned coordination. Common calls remain
unadvertised until those bindings and their tests are complete.
