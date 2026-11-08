# Native common-call binding follow-up

This branch starts from the merged actor foundation `3809adf`. The foundation's
full next6 supplied-action proof and independent nonzero-history parity are
preserved. This follow-up is still component work: CALL stays unbound in that
executor, and no new actor profile is advertised or trained yet.

The intended separately pinned profile initially binds canonical FS64 and
calculator common calls. The frozen local-native-v3 direct-tool allowlist stays
unchanged. Find and providers remain unavailable. Full-object JSON is the first
ingress; alternate NAME/ARGS framing remains unsupported. BPE pieces are expanded
to bytes on the GPU and parsed by the existing compiled strict parser. A host
does not parse JSON, choose a tool, convert values or schedule an actor.

`wire/actor_common_dispatch.tern` compiles TOKEN/SPAN/WAIT and consumed-terminal
arbitration into the existing trit circuit engine. Inputs are 36 int64 cells:

| Cells | Meaning |
| --- | --- |
| 0–11 | Adapter plan: kind, token, space, offset, length, cap, op, ticket, actor, epoch, error, terminal status |
| 12–13 | Actual shared Session2 force/id |
| 14–25 | Last consumed Session2 event12 |
| 26–31 | Live compiled-ledger binding: grant, ticket, cap, op, actor, epoch |
| 32 | Ticket captured alongside that consumed event |
| 33 | Actor/common outer-enable witness |
| 34–35 | Actual grant/ticket offered to native replay for the selected capability |

The first 12 outputs are kind, token, role, outer, space, offset, length,
adapter event, terminal status, error, capability and ticket. They are followed
by registry-sized grant and ticket arrays. The graph grants only the exact
bound capability; other capabilities receive grant0/ticket-1 regardless of
unrelated caller array contents. The runtime privately copies these outputs,
so later caller tensor mutations cannot change the admitted replay witness.

TOKEN emits role5/ACK, while WAIT with an actual force emits role1/POLL and the
device's forced token. A bounded FS byte SPAN emits role5 under the same ticket.
Quiet, opaque, completion and error outputs do not clock Session2. A terminal
completes WAIT only after consumption, matching capability and captured ticket,
with post-token force0. A merely upcoming forced terminal cannot finish it.
An old ticket, wrong capability or revoked actor/epoch/ticket cannot finish or
clock history. Early native ERROR/CANCEL may terminate the adapter; success
before WAIT is an invalid lifecycle rather than permission for a second call.
An adapter COMPLETE plan is independently checked against the actual consumed
terminal before publication can proceed.

`actor_common_session.tern` binds those descriptors to the unchanged shared Q
API. `queue` runs inside the caller-owned GPU batch. `execute` reads only the
bounded compiled micro-operation kind to submit TOKEN or atomic SPAN work; it
never advances the model. After an actual Q operation it copies event12 and its
ticket into a private latch. Quiet/completion/error probes preserve that latch.
Mutable binding tensors and terminal latches are private to each actor context;
the serialized dispatch artifact is shared. These APIs do not create tickets,
charge calls, close them, publish result spans or wake actors: the forthcoming
compiled actor/ledger/result wiring must do that exactly once.

Dispatch errors are local wire errors pending application-error projection:
2 bad span, 3 stale/disabled binding, 4 malformed plan, 6 false completion,
7 malformed force, 8 invalid token, 9 forced output pending before input,
10 successful native termination before WAIT. Explicit adapter errors retain
their bounded code. No transport status is interpreted by this interface.

Calculator adapter event5 now polls without advancing decimal conversion or
phase state under the exact live ticket, matching the existing FS adapter.
This lets forced native result tokens drain while the typed call program waits.

Remaining work includes shared-Session2 common ingress/ledger wiring, protected
FS/calc result projection, TOOLWAIT wake on the original actor, advertisement
and sampling-profile pins, combined adverse execution cases and actual full-model
GPU conformance. The component checks do not establish that the model learned
to choose CALL or coordinate actors.
