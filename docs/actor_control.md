# Actor control as compiled trit weights

`examples/wire/actor_control.tern` builds an integer actor state transition as a
wire circuit. Every runtime decision in this transition is a trit-weight ReGLU
operation. The runner receives input wires and reads output wires; it does not
interpret `spawn`, choose a runnable actor, traverse parents, or maintain an inbox.

**Status:** the controller core is implemented and differentially checked. It
consumes structured integer events. The full action-token parser, registry/JSON
handling, BPE/token conversion, GPU decoder connection, and real-checkpoint
training are separate integration work. This is not yet a complete actor model
or a learned coordination result.

## ABI 1

The graph has no attention heads: a bounded actor table is explicitly fed back as
next state. An actor slot owns a decoder/cache descriptor; payload references
address token spans in separately allocated device memory. Payload text and model
weights are not copied into the controller's wires.

All values are integers. Actor counts, event IDs, context positions and span
lengths must fit their configured bounds; span references are nonnegative offsets
below 2^31. The graph is built once for a given `Config`, independent of task
contents. Actor IDs are allocated monotonically, so a parent has a lower ID than
its descendants.

Inputs are the state followed by `[event, actor, arg, arglen, tool]`. Outputs are
next state followed by `[error, dispatch, actor, arg, arglen, tool]`.

The first eight state cells are:

| offset | value |
|---|---|
| 0 | allocated actor slots, including root |
| 1 | selected runnable actor, or -1 |
| 2 | committed model-work count |
| 3 | dispatched tool-call count |
| 4 | scheduling turns |
| 5 | run result: 0 ongoing, 1 answered, 2 budget, 3 failed, 4 deadlock |
| 6 | model tokens used in the selected actor's quantum |
| 7 | accepted event clock |

Each actor has `15 + 3 * inbox_capacity` cells:

| offset | value |
|---|---|
| 0 | free=0, ready=1, waiting=2, done=3, failed=4, cancelled=5, tool-wait=6 |
| 1, 2 | parent ID (-1 for root), depth |
| 3 | context length (prompt and subsequently committed tokens) |
| 4, 5 | initial task token-span reference and length |
| 6, 7 | completed answer token-span reference and length |
| 8 | inbox count |
| 9 | decoder cache position |
| 10 | pending response: none=0, child=1, message=2, status=3, tool return=4, error=5 |
| 11, 12, 13 | pending response reference/value, length, sender |
| 14 | reserved, zero at allocation |
| 15 onward | FIFO triples: sender, token-span reference, token-span length |

Events are init=0, token=1, spawn=2, receive=3, wait=4, answer=5, cancel=6,
call=7, result=8, fail=9, yield=10, acknowledge-pending=11. For spawn/answer/result,
`arg,arglen` describe the task/answer/result token span. Cancel takes a child ID in
`arg`. Call carries argument-span coordinates and a tool ID.

Init consumes an all-zero state and allocates actor 0. A token event increments
context, cache position, work, and quantum; semantic action events follow the
completed action's tokens without counting the same model output twice. Context
and work exhaustion are checked before consuming another token, so a final answer
at the exact budget boundary can complete. External result events can address a
tool-waiting actor even when no actor is runnable.

Scheduling is actor-ID round robin with a bounded token quantum. This is an
explicit scheduling contract, not a claim to reproduce the older host runtime's
ready-deque ordering. Waiting parents wake when children complete; the first
message is delivered into their pending-response fields automatically. Inbox-full
answers are dropped as in the host reference. Parent cancellation and completion
cancel live descendants. Terminal runs cancel remaining live slots and are fixed
points under further events.

Dispatch is model=1, tool=2, finished=3, idle=4. The circuit supplies the actor/tool
and payload coordinates. The execution engine performs the requested model or
skill computation. It must not reimplement the event transition. Pending response
fields are data for the protocol circuit to materialize, not an invitation to
format or interpret them in Python.

## Export and checks

```sh
mkdir -p build/actor-control
uv run python -m tern examples/wire/actor_control_export.tern build/actor-control
uv run pytest -q -n0 tests/test_actor_control.py
```

The exporter writes input/output maps, constant wires, sparse left/gate triples,
operation depth/output wires, limits, and versioned metadata. Each coefficient is
-1 or +1; zeros are omitted. The normalized GPU circuit loader can consume this
graph without any actor-specific callbacks.

The independent reference is `tfs/actor_ref.py`. Tests evaluate the exported graph
using only sparse integer sums and ReGLUs, then compare every state/output cell
with that reference. They cover dependent children, automatic wake and FIFO
delivery, cancellation propagation, asynchronous tool completion, terminal fixed
points, budgets, invalid events, and 1,500 randomized event transitions. This
establishes the controller circuit's behavior, not the language model's ability
to choose useful actions.
