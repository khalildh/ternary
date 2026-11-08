# Actor control as compiled trit weights

`examples/wire/actor_control.tern` builds an integer actor state transition as a
wire circuit. Every runtime decision in this transition is a trit-weight ReGLU
operation. The runner receives input wires and reads output wires; it does not
interpret `spawn`, choose a runnable actor, traverse parents, or maintain an inbox.

**Status:** native actor execution now runs end to end on Metal: compiled
framing/control, native handles/cancellation, task initialization, token storage,
reply frames, paged discovery and private model/skill contexts. The actual
next6-l8 checkpoint passed a dependent three-actor execution with all22 native
skill components loaded. Actor actions were supplied by a teacher execution tape;
calculator response tokens came from real GPU constrained readout. Learned
coordination training and evaluation remain undone.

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
| 10 | pending response: none=0, child=1, message=2, status=3, return=4, error=5, discovery=6 |
| 11, 12, 13 | pending response reference/value, length, sender |
| 14 | discovery page cursor, zero at allocation |
| 15 onward | FIFO triples: sender, token-span reference, token-span length |

Events are init=0, token=1, spawn=2, receive=3, wait=4, answer=5, cancel=6,
call=7, result=8, fail=9, yield=10, acknowledge-pending=11, feed-cache=12,
append-runtime=13, continue=14, error=15, discovery=17. Discovery takes the
compiled page count in `arg`. For spawn/answer/result,
`arg,arglen` describe the task/answer/result token span. Cancel takes a child ID in
`arg`. Call carries argument-span coordinates and a tool ID.

Init consumes an all-zero state and allocates actor 0. A token event increments
context, work, and quantum; semantic action events follow the
completed action's tokens without counting the same model output twice.
Feed-cache advances the cache position by `arglen` only after input tokens are
encoded, and refuses to advance past context length. Append-runtime accounts for
runtime-written context tokens without counting them as model work. Context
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
to choose useful actions. A second test executes the same recurrent graph through
the shared native Tern/Metal runner; prior state is fed back by a GPU copy kernel,
and the host submits an immutable event tape without reading or interpreting
actor state. The 14-event trace covers root, child, grandchild, tool wait/result,
FIFO delivery, parent wake, and a final answer, with every state cell checked.

`examples/wire/actor_parser.tern` compiles the existing `act.Parser` framing
semantics: direct text, bare actions, two-field calls, empty/oversized fields,
reserved tokens, and nested openers. State is six integer cells, input is
`[position, token]`, and outputs include field span coordinates and error codes.
It preserves token IDs and does not decode/re-encode text. A 5,000-token random
stream matches the original parser, and the native GPU reproduces the parser
graph outputs for normal and malformed traces at the real vocabulary offset
177147. JSON interpretation and numeric child-ID decoding are not done by this
framing circuit.

`tfs/actor_artifact.py` only repackages exported trits into the common native
format. `examples/actor_control_run.tern` is a generic recurrent execution driver;
its optional state-cell count also lets it execute the parser graph. It has no
action-kind, actor-status, or scheduling branches.

## Composed actor token/control graph

`examples/wire/actor_system.tern` inlines the framing circuit and controller into
one recurrent graph. Its state is the controller state followed by six parser
cells per actor. Event 16 supplies a raw model token in `arg`; the graph selects
which actor owns it, parses it, counts model work and applies a completed action.
Other events use the controller ABI directly for external completions or generic
cache/context bookkeeping.

Spawn, receive, wait and answer execute from raw model tokens entirely in the
graph. The actor's field spans point into a token arena at
`actor_id * context_capacity + field_position`. A quantum expires only after the
current token's completed action has been applied: an END on the quantum boundary
cannot move to another actor before its action runs. Each actor retains a private
parser state across scheduling changes.

In the original v1 composed graph, tools listing, JSON calls, numeric cancellation and latent
think produce explicit error 8; malformed
framing produces 100 + the parser's error code. These actions do not silently use
the Python runtime. Structured controller cancel/call/result events remain
available for checking the lower-level actor transition behavior. Compiling the
remaining adapters is required for full protocol support.

## Native actor protocol v2

V2 is explicitly separate from the legacy host JSON protocol.
`tfs/actor_v2.py` defines the original sixteen framing tokens followed by bounded
`<|act_id_i|>` and `<|act_count_i|>` blocks. Model actions are tools, spawn, receive,
wait, answer and cancel. Cancellation consumes an actor-handle token, so neither
BPE decoding nor decimal parsing is needed. Legacy CALL/ARGS and THINK remain
unsupported; existing compiled TFS skills use their own token protocols directly
in each actor context. `act.layout_of` refuses a v2 checkpoint instead of silently
running the legacy host scheduler.

`actor_system_export ... 2 PAGES` exports v2 with seven parser registers per actor.
Its additional output `state_cells + 6` clocks native skills only for ordinary
model tokens and forced native-skill replies. Actor task fields are opaque. The
native-skill force wire also freezes the actor parser, preventing skill output
that contains an actor opener from issuing an actor action. Task/mail/runtime
replay must bypass the actor parser and use the shared skill engine's
`step_enabled` clock gating.

`examples/wire/actor_reply.tern` turns pending records into token frames. Its
outputs are next state, `[enable, actor, length, error, destination]`, then ten
`[space, source_or_token, destination, length]` memory descriptors. Space 0 fills
a literal token, 1 copies the actor arena and 2 copies an immutable discovery
table. `examples/actor_memory.tern` transports those segments on GPU without
interpreting actor actions. Context overflow or an invalid/oversized span fails
before any copy; successful replies append context length and acknowledge the
pending record. KV position advances separately after decoder replay.

Frames use native handle/count tokens: child notice, message with sender and SEP,
four-count status, return, eight-bit error code, and descriptor page with a
has-more count. `descriptor_table` serializes skill descriptions offline and saves
token spans plus bounded `descriptor_pages.npy`. The compiled per-actor cursor
cycles through those pages. The runtime copies compiled table tokens; it does not
construct a tool listing. The token/frame formats are recorded in actor_v2.json.

`examples/actor_model.tern` binds a controller-selected ID to an integer decoder.
`Dec.new_actor` shares immutable packed matrices/embedding tables while allocating
private contexts, KV caches and positions. Model sampling, raw-token transport,
parser/controller evaluation and cache-completion transport stay on GPU. Choosing
the already-selected decoder descriptor currently reads its index on the host;
this mechanical binding is not yet single-buffer GPU dispatch. Tests exercise
interleaved real GPU model forward/sampling and compare private contexts against
independent integer reference decoders. Their small fixture is an architecture
check, not full-checkpoint actor evidence.

```sh
uv run pytest -q -n0 tests/test_actor_v2.py tests/test_actor_reply.py tests/test_actor_model.py
```

Native datasets require explicit v2 protocol, graph, descriptor, tokenizer and
backend provenance. The preparation API supports one combined vocabulary growth
for all native skill blocks and actor tokens, followed by export at final padded
vocabulary width. No actor checkpoint has yet been trained by this implementation.

## Complete native execution

`tfs.actor_native` compiles bootstrap, system and reply artifacts for an explicitly
prepared v2 checkpoint. Their immutable operands, descriptor/tokenizer hashes and
protocol identity are recorded in `native_actor.json`.
Offline capture/curriculum verifies normalized artifact hashes and wire-operand
hashes against that manifest before evaluating the graphs; descriptor and
tokenizer identities are checked as well.
`examples/actor_execute.tern` connects these graphs to the decoder bank and one
source-isolated `skill_session` per actor. Bootstrap descriptors write BOS and
initial task spans. The token/control graph emits a generic token-write descriptor
after its role bit; only successfully accounted model tokens enter the arena.
Reply descriptors append runtime frames, and the generic replay loop feeds every
new arena token through its selected model's KV cache before generating again.
Replay bypasses both actor and tool parsers. Last active skill constraints survive
opaque replay, preserving incomplete tool calls across scheduling changes.

```sh
uv run python -m tfs.actor_native PREPARED_STEP build/actor-native
uv run python -m tern.compiler examples/actor_native_run.tern -o build/actor_native_run
TERN_DEVICE=gpu build/actor_native_run PREPARED_STEP build/actor-native SKILL_ARTIFACTS prompt.npy run 128
```

The optional final teacher tape contains `[expected_actor, token]` rows. Actor IDs
are assertions against the compiled scheduler, not scheduling inputs. A negative
token means use actual GPU model/skill sampling at that position. The resulting
trace distinguishes supplied policy tokens from forced skill output. Without a
tape, all model choices use the GPU constrained sampler.

**Actual checkpoint result (2026-11-07):** next6-l8 `step_03973`, D768,12 layers,
V178605,8 actor slots, all22 compiled components loaded. In31 model tokens, root
spawned a child, child spawned a grandchild, both parents waited, grandchild called
native calculator12+34, and actual GPU samples4,6,DONE completed the result.
Compiled mail frames carried46 back through child to root; all three answered46.
Every token, selected actor, forced-source bit, mailbox frame and final physical
KV position was checked. Elapsed12.6555s, peak resident2,065,694,720 bytes, peak
process footprint2,685,095,368 bytes, zero swaps. Only calculator was actively
invoked in this trace; loading all components does not certify every protocol.
Evidence is under gitignored `build/skills_native_next6/actor_full_probe/`, with
`result.json`, raw native logs, trace/state/arena/position arrays and graph hashes.

The runtime still binds GPU decoder descriptors using a host index. Physical I/O
capabilities, virtual paging, eviction and any unsupported native skill backend
remain the shared runner's integration scope. The core call budget counts its
structured CALL ABI; native TFS token calls do not yet report call accounting into
that counter. Context/model-work/turn/actor/depth bounds are enforced by the actor
graphs. No legacy host JSON registry semantics are implied by native v2.

## Trace capture and coordination curriculum

`tfs.actor_capture` replays serialized actor weights using a generic sparse integer
evaluator. It reconstructs token masks from compiled write descriptors and the
native force-source trace, then requires exact state and token-arena equality
with saved native outputs. Initial tasks, runtime notices/mail/discovery and skill
forced tokens have loss0; free model tokens have loss1. This is offline data
extraction from a native execution, not a Python production actor runtime.

```sh
uv run python -m tfs.actor_capture ACTOR_ARTIFACTS RUN_PREFIX prompt.npy EVAL_OUT
uv run python -m tfs.actor_curriculum STEP ACTOR_ARTIFACTS TRAIN_OUT --tokens 100000 --valid-tokens 5000
```

The actual next6 execution captured three evaluation documents and28 supervised
tokens. This small fixture is a regression artifact. The larger curriculum uses
teacher programs with compiled actor graph execution and the complete
source-isolated native-skill specification oracle. Six families cover direct
calculator use, one-child delegation, nested delegation, empty inbox status,
cancellation and paged discovery. Arithmetic values/operators vary; every root
answer is checked. Per-actor documents include the exact compiled runtime frames,
with every forced/runtime token masked0. Exact duplicate documents are rejected
across train/valid, and final manifests check IDs, padding, masks, wide token
storage and content hashes.

Curriculum provenance says `offline-wire-and-composite-spec`, distinct from actual
native GPU traces. This initial actor corpus coordinates calculator use; the
separate nonactor corpus trains the other native skill protocols. No GPU actor
training or learned coordination score is claimed.

```sh
mkdir -p build/actor-system
uv run python -m tern examples/wire/actor_system_export.tern build/actor-system 3 2 177147 1
uv run pytest -q -n0 tests/test_actor_system.py
```

The composed test uses quantum 1 with a child, a waiting parent, and interleaved
answer framing. It compares every output/state cell against composition of the
original host framing parser and the independent integer controller reference.
The native Metal run feeds the whole state back on-device; the host does not
parse actions, pick actors, or interpret mailbox state. The model token tape is
an execution test input, not a claim of learned model coordination.

## Preparing the actual model and data

`act.prepare` now uses `tfs/checkpoint.py` to grow grouped-head and trit-embedding
checkpoints. It keeps the logical 16-token action block separate from extra
padding required to complete a new output group. `padding.npy` identifies those
rows, and the reference actor policy suppresses them even with protocol masking
disabled. Native grouped sampling must enforce the same exclusion.

Actor training/evaluation writers use `tfs/data.py`, preserving IDs above 65535
and widening existing splits together to uint32. Evaluation remains in its own
directory and cannot be consumed as training data. These changes prepare the data
path; they do not create a production dataset or train any checkpoint.
