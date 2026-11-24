# Coherent byte text and compiled-tool events

The earlier whole-workflow adapter framed every BPE ID, including English. That
was an exact transport test but an unsuitable transfer test for the raw-byte
language model. Its planned skill continuation was cancelled. This separate
frontend preserves the byte representation during natural-language interaction.
The existing original-M5c retention harness remains frozen and unchanged.

`examples/tryte_mixed.tern` defines the codec contract. Natural user payload and
idle assistant prose are direct symbols0–255. Trusted chat markers and every
active-tool argument/control or forced result remain exact five-symbol legacy
frames. Initial BOS uses the existing conditioning-only515 alias. A literal
control spelling in user text or generated prose remains ordinary bytes; it is
never retokenized into an executable control. Exact legacy IDs are still required
at the compiled-tool boundary, including ordinary BPE IDs inside tool arguments.

At generation time, the compiled runtime determines whether prose is admissible:
the persistent next-owner cell `native.route_input[0]` must be idle and binding
state must be zero. `current_owner` cannot serve this purpose because it still
names the owner of a just-consumed terminal. The archived real VM/echo workflow
shows exactly that distinction after their terminal events. A pending compiled
force always takes precedence. An active tool or binder accepts frames, and idle
prose accepts bytes or control frames. Idle DATA frames, raw bytes inside active
tools, malformed frames and denied model controls are measured failures. No
grammar repair or supplied tool action contributes policy success.

Raw assistant bytes do not clock native tools or charge Calls. They are recorded
separately with source role, actor, native-event offset and model-symbol position.
The native trace retains exact ID, role, ownership, arbitration and ledger events.
Each case owns fresh native/binder/model state and a fresh conversation budget;
actors within one conversation must share that budget. The driver bounds both
native events and prose bytes, reporting them separately; its byte guard is eight
times the native-event budget. These are explicit resource ceilings, not a claim
that different model-token budgets are comparable.

## Data and alignment

A loss mask does not identify source provenance. Original graph training masks
entire rejected model-written binder skeletons to zero. The reference annotation
pass independently determines MODEL/FORCED roles and active-tool/text modes, and
uses explicit BOS0/USER2/text/END4/ASSISTANT3 boundaries. It preserves all original
loss weights, including zero-weight model actions. See
[the annotation contract](skill_mixed_graph_annotations.md).

`examples/tryte_hnet_mixed_data.tern` converts those pinned annotations, preserving
every legacy ID, loss mask and offset correspondence. Raw text expands to exact
token byte pieces; tool and forced positions expand to exact ID frames. An
independent offline checker verifies every output symbol, label and byte flag.
The existing shifted frozen-teacher alignment consumes these variable-length
offsets unchanged. Teacher targets remain losses only and never choose runtime
boundaries or replace the student's input.

The bounded134-document training conversion contains32,322 original IDs,
145,991 model symbols,37,056 raw text bytes and15,169 actual forced events. The
31-document validation conversion contains7,588 IDs,34,238 symbols,8,143 raw text
bytes and3,664 actual forced events. Both preserve zero-weight assistant actions
separately from force provenance. These are data correctness measurements, not
trained mixed-frontend quality results.

For the separate20-case prompt-only filesystem/binding corpus, preprocessing adds
mixed symbol arrays and explicit prompt endpoints in a new directory. The four
original legacy arrays, cases and corpus manifest remain byte-identical, so the
existing structured scorer can verify it against the original held-out corpus.
Neither conversion nor the model driver reads gold assistant actions as input.

CPU interpreter/native codec tests cover literal control spellings, raw-byte
mode rejection inside tools, exact frame IDs and private interleaved parsers.
Every train/validation token has passed independent conversion auditing. The mixed
whole-workflow driver compiles, but real compiled-runtime transition checks,
aligned skill adaptation, model-selected quality and final matched serving
measurements remain pending. Earlier framed-legacy results remain labelled as
such; they are not silently reused as mixed-frontend evidence.
