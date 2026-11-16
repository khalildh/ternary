# Mixed graph frontend annotations

`scripts/stage1_annotate_mixed_graph.py STEP DATA OUT` produces separate origin and
representation annotations for the bounded graph arrays. Run with
`TERN_NO_GPU=1 TERN_DEVICE=cpu PYTHONPATH=.`. It executes authoritative Python
reference specs for bind, calc, big, sort, vm, and echo in actual tool priority
order; it does not load nets, compile native kernels, run a model, or alter DATA.

The 2026-11-16 output is
`build/stage1/mixed_graph_annotations_20261116/{train,valid}`. The train and valid
sources are the H-Net worktree's `runs/graph-train-v2` and `runs/graph-valid-v2`.
All 134/31 documents and 32,322/7,588 legacy IDs passed replay. The manifests pin
all source arrays/metadata, checkpoint tokenizer/tools, annotation code and
reference code, and each output array. Repository evidence is in
`docs/verification/mixed_graph_annotations_20261116.json`.

Each output has three arrays:

- `prompt_end.npy`: int64 per document, absolute exclusive legacy index just after
  ASSISTANT3 in BOS0/USER2/payload/END4/ASSISTANT3.
- `role.npy`: int8 per legacy ID; 0 MODEL, 1 actual FORCED, 3 opaque prompt. Initial
  BOS is role0; other prompt markers and user payload are role3.
- `mode.npy`: int8 per legacy ID; 0 raw text bytes, 1 exact legacy frame. User
  payload and idle ordinary assistant prose are mode0. Chat markers, tool
  openers, all active-tool/skeleton arguments, and every forced event are mode1.

The consumer must retain the original loss mask independently. `mask=0` does
not imply FORCED: the generator intentionally gives rejected binder skeletons
zero weight, including their model-supplied controls and arguments. The bounded
train/valid arrays contain 482/114 such MODEL actions. Prompt detection must use
the chat structure, not the first positive loss weight. There are 15,169/3,664
actual forced positions and 685/160 completed forced spans respectively.

| Circuit | Openers | Request closer | Completed forced terminal |
|---|---|---|---|
| bind | 178609 | Destination's closer | ERR 178632, or destination's terminal after handoff |
| calc | 177286 | EQ 177291 | DONE 177302 / ERR 177303 |
| big | 177376 | EQ 177382 | DONE 177405 / ERR 177406 |
| sort | 177412–177419 (all eight operations) | GO 177422 | DONE 177433 / ERR 177434 |
| vm | RUN 177435 | GO 177436 | DONE 177484 / ERR 177485 |
| echo | RES 178078 | Opener immediately starts forcing | END 178079 / NONE 178080 |

Binder GO178631 transfers into the expanded destination call; it does not return
to prose. VM HALT177483 precedes result digits and DONE, so it also stays framed.
The annotator returns to idle only after a forced event is the active call's
terminal and the reference specs report no further forced token. An echo's
copied content cannot close some other owner. Invalid forced tokens, supervised
forced positions, unknown idle controls, malformed headers, and unfinished calls
fail annotation rather than silently converting to bytes. No unsupported cases
occurred in these bounded inputs.

These annotations are reference-spec evidence, not a compiled-circuit replay.
They cover these six-circuit graph tapes only; they do not establish arbitrary
quoted-control user-input behavior, filesystem, provider, or actor support. In a
live mixed frontend, opaque user bytes must remain non-executable regardless of
whether their spelling matches a control token.

## Omitting idle prose from native events

The current unretired Session2/binding_v2 package leaves semantic tool state
unchanged on ordinary MODEL prose when persistent `native.route_input[0] == -1`,
`Bind.state[0] == 0`, and no native or binder force is pending. Use persistent
owner state: `current_owner` can still describe a just-consumed terminal.

`scripts/stage1_audit_idle_prose.py PACKAGE STEP OUT.json`, run with
`TERN_NO_GPU=1`, checks the exact router, adapter, commit, Calls binding, and
ledger artifacts. The 177,130 ordinary base IDs have two relevant feature
classes. All 16 router and 32 adapter conditions leave frontend/component clocks,
binder execution/observation, ownership/force state, and reference validity
unchanged. Admission, resolution, and terminal ledger phases all emit event -1
and preserve records and budget. Source review confirms disabled frontends
preserve parser state and disabled runtime engines preserve private histories.
BOS is a deliberate exception that initializes private clocks and must remain
framed. Active tool arguments and all forced events also remain native events.

This is semantic-state equivalence, not equality of every runtime buffer. A
delivered idle event refreshes `current_owner`, one-shot events, control/source
routes, and transient grants. A consumer omitting prose must not treat the
retained terminal event as a fresh event or use stale `current_owner` as its
mode gate. Source routes are only read on owned forced events; the next admitted
call recomputes them before those events. The graph-local deny masks are static.
The audit does not prove arbitrary dynamic-mask or actor-parser equivalence;
Session2's actor-enable output would still be 1 on ordinary idle prose.

Pinned evidence: `docs/verification/idle_prose_audit_20261116.json`. No native
launch binary, GPU, model, or frozen baseline harness is involved in this audit.
