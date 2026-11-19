# Current M5c Session2 and binding extension

`scripts/stage1_current_package.py CHECKPOINT SOURCE OUTPUT` exports every component
in the checkpoint's exact metadata order, one graph at a time. `SOURCE/tools.json`
must equal the checkpoint schema, including vocabulary and all 24 components.
The explicit source resolves M5c's stale borrowed-weight pointer without changing
the checkpoint. Source-file and normalized-artifact hashes are retained. Canonical
FS64 is a separately identified compiled replacement, with the real tokenizer's
byte tables. The base Session2 masks all unbound actor/provider/control namespaces.

The registry appends `bind` at slot 18; the previous 18 slots retain their IDs.
Presence does not enable a native frontend: the base Session2 still disables bind.
The separate `binding/` extension implements its lifecycle in
`examples/skill_bind_session.tern`. It reuses the checkpoint's original binder
circuit and actual Session2 destination circuits. It does not implement arithmetic,
sorting, reference resolution, or filesystem semantics in host code.

The wrapper accepts an explicit conversation boundary through `user_begin`, then
`user_token` for opaque payload tokens, and `user_end`. Only digit/value features
remain active in payload observation; raw USER, END, BIND, references, and result
markers cannot execute or alter the trusted boundaries. Boundaries are supplied
by the conversation owner, not recognized from untrusted text. Tokens use the
original binder's digit alphabets; this is not a new text-to-number parser.

A model BIND begins a skeleton. Its model-written destination opener obtains the
normal global Calls admission and ticket, but the destination does not consume
skeleton arguments. The compiled binder emits GO and the exact expanded call.
The wrapper checks its forced token, actor and epoch and passes the expansion
through the existing role-5 adapter with that same ticket. The destination then
owns its normal forced result and consumed-terminal completion. Bind expansion
does not charge a second logical call. A bad reference produces bind ERR and a
failed destination terminal. Budget denial prevents execution. Opaque insertions
preserve both the binder's history and retained force output.

All mutable histories, force state, skeleton state, native histories, and canonical
FS state are fresh in `new_context`; immutable graph arrays are shared. A shared
Calls ledger retains the caller's global budget and actor/epoch records. This is
context isolation, not proof of model-controlled actor spawning or provider I/O.

The interface is:

- `create(Q.Session, extension_directory, actor, epoch)` and
  `new_context(parent, actor, epoch)`.
- `user_begin`, `user_token`, `user_end` for explicit opaque user observation.
- `feed_native_event(session, calls, token[1], role[1], outer[1])` for a complete
  legacy event. The caller must consume exact forced outputs before proposing
  another model token, as for ordinary Session2.
- `forced(session)` / `session.control` for the composed force and deny masks.
  `session.native`, `session.event`, and `session.state` expose conformance traces.

Supported binding destinations are calc, big, spell, sort and VM. Prior-result
operand observation is restricted to these admitted deterministic protocols.
FS, echo, provider and opaque output operands are not observed by this extension.
An admitted result from an unsupported source invalidates latest-result and
call-index references. A later supported result restores latest-result references;
call-index references remain invalid until a trusted new-user boundary because
intervening unsupported results would otherwise shift their ordinals. A rejected
reference fails its destination ticket with adapter error 107 before replay.
This is deliberately conservative: it never silently substitutes an older result.
The binder's existing fixed history/reference/skeleton limits still apply.
Provider-backed ask/msg/web/DNS, text helpers, wire.execute, actor dispatch, and
latent control are not enabled by this package. Keeping their artifacts does not
claim invocation coverage. Model-selected workflow accuracy is a separate test
from supplied-action native conformance.

Current native evidence is pinned in
`docs/verification/session2_current24_binding_20261116.json`:
83 binding workflow positions, 104 combined calculator/filesystem/isolation/stale
reference positions, and 218 isolated canonical-FS positions all match independent
expected tokens or all 21 reference trace columns. The exact final binding profile
is version 2. The older version 1 extension is retained as a historical artifact;
it must not be used for workflows mixing supported and unsupported result sources.
The current package keeps all 24 raw component identities and separately identifies
the FS replacement and binder permission/ownership extensions.

Device-label correction: the original report incorrectly called these native
probe runs CPU-only because their environment set `TERN_DEVICE=cpu`. Explicit
native `launch` still requires Metal; that variable selects tensor backends and
batching, not a CPU implementation of GPU kernels. The 83/104/218-position
results are native Metal conformance. No dispatch telemetry was captured. Future
CPU-only gold checks must set `TERN_NO_GPU=1` and use the interpreter or the
offline exact integer evaluator. The original CPU-only and zero-GPU claims are
withdrawn; the token and ledger comparisons are unchanged.
