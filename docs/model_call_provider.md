# Opt-in common CALL provider

`actor_model_provider` connects the actual Stage 1 model-token ingress to the
signed numeric provider. The compiled parser validates the CALL JSON, the typed
calculator adapter resolves the operation and decimal operands, and the shared
logical ledger allocates one ticket. Compiled packet and phase graphs emit the
numeric body and SEND/RECV Intents. Existing protected application projection
closes that ticket, copies the reply into the original actor's context, and wakes
its decoder. No local calculator call is admitted on this path.

The profile accepts `{"tool":"calc","arguments":{"a":12,"b":31,"op":"mul"}}`
between ACT_CALL and ACT_END. It deliberately restricts `a` and `b` to integers
0..31 and `op` to add/mul: successful replies fit the current three-digit numeric
projection and 64-byte receive arena. This is not general remote calculator
coverage. JSON parsing, operation/range checks, admission, native operand
encoding, request phases and result projection execute as compiled circuits.
The host moves admitted byte spans over the authenticated transport.

The wrapper is explicit; default Stage 1 construction/advance remains unbound.
Each actor owns its parser, adapter and phase state. A fresh admitted CALL opener
resets private parsing/adapter state without resetting the shared ledger. The
producer observes physical slot occupancy before issuing the next phase, passes
actual outbox admission back to its phase graph, and invokes the existing
application cancellation/timeout poll. Its deadline is inclusive, matching the
physical context. Graph dimensions are checked before enabling common CALL.
Diagnostic capture defaults to off. `with_audit(producer, limit)` enables at most
`limit` snapshots per audit list, with a hard maximum of 4096; quiet ingress does
not capture a snapshot.

## Verified full-model replay

The final local receipt is `build/stage1/model_call_provider_v3/summary.json`;
a portable summary is in `docs/verification/model_call_provider_20261109.json`.
The run used the preserved RAW896 full model (D768, 12 layers, vocabulary 179334)
on Apple M4 Pro Metal and the real signed ABI2 numeric service in another local
process. Both processes held the same exclusive GPU lease, with no overlap.

- Supplied policy-origin CALL sequences: 24 and 22 tokens, both on actor 0.
- `12 * 31` returned `372`; then `1 + 9` returned `10`.
- Distinct logical tickets 1 and 2 each transitioned active → OK once. SEND ACK
  did not wake the actor. RECV projected and consumed the protected reply.
- Decoder positions advanced 30 → 35 and 58 → 62 across the replies, then to 36
  and 63 on continued execution. Actor 1 remained uninitialized at position 0.
- All 46 supplied CALL tokens were committed as model-source tokens with no
  proposal denial. Every local Session2 event was the ABI2 empty event.
- Independent sparse integer replay matched both packet outputs and all 12
  captured phase outputs. The audit passed 271 checks, including stale/duplicate
  capture, wrong owner/epoch, wrong grant, nonce bounds, deadline/refusal,
  cancellation suppression, signature verification and tamper rejection.
- Guard completed in 20.41 seconds, peak sampled process-tree RSS 2,084,928 KiB,
  minimum free-memory reading 42%, and no leftover owned processes.

The outer guard logs the Python driver, so its own Metal field is empty. Actual
Metal readiness and 502,804 kernel dispatch lines are verified from the model's
separate stderr log in the audit. Earlier v1/v2 directories preserve successful
model executions whose *audit harnesses* failed (empty-event sentinel and NumPy
byte conversion respectively); v3 is the clean end-to-end receipt.

This is supplied-token runtime conformance, not evidence that RAW896 generates
these CALLs unaided. It is same-host signed socket transport, not combined
Metal/mTLS or cross-host evidence. No training was started and RAW896 was not
modified. Held-out open-loop generation and training on trace-derived examples
are separate work.

## Reproduction

Use `python -m scripts.model_call_provider_prepare --step STEP --package PACKAGE
--out FRESH_OUT` to export the profile/fixtures on CPU, then compile
`examples/actor_model_call_provider_run.tern` with `python -m tern.compiler`.
Run `scripts.model_call_provider_proof` under the resource guard with Metal
enabled, an exclusive model lock, and the existing ABI2 service projections and
native RPC executable. It takes `--step`, `--package`, `--service`, `--proof`,
`--lock`, `--model-binary`, and `--service-binary`. It validates pinned profile
files, records supplied fixture pins and checks them after execution. The driver
must release the GPU lease only after the native entry prints ADMITTED, and
reacquire it before delivering the completion to the model.

`python -m scripts.model_call_provider_audit FRESH_OUT` rechecks saved evidence
without loading the model. `tests/test_actor_call_provider.py` independently
covers bounded profile rejection and byte-exact native packets, including zero,
31, and unsigned nonce limb limits. Literal text uses `OrdinaryEncoder`; action
IDs are inserted explicitly only for the policy-origin CALL delimiters.
