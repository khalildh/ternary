# Session2 bounded extended histories

The separate package is
`/Volumes/PRO-G40/Code/ternary/build/stage1/session2_current24_history8192_20261116`.
The frozen current24 package and original checkpoints remain unchanged. APIs,
24 component identities, vocabulary, source permissions, composition masks and
forced-output conventions are unchanged. The new binding and Calls manifests
are explicitly rebound to the new session manifest; do not use old manifests
with new artifacts or edit the checkpoint's stale embedded bundle pointer.

| Manifest | SHA-256 |
|---|---|
| session/manifest.json | f8be525ba5ed8a7d3a2ffc7458f33b0d3e0464e90ffd26d5a4e638fbed6e7f8a |
| binding_v2/manifest.json | 8603c1b3bf24f73940d7da036bffc4aa57203f836a16732ade26375b19f3f110 |
| calls/manifest.json | 7c547a47b45ff4d2345161d9c3e63a0b46c2fbe2e1937ab8e8138156015887de |

SHA, echo, FIND and find_mask now have private capacity 8192. The observer set
comes from the existing flow policy: all three span readers see forced SHA
returns. Every other component and the separate binder remain at 1024; FS counts
internal UTF8 bytes/replay, not just external events. Calls remains 32, enough
for five requested calls plus copy companions. These are limits, not an
assertion that every possible five-call program fits.

`python -m tfs.native_history OLD_PACKAGE FRESH_PACKAGE` repacks only capacity,
all per-head K/V/score/query cache offsets, and total cache size. It validates
non-overlapping complete cache layouts, original source hashes and each raw
graph's proved positional range (16384 for these four). A hash over every other
artifact cell must remain identical. Position encoding is algorithmic; no
arithmetic, feature, permission or mask graph is rebuilt. Linked immutable files
are never edited in place; changed manifests/sidecars are replaced atomically.

CPU evidence under `TERN_NO_GPU=1`:

- A multi-head test crosses the old capacity and compares the extended artifact
  evaluator, existing `tool_nets.c` CPU evaluator, and production native kernels
  run through the Python Tern interpreter. The old artifact rejects the excess
  history. Cache offsets and semantic payload identity are checked separately.
- Five actual normalized SHA graph calls on messages of 0–4 bytes consume 4271
  positions, including 4250 forced tokens. All five digests match independent
  `hashlib.sha256`. The streaming CPU verifier allocates exactly 4271 positions.
- The actual graph outputs drive exact composition/deny, ownership commit,
  frontend and Calls checks. The ledger closes five tickets. Exact router checks
  count SHA4271 and echo/FIND/find_mask4256 each, with all other enabled private
  histories at one BOS. The original 1024 package is rejected by this preflight.

The streaming verifier converts the pinned normalized artifact into the existing
C evaluator's storage format, with fixed permission inputs and all graph
operations retained. It does not implement SHA or substitute oracle outputs.
It is offline verification, not a new production dispatcher. No Metal binary
or language model ran. Observer numeric outputs were not replayed separately;
their semantic payloads remain unchanged and their extended cache layouts and
routing counts are verified. This is transport/controller evidence, not learned
five-call accuracy or an all-tools completion claim.

Use `tfs.native_history.validate_teacher_history(trace, PACKAGE/'session')`
before publishing direct-native teachers. It reads every actual component
capacity, runs the pinned router, includes mask/copy siblings missing from the
older primary-only `Trace.rows[*]['clocks']`, and counts FS physical positions.
It rejects a demanded observer step that would silently be dropped and verifies
actual bounded routing equals the unconstrained routing. It does not verify
component numeric answers, nor separate binder-extension histories: those need
their existing gold checks and explicit binder counts. A uniform
`Description(history=8192)` is insufficient.

The selected-owner router fails closed with error106 at history exhaustion.
Passive observer exhaustion otherwise gates only that observer, so callers must
preflight or fail on any reached private limit, including binder/user payload.
Size model context and event budgets from actual workloads (about4271 events for
this probe), not blanket8192 padding. The newer ordinary native rollout API can
accept explicit package pins and larger actual event budgets; the frozen512-event
retention harness remains unchanged.

Reproduce with the two CPU scripts `stage1_sha_history_gold.py` and
`stage1_sha_history_control.py`, each targeting fresh output paths. Pinned reports
are in `docs/verification/{session2_history_extension,sha_five_history_gold,
sha_five_history_control}_20261116.json`.
