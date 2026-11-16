# Five-call candidate verification

`stage1_verify_workflow_candidates.py CANDIDATES FRESH_PROOF_DIRECTORY` checks the
existing `prompt`, `teacher`, `teacher_mask`, and `native_program` contract without
changing the corpus. Run with `TERN_NO_GPU=1`, `TERN_DEVICE=cpu`, and bounded CPU
thread counts. `compiled_verified` is evidence about the supplied teacher tape,
never model-selected success.

The verifier replays independent protocol expectations, validates exact requested
arguments and forced results, and checks the pinned normalized component graphs,
router, ownership commit, frontends, composition/target deny masks, canonical FS
span/UTF8 codec, and Calls ledger. Every private component receives its actual
artifact capacity; shared mask/copy sibling clocks are counted. An active sibling
without an independent output oracle is rejected. In these recipes FIND's mask
is passive and output-ineligible. Its history is counted, while no FIND invocation
or compact-page provider behavior is claimed.

Histories longer than 1024 use the existing `space/web/tool_nets.c` CPU evaluator
with the normalized artifact's full output map, including echo's copy flag. This
path requires fixed permission inputs; unsupported dynamic inputs fail closed.
It changes readout serialization only, never graph weights or native dispatch.
The existing exact batch evaluator checks shorter and dynamic FS histories.
SHA digests also match `hashlib`, and the SHA-chain records must consume each
previous digest as 32 raw bytes.

The 12 candidates at
`/Volumes/PRO-G40/Code/ternary/build/m5c_native_five_candidates_20261116`
passed the full first CPU proof: two each of numeric, spelling, filesystem,
SHA chain, JSON→filesystem, and dictionary→filesystem. Each contains five closed
successful tickets. SHA private histories are 4421 and 4413 positions; total
prompt-plus-teacher lengths are 4598 and 4575. FS physical byte histories in the
stateful recipes are 74–153 positions. The extended package is documented in
`skill_session2_history_extension.md`; original artifacts remain unchanged.

These are direct-native teacher tapes. They do not exercise bind skeletons,
actor dispatch, external providers, learned invocation, or final held-out policy
accuracy. The separate binding adapter remains bounded to 1024 positions, and
its production capacity guards still apply.

Regression validation: 15 tests passed, including shared sibling clocking,
opaque-input isolation, full streaming readout parity against the exact artifact
and Tern interpreter, capacity bounds, and forged candidate argument/result
rejection. A fresh evidence directory contains the immutable corpus/package/code
hashes and per-record results; failed verification never promotes the source
manifest.

Final committed-source evidence: `/Volumes/PRO-G40/Code/ternary/build/stage1/native_five_candidates_proof_committed_20261116/report.json` (SHA256 `980756f0bcaf7271b6592457957ba9b56ef0e9cb4c544f0bcc544ad37b9ee83e`),
also archived at `docs/verification/native_five_candidates_20261116.json`.
All 12 records passed against implementation commit `1a020c9a684e107e7568167f682e3deaca99b567`.
Every component retains spare history, so these cases also fit the rollout
driver's stricter global full-history guard. For future cases, require
`used < capacity` when a subsequent model stop/action remains, and separately
check the binding adapter's prompt/observer history. The general helper
`validate_teacher_history` establishes the weaker exact-router bound `used <= capacity`.
