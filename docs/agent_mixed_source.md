# Mixed-v4 source packages

The mixed trainer's current output has a distinct persistent representation:
`integer-hybrid-joint-mixed-buckets-v1`, gradient counters
`phase_stride65_global_v1`, logical schedule version 3, and bucket metadata
version 4 (`int64[10]`). Ordinary language/skill buckets use K0 with implicit
zero state; actor buckets use K1 or K2 with committed dense state. This profile
is separate from the full-v1 browser trainer and positive-only joint jobs.

`crowd.agent_mixed_contract.describe_checkpoint(STEP)` checks base array
headers, the bounded latent-v2 payload, raw schedule/mapping/data-profile pins,
saved profiles/classes/order, record cursors and seed relationships. Historical
mapping paths are never opened as a data fallback. The inspector keeps global
visits, each of the three class counts, latent U, base SRM and embedding U in
their own domains. Global visits equal the sum of class counts; latent U equals
the carried offset plus actor visits. Neither equality binds a base or embedding
clock to the new session count.

The inspector does not hash base parameter payloads or authenticate the source's
training history. Its header digest is not a complete checkpoint identity.
The bounded latent inspector does check its own payload bytes and trit values.
Fixed data-capture package IDs are recorded as capture provenance, separately
from the learner source inventory and the newly created package ID.

`crowd.agent_mixed_package.create_source_package` creates a whole-byte snapshot
using an independently supplied source-inventory pin, explicit classification
of every otherwise unclassified source file, trusted capability asset pins,
replay pins and evaluation pins. It reuses the portable fixed-circuit
materializer: original learned/optimizer/continuation bytes are copied exactly,
borrowed circuits are materialized, tool paths become relative, and the active
`native_bundle.json` locator is removed. Static runtime/controller assets outside
the source must be supplied through explicit protected assets and pins.

The resulting format is `tern-agent-mixed-source-package-v1`, with qualification
`unqualified-source-snapshot`. Its checker authenticates every current file,
role, fixed asset, source byte relationship and continuation projection against
the external package ID. A changed manifest cannot hide an altered source tensor
or recategorize a protected circuit as learned state. A constructor failure only
cleans up an output whose ownership the constructor actually acquired.

Inputs must carry their own cfg, tokenizer and complete mixed state. Existing
native bindings and BOUND seals require a separate versioned adapter; this path
does not flatten them or imply they still authenticate a changed directory.
Existing full-v1 and positive-only joint checkers reject the mixed container.

Large sources require an explicit resource-owner lease for hashing/copying and
explicit byte budgets; the default 64 MiB bounds suit fixtures. Importing these
modules never grants a GPU lease or starts a process. The tests use tiny synthetic
arrays and fixed-asset fixtures. They do not run a model, compiler or browser.

`crowd.agent_mixed_jobs` can bind this snapshot to a bounded native mechanics
job. Inputs contain the exact logical schedule and data profile, plus a new
relative physical mapping. The job preserves the saved optimizer and schedule
cursors, and pins the executable, source bytes and producer receipt. The data
inspector checks class-specific arrays, ordinary loss masks, vocabulary and
decoder compatibility, and the eight-slot bucket hashes. The independent
producer verifier must still prove origin and split provenance. The job never
infers that from flags in a dataset. Native execution remains explicitly opted
in and guarded by the operator's process and resource lease.

The JavaScript argument serializer agrees with the fixed native invocation;
it does not admit a job for browser execution. A mixed browser executor, actual
WebGPU update, independently verified native replay, merge semantics, held-out
quality promotion and serving remain separate required work.

## Teacher mixed-v5 sources

The full curriculum trainer saves a separate
`integer-hybrid-joint-mixed-teacher-buckets-v1` ABI. Its logical schedule is
version 4 and the persisted bucket metadata is version 5, an `int64[12]`
vector. The four class counters are ordered `language_sft`, `skill_sft`,
`actor_phase`, `teacher_phase`. A teacher bucket uses implicit zero history at
the first prompt decision, with K1 or K2 and exact N from 5 through 64.
Captured actor buckets still require dense committed state in their own class.

The inspector checks the raw logical byte pin and matches the order array to
that schedule. It checks the bounded long order, the exact modulo position and
per-bucket cursor, and replays the class visit counts from the schedule prefix.
Latent U equals the carried offset plus captured actor visits plus teacher
visits. The step learning rate and peak learning rate are separate fields; the
peak scales the embedding trit rule and is carried in the snapshot profile.
Base SRM and embedding U remain independent clocks. Saved provenance paths are
opaque metadata and are never used to find training inputs.

For an unqualified snapshot, pass
`training_state_abi=agent_mixed_contract.TEACHER_ABI` to
`create_source_package` and
`expected_training_state_abi=agent_mixed_contract.TEACHER_ABI` to
`check_source_package`. This produces
`tern-agent-mixed-source-package-v2` with kind
`unqualified-mixed-teacher-v5-source`. The source inventory, explicit
classification of `policy.json` and other unclassified metadata, and
independently pinned runtime assets are still required. This adapter does not
materialize a live checkpoint on import.

The v4 native job, browser intake and release, and matched growth pipeline
still require the original v4 source ABI. Supporting teacher-v5 execution in
those lanes requires a versioned teacher-data verifier and job format, a
four-class replay and transition validator, and corresponding browser
execution/update evidence where applicable. A source snapshot confers no
execution, donor, release, or serving authority.

Read-only inspection of the actual full-model step 5,936 matched the
200,350-entry order and schedule SHA-256
`7e88bc839d9a130696d7271a18f963d6f857cb9030d1d925dacbc8035c31d3e8`.
It found 880 language, 4,960 skill, zero captured actor, and 96 teacher visits,
with latent U at 96 and learning rate/peak at 34,635/268,435. These counters
show supervised teacher updates. A learned actor or reasoning-benefit claim
still needs free-running held-out evaluation.
