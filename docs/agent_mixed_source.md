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

A mixed browser job/executor, actual WebGPU update, independently verified
native replay, merge semantics, held-out quality promotion and serving remain
separate required work. This source snapshot enables none of those operations.
